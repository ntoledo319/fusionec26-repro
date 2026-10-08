"""Train v2 variants on the cached train shards (cache/train_shard_*.npz).

Variants (all ridge on PCA coefficients; scalars via per-scalar RidgeCV):
  --shots N        train on shots [0, N) from the cache (held-out = 800-819)
  --components K   PCA components (40 / 80 / 120)
  --features {mag,magthom}  21 magnetics only, or + 9 Thomson summaries
  --temporal       add 1-step and 3-step lag + derivative of the 21 magnetics

Saves model_v2_{tag}.pkl with the same dict layout as v1 plus metadata.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

ALPHAS = np.logspace(-3, 3, 10)


def load_shards(cache: Path, max_shot: int, exclude: tuple[int, int] | None = None):
    Xs, Xt, Xf, Y, Q, B, SH = [], [], [], [], [], [], []
    for p in sorted(cache.glob("train_shard_*.npz")):
        z = np.load(p)
        m = z["SH"] < max_shot
        if exclude is not None:
            m &= ~((z["SH"] >= exclude[0]) & (z["SH"] <= exclude[1]))
        if not m.any():
            continue
        Xf.append(z["Xf"][m]); Xs.append(z["Xs"][m]); Xt.append(z["Xt"][m])
        Y.append(z["Y"][m]); Q.append(z["Q"][m]); B.append(z["B"][m])
        SH.append(z["SH"][m])
    return (np.concatenate(Xf), np.concatenate(Xs), np.concatenate(Xt),
            np.concatenate(Y), np.concatenate(Q), np.concatenate(B),
            np.concatenate(SH))


def add_temporal(X: np.ndarray, SH: np.ndarray) -> np.ndarray:
    """Add lag-1, lag-3 and diff-1 of X within each shot (0-padded edges)."""
    out = [X]
    for lag in (1, 3):
        L = np.zeros_like(X)
        for s in np.unique(SH):
            m = np.where(SH == s)[0]
            L[m[lag:]] = X[m[:-lag]]
            L[m[:lag]] = X[m[0]]
        out.append(L)
    D = np.zeros_like(X)
    for s in np.unique(SH):
        m = np.where(SH == s)[0]
        D[m[1:]] = X[m[1:]] - X[m[:-1]]
    out.append(D)
    return np.concatenate(out, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=800)
    ap.add_argument("--components", type=int, default=80)
    ap.add_argument("--features", choices=["mag", "magthom"], default="mag")
    ap.add_argument("--temporal", action="store_true")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("model"))
    args = ap.parse_args()

    t0 = time.time()
    Xf, Xs, Xt, Y, Q, B, SH = load_shards(args.cache, args.shots)
    print(f"loaded {len(Y)} frames from shots<{args.shots} "
          f"({time.time() - t0:.0f}s)", flush=True)

    if args.features == "magthom":
        Xf = np.concatenate([Xf, Xt], axis=1)
    if args.temporal:
        Xf = add_temporal(Xf, SH)
    print(f"feature matrix: {Xf.shape}")

    ok = np.isfinite(Xf).all(1) & np.isfinite(Y).all(1) & np.isfinite(Xs).all(1)
    Xf, Y, Q, B, Xs = Xf[ok], Y[ok], Q[ok], B[ok], Xs[ok]
    print(f"finite frames: {ok.sum()}")

    scaler_full = StandardScaler().fit(Xf)
    Zf = scaler_full.transform(Xf)

    pca = PCA(n_components=args.components, random_state=0)
    C = pca.fit_transform(Y)
    cum = float(np.cumsum(pca.explained_variance_ratio_)[-1])
    print(f"PCA {args.components}: {cum * 100:.2f}% var "
          f"({time.time() - t0:.0f}s)", flush=True)

    ridge_full = RidgeCV(alphas=ALPHAS).fit(Zf, C)
    print(f"ridge_full done ({time.time() - t0:.0f}s)", flush=True)

    # shared (machine-agnostic 7-feature) view: MAST scalar heads + compat
    scaler_shared = StandardScaler().fit(Xs)
    Zs = scaler_shared.transform(Xs)

    scalars_full, scalars_shared = {}, {}
    for name, y in [("q95", Q), ("betaN", B)]:
        m = np.isfinite(y)
        scalars_full[name] = RidgeCV(alphas=ALPHAS).fit(Zf[m], y[m])
        scalars_shared[name] = RidgeCV(alphas=ALPHAS).fit(Zs[m], y[m])

    Yhat = pca.inverse_transform(ridge_full.predict(Zf[:40000]))
    ss_res = float(((Y[:40000] - Yhat) ** 2).sum())
    ss_tot = float(((Y[:40000] - Y[:40000].mean(0)) ** 2).sum())
    print(f"in-sample R2_psi (first 40k): {1 - ss_res / ss_tot:.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"model_v2_{args.tag}.pkl"
    with open(path, "wb") as f:
        pickle.dump({"pca": pca, "scaler_full": scaler_full,
                     "ridge_full": ridge_full, "scalars_full": scalars_full,
                     "scaler_shared": scaler_shared,
                     "scalars_shared": scalars_shared,
                     "features": args.features, "temporal": args.temporal,
                     "n_train_shots": args.shots,
                     "components": args.components}, f)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB) "
          f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
