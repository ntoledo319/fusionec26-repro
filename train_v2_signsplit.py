"""Sign-split v2: separate PCA+ridge models for positive-Ip and negative-Ip
shot populations (the EFIT per-frame offset convention differs by current
direction; a single linear map cannot represent both).

Routing is per SHOT by sign(mean Ip at efit_times) — recomputed from inputs at
predict time. Saves two model dicts in one pickle.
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

from train_v2 import ALPHAS, load_shards


def fit(X, Xs, Y, Q, B, comps):
    scaler_full = StandardScaler().fit(X)
    Zf = scaler_full.transform(X)
    pca = PCA(n_components=comps, random_state=0)
    C = pca.fit_transform(Y)
    ridge = RidgeCV(alphas=ALPHAS).fit(Zf, C)
    scaler_shared = StandardScaler().fit(Xs)
    Zs = scaler_shared.transform(Xs)
    scalars_full, scalars_shared = {}, {}
    for name, y in [("q95", Q), ("betaN", B)]:
        m = np.isfinite(y)
        scalars_full[name] = RidgeCV(alphas=ALPHAS).fit(Zf[m], y[m])
        scalars_shared[name] = RidgeCV(alphas=ALPHAS).fit(Zs[m], y[m])
    return dict(pca=pca, scaler_full=scaler_full, ridge_full=ridge,
                scalars_full=scalars_full, scaler_shared=scaler_shared,
                scalars_shared=scalars_shared, components=comps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=800)
    ap.add_argument("--exclude", type=str, default="",
                    help="held-out range to drop, e.g. 800-819")
    ap.add_argument("--components", type=int, default=80)
    ap.add_argument("--features", choices=["mag", "magthom"], default="magthom")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("model"))
    args = ap.parse_args()

    t0 = time.time()
    excl = None
    if args.exclude:
        a, b = args.exclude.split("-")
        excl = (int(a), int(b))
    Xf, Xs, Xt, Y, Q, B, SH = load_shards(args.cache, args.shots, excl)
    print(f"{len(Y)} frames ({time.time() - t0:.0f}s)", flush=True)
    if args.features == "magthom":
        Xf = np.concatenate([Xf, Xt], axis=1)

    # per-shot sign from mean Ip (last mag column = plasma_current)
    ip_col = 20  # D3D_SIGNALS order: plasma_current is last
    shot_sign = {}
    for s in np.unique(SH):
        m = SH == s
        shot_sign[s] = 1.0 if Xf[m, ip_col].mean() >= 0 else -1.0
    sign_arr = np.array([shot_sign[s] for s in SH])

    ok = np.isfinite(Xf).all(1) & np.isfinite(Y).all(1) & np.isfinite(Xs).all(1)
    Xf, Xs, Y, Q, B, sign_arr = (Xf[ok], Xs[ok], Y[ok], Q[ok], B[ok],
                                 sign_arr[ok])

    models = {}
    for name, sgn in [("pos", 1.0), ("neg", -1.0)]:
        m = sign_arr == sgn
        print(f"{name}: {m.sum()} frames ({time.time() - t0:.0f}s)", flush=True)
        models[name] = fit(Xf[m], Xs[m], Y[m], Q[m], B[m], args.components)
        print(f"  {name} fitted ({time.time() - t0:.0f}s)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"model_v2_{args.tag}.pkl"
    with open(path, "wb") as f:
        pickle.dump({"sign_split": True, "features": args.features,
                     "models": models, "n_train_shots": args.shots,
                     "components": args.components}, f)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB) "
          f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
