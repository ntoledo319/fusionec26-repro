"""Predict with a sign-split model pickle: route each shot by sign of its mean
Ip, apply the matching sub-model. Works for held-out cache shots and for the
cached public test (set --cache-config train|diii_d_public_test).
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from train_v2 import add_temporal

SCALARS = ["q95", "betaN"]


def predict_frames(model: dict, X: np.ndarray):
    Zf = model["scaler_full"].transform(X)
    coeffs = model["ridge_full"].predict(Zf)
    psi = model["pca"].inverse_transform(coeffs).reshape(-1, 65, 65)
    scal = {k: model["scalars_full"][k].predict(Zf) for k in SCALARS}
    return psi, scal


def run(model_path: Path, cache: Path, config: str, shots: str, out: Path,
        max_shots: int = 0):
    t0 = time.time()
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    use_thom = bundle.get("features") == "magthom"

    if config == "train":
        a, b = shots.split("-")
        ids = set(range(int(a), int(b) + 1))
        data = []
        for p in sorted(cache.glob("train_shard_*.npz")):
            z = np.load(p)
            m = np.isin(z["SH"], list(ids))
            if m.any():
                data.append((z["Xf"][m], z["Xt"][m], z["SH"][m]))
        Xf = np.concatenate([d[0] for d in data])
        Xt = np.concatenate([d[1] for d in data])
        SH = np.concatenate([d[2] for d in data])
    else:
        z = np.load(cache / f"{config}_shots.npz")
        Xf, Xt, SH = z["X"], z["XT"], z["SHOT"]

    present = np.unique(SH)
    if max_shots:
        present = present[:max_shots]
    preds = {}
    for i, sid in enumerate(present):
        m = np.where(SH == sid)[0]
        X = np.concatenate([Xf[m], Xt[m]], axis=1) if use_thom else Xf[m]
        if bundle.get("temporal"):
            X = add_temporal(X, SH[m])
        sgn = "pos" if X[:, 20].mean() >= 0 else "neg"
        psi, scal = predict_frames(bundle["models"][sgn], X)
        preds[f"shot_{i:04d}_psirz"] = np.nan_to_num(psi).astype(np.float16)
        for k in SCALARS:
            preds[f"shot_{i:04d}_{k}"] = np.nan_to_num(scal[k]).astype(np.float32)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(present)} ({time.time() - t0:.0f}s)",
                  flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **preds)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(present)} shots, "
          f"{time.time() - t0:.0f}s)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--cache-config", choices=["train", "diii_d_public_test",
                                               "diii_d_private_test"],
                    default="train")
    ap.add_argument("--shots", type=str, default="800-819")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-shots", type=int, default=0)
    args = ap.parse_args()
    run(args.model, args.cache, args.cache_config, args.shots, args.out,
        args.max_shots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
