"""Predict held-out cache shots (800-819) with a v2 model pickle and write
heldout_preds_v2_{tag}.npz (shot_0000_* keys) for score_cached.py.
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from train_v2 import add_temporal

SCALARS = ["q95", "betaN"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--shots", type=str, default="800-819")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    a, b = args.shots.split("-")
    shot_ids = set(range(int(a), int(b) + 1))

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    t0 = time.time()
    per_shot: dict[int, dict] = {}
    for p in sorted(args.cache.glob("train_shard_*.npz")):
        z = np.load(p)
        SH = z["SH"]
        keep = np.isin(SH, list(shot_ids))
        if not keep.any():
            continue
        for s in np.unique(SH[keep]):
            m = SH == s
            per_shot[int(s)] = dict(Xf=z["Xf"][m], Xt=z["Xt"][m],
                                    SH=z["SH"][m])

    preds = {}
    for i, s in enumerate(sorted(per_shot)):
        d = per_shot[s]
        X = d["Xf"]
        if model.get("features") == "magthom":
            X = np.concatenate([X, d["Xt"]], axis=1)
        if model.get("temporal"):
            X = add_temporal(X, d["SH"])
        Zf = model["scaler_full"].transform(X)
        coeffs = model["ridge_full"].predict(Zf)
        T = Zf.shape[0]
        psi = model["pca"].inverse_transform(coeffs).reshape(T, 65, 65)
        preds[f"shot_{i:04d}_psirz"] = np.nan_to_num(psi).astype(np.float16)
        for k in SCALARS:
            v = model["scalars_full"][k].predict(Zf)
            preds[f"shot_{i:04d}_{k}"] = np.nan_to_num(v).astype(np.float32)
    np.savez_compressed(args.out, **preds)
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, "
          f"{len(per_shot)} shots, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
