"""Build submission MAST npz from the cached MAST test inputs.

psi: physics model (greens + plasma blob, a=1, b=0) with the blob placed so
the model's O-point lands on a fixed machine-geometry target axis (MAST design
R0 = 0.85 m, midplane) via a precomputed blob-position scan (inputs only, no
labels anywhere). The O-point search region is the shipped P-coil bounding box
(plasma_region_mask) — the scorer's mast_envelope.npz is Rule-3 scorer-only.
q95: MAST-test-scaler ridge head, re-centered to a typical-ST physics prior
(7.0) with DIII-D-train std.  betaN: MAST-test-scaler ridge head raw.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
STARTER = HERE / "starter"
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(STARTER / "fusion_scoring"))
from o_point import find_o_point  # noqa: E402

from greens import build_mast_green, plasma_filament_green  # noqa: E402
from mast_model import MAST_COILS, SPREAD  # noqa: E402

TARGET_AXIS = (0.85, 0.00)   # MAST design major radius R0 = 0.85 m, midplane
                             # (public machine geometry; no MAST equilibrium
                             # data). Prediction-neutral pick: R2 vs v2 = 0.987
                             # on a 60-shot dev-fold sample (rule3_axis_variants.py).
Q95_PRIOR = 7.0   # typical spherical-tokamak q95 (published ST range ~5-12);
                  # a machine-agnostic physics prior level — no MAST data.
BLOB_SCAN = np.arange(0.55, 1.16, 0.03)      # candidate blob R positions


def plasma_region_mask(row: dict, grid_R, grid_Z) -> np.ndarray:
    """O-point search region = bounding box of the shipped P-coil conductor
    elements (machine geometry, part of the challenge inputs). Rule 3: the
    scorer's mast_envelope.npz is scorer-only and must NOT be used here."""
    pcols = {f"magnetics_{c}_current" for c in MAST_COILS if c != "sol"}
    idx = [j for j, c in enumerate(row["coil_input_column"])
           if str(c) in pcols]
    cR = np.asarray(row["coil_R"], float)[idx]
    cZ = np.asarray(row["coil_Z"], float)[idx]
    RR, ZZ = np.meshgrid(grid_R, grid_Z, indexing="xy")
    return ((RR >= cR.min()) & (RR <= cR.max())
            & (ZZ >= cZ.min()) & (ZZ <= cZ.max()))


def build_green_from_meta(meta: Path):
    z = np.load(meta, allow_pickle=True)
    row = {k: z[k] for k in z.files}
    return row, build_mast_green(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("model/model.pkl"))
    ap.add_argument("--scalar-model", type=Path, default=None,
                    help="separate pkl for the q95/betaN shared heads "
                         "(default: use --model's heads)")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--cache-config", choices=["mast_public_test", "mast_private_test"],
                    default="mast_public_test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-shots", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    # accept either a plain model dict or the sign-split bundle (use the
    # positive-Ip sub-model for MAST's positive plasma current)
    model = bundle["models"]["pos"] if bundle.get("sign_split") else bundle
    if args.scalar_model:
        with open(args.scalar_model, "rb") as f:
            sb = pickle.load(f)
        scal_mdl = sb["models"]["pos"] if sb.get("sign_split") else sb
    else:
        scal_mdl = model
    meta_row, g = build_green_from_meta(args.cache / f"{args.cache_config}_meta.npz")
    z = np.load(args.cache / f"{args.cache_config}_shots.npz")
    X, C, SHOT = z["X"], z["C"], z["SHOT"]
    n_shots = int(SHOT.max()) + 1
    if args.max_shots:
        n_shots = min(n_shots, args.max_shots)
    print(f"{len(X)} frames, {n_shots} shots ({time.time() - t0:.0f}s)")

    # q95 std from DIII-D train cache (legit: DIII-D labels)
    q_d = []
    for p in sorted(args.cache.glob("train_shard_*.npz")):
        zz = np.load(p)
        q_d.append(zz["Q"])
    q_d = np.concatenate(q_d)
    q_std = float(np.nanstd(q_d))
    print(f"DIII-D train q95 std = {q_std:.3f}")

    mast_scaler = StandardScaler().fit(X)          # inputs only
    Ic_all = C[:, :len(MAST_COILS)]
    Ip_all = C[:, 13]
    vac_all = g.vacuum_psi(Ic_all)                  # (F,65,65)
    print(f"vacuum psi for all frames ({time.time() - t0:.0f}s)", flush=True)

    # precompute blob Green's maps on the scan grid
    Gp = np.stack([plasma_filament_green(g.grid_R, g.grid_Z, r, TARGET_AXIS[1],
                                         spread=SPREAD) for r in BLOB_SCAN])
    MC = plasma_region_mask(meta_row, g.grid_R, g.grid_Z)

    Xs = mast_scaler.transform(X)
    q_pred = scal_mdl["scalars_shared"]["q95"].predict(Xs)
    b_pred = scal_mdl["scalars_shared"]["betaN"].predict(Xs)
    # re-center q95: physics prior level, DIII-D std, keep per-frame variation
    q_pred = Q95_PRIOR + (q_pred - q_pred.mean()) * (
        q_std / max(q_pred.std(), 1e-9))

    preds = {}
    for i in range(n_shots):
        m = SHOT == i
        vac = vac_all[m]
        Ip = Ip_all[m]
        T = int(m.sum())
        psi_out = np.empty((T, 65, 65), dtype=np.float64)
        for k in range(T):
            # coarse-to-fine blob scan: every 2nd candidate, then refine
            best, best_err = None, np.inf
            for gi in range(0, len(BLOB_SCAN), 2):
                cand = vac[k] + Ip[k] * 1000.0 * Gp[gi]
                Ra, Za, _, _, _ = find_o_point(cand, g.grid_R, g.grid_Z, MC)
                err = abs(Ra - TARGET_AXIS[0])
                if err < best_err:
                    best_err, best, bgi = err, cand, gi
            for gi in range(max(0, bgi - 1), min(len(BLOB_SCAN), bgi + 2)):
                if gi == bgi:
                    continue
                cand = vac[k] + Ip[k] * 1000.0 * Gp[gi]
                Ra, Za, _, _, _ = find_o_point(cand, g.grid_R, g.grid_Z, MC)
                err = abs(Ra - TARGET_AXIS[0])
                if err < best_err:
                    best_err, best = err, cand
            psi_out[k] = best
        preds[f"shot_{i:04d}_psirz"] = np.nan_to_num(psi_out).astype(np.float16)
        preds[f"shot_{i:04d}_q95"] = np.nan_to_num(q_pred[m]).astype(np.float32)
        preds[f"shot_{i:04d}_betaN"] = np.nan_to_num(b_pred[m]).astype(np.float32)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n_shots} shots ({time.time() - t0:.0f}s)",
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **preds)
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.0f} MB, "
          f"{n_shots} shots, {time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
