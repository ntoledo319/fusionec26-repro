"""Score prediction .npz files on CACHED diii_d_train shots with the official
metric — identical scoring path to starter/local_score.py but the ground truth
comes from cache/train_shard_*.npz (built by cache_train.py) instead of
re-streaming from the Hub.

Usage:
  .venv/bin/python score_cached.py --pred preds.npz --shots 800-819
  .venv/bin/python score_cached.py --pred preds.npz --shots 800-819 --tag v2

The --pred npz must hold shot_XXXX_{psirz,q95,betaN} for XXXX = 0..K-1 in the
same order as the --shots range (like make_heldout_preds.py writes).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STARTER = HERE / "starter"
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(STARTER / "fusion_scoring"))

from common import CONS_SCALARS, N_CONS, N_SCALARS, SCALARS  # noqa: E402
from lcfs import extract_lcfs, major_radius  # noqa: E402
from derive import derive_frame  # noqa: E402
from metrics import Accum, finalize_machine  # noqa: E402
import local_score  # noqa: E402

MACHINE = "DIII-D"
N_POINTS = 512


def load_cache(shots: list[int], cache: Path):
    """Return per-shot dicts {psi, q95, betaN} for the requested stream ids."""
    want = set(shots)
    out = {}
    for p in sorted(cache.glob("train_shard_*.npz")):
        z = np.load(p)
        SH = z["SH"]
        for s in list(want):
            m = SH == s
            if m.any():
                out[s] = dict(psi=z["Y"][m].reshape(-1, 65, 65),
                              q95=z["Q"][m], betaN=z["B"][m])
                want.discard(s)
    missing = [s for s in shots if s not in out]
    if missing:
        raise SystemExit(f"cache missing shots {missing[:5]}... in {cache}")
    return [out[s] for s in shots]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--shots", type=str, default="800-819",
                    help="e.g. 800-819 or 800,801,802")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    if "-" in args.shots:
        a, b = args.shots.split("-")
        shot_ids = list(range(int(a), int(b) + 1))
    else:
        shot_ids = [int(x) for x in args.shots.split(",")]

    mask = np.load(STARTER / "fusion_scoring" / "masks" / "d3d_envelope.npz")
    R, Z = mask["grid_R"], mask["grid_Z"]
    mask_coarse = mask["mask_coarse"].astype(bool)
    mask_f = mask_coarse.astype(np.float64)

    t0 = time.time()
    shots = load_cache(shot_ids, args.cache)
    print(f"loaded {len(shots)} GT shots from cache ({time.time() - t0:.0f}s)")

    # IMPORTANT: the cached Y was interpolated-free (raw psirz) but float32;
    # local_score uses float32 too. Shapes (T,65,65) must match per shot.
    zpred = np.load(args.pred)
    preds = [{"psirz": zpred[f"shot_{i:04d}_psirz"].astype(np.float64),
              "q95": zpred[f"shot_{i:04d}_q95"].astype(np.float64),
              "betaN": zpred[f"shot_{i:04d}_betaN"].astype(np.float64)}
             for i in range(len(shots))]

    print("building references ...")
    refs, psi_sum, psi_sumsq, psi_n = [], 0.0, 0.0, 0.0
    scal_sum = np.zeros(N_SCALARS)
    scal_sumsq = np.zeros(N_SCALARS)
    scal_n = np.zeros(N_SCALARS)
    cons_sum = np.zeros(N_CONS)
    cons_sumsq = np.zeros(N_CONS)
    cons_n = np.zeros(N_CONS)
    for si, s in enumerate(shots):
        ref = local_score.build_reference(s["psi"], R, Z, mask_coarse, mask_f)
        refs.append(ref)
        g = s["psi"].astype(np.float64)
        fin = np.isfinite(g)
        psi_sum += float(g[fin].sum())
        psi_sumsq += float((g[fin] ** 2).sum())
        psi_n += int(fin.sum())
        for j, name in enumerate(SCALARS):
            v = np.asarray(s[name], dtype=np.float64)
            v = v[np.isfinite(v)]
            scal_sum[j] += v.sum(); scal_sumsq[j] += (v ** 2).sum()
            scal_n[j] += v.size
        cons_gt, cmask = ref[1], ref[2]
        for j in range(N_CONS):
            v = cons_gt[cmask[:, j], j]
            cons_sum[j] += v.sum(); cons_sumsq[j] += (v ** 2).sum()
            cons_n[j] += v.size
        print(f"  ref {si} done ({time.time() - t0:.0f}s)", flush=True)

    ref_stats = {"psi_sum": psi_sum, "psi_sumsq": psi_sumsq, "psi_n": psi_n,
                 "scal_sum": scal_sum, "scal_sumsq": scal_sumsq,
                 "scal_n": scal_n, "cons_sum": cons_sum, "cons_sumsq": cons_sumsq,
                 "cons_n": cons_n}
    mean_psi = psi_sum / psi_n if psi_n else 0.0
    means = (mean_psi,
             np.where(scal_n > 0, scal_sum / np.where(scal_n > 0, scal_n, 1), 0.0),
             np.where(cons_n > 0, cons_sum / np.where(cons_n > 0, cons_n, 1), 0.0))

    totals = {s: 0.0 for s in (1.0, -1.0)}
    for s_, p in zip(shots, preds):
        rr, _, _ = local_score.psi_residuals(s_["psi"], p["psirz"], mean_psi)
        for sg in totals:
            totals[sg] += rr[sg]
    psi_sign = min(totals, key=lambda sg: totals[sg])

    acc = Accum()
    acc.psi_sign = psi_sign
    for si, (s_, ref, p) in enumerate(zip(shots, refs, preds)):
        acc.add(local_score.score_shot(s_, ref, p, R, Z, mask_coarse, mask_f,
                                       psi_sign, means))
        print(f"  shot {si} scored ({time.time() - t0:.0f}s)", flush=True)

    res = finalize_machine(acc, ref_stats)
    tag = f" [{args.tag}]" if args.tag else ""
    print("\n" + "=" * 62)
    print(f"  COMPOSITE S = {res['S']:.4f}{tag}  "
          f"({len(shots)} cached held-out shots {shot_ids[0]}-{shot_ids[-1]})")
    print("=" * 62)
    for label, key, w in [("R2_psi", "r2_psi", 0.55),
                          ("R2_{q95,betaN}", "r2_qb", 0.15),
                          ("1 - D_LCFS", "dlcfs", 0.10),
                          ("Consistency", "consistency", 0.20)]:
        v = (1.0 - min(1.0, res["dlcfs"])) if key == "dlcfs" else res[key]
        print(f"  {label:>16s}  {v:8.4f}   x {w:.2f}  =  {w * max(0.0, v):.4f}")
    print("\n  per-derived-scalar R2:")
    for k, v in res["r2_cons_each"].items():
        print(f"      {k:>8s}  {'  n/a' if v is None else f'{v:7.4f}'}")
    print(f"\n  LCFS fails {res['lcfs_fail_frac']:.1%}, cons fails "
          f"{res['cons_fail_frac']:.1%}, psi_sign {res['psi_sign']:+d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
