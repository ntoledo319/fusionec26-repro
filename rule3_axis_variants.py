"""Rule-3 fix measurement: choose the compliant TARGET_AXIS re-anchor by
prediction-neutrality against the submitted v2 npz (our own predictions, no
MAST labels anywhere).

Variants (all with the P-coil box mask — the envelope-mask replacement):
  A) fixed target (0.85, 0.00)  — MAST design major radius R0, midplane
  B) per-frame vacuum O-point   — input-only: extremum of psi_vac in the box
Reference: submission_v2/mast_public_test.npz (dev-fold, mast_S 0.3585).
Baseline sanity: v2 recipe + box mask + (0.90, 0.01) should reproduce the npz
(box mask verified 26/26 pick-identical to the envelope mask).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STARTER = HERE / "starter"
sys.path.insert(0, str(STARTER))
sys.path.insert(0, str(STARTER / "fusion_scoring"))
from o_point import find_o_point  # noqa: E402

from greens import build_mast_green, plasma_filament_green  # noqa: E402
from mast_model import MAST_COILS, SPREAD  # noqa: E402

BLOB_SCAN = np.arange(0.55, 1.16, 0.03)
N_SAMPLE = 60


def box_mask(row, gR, gZ):
    pcols = {f"magnetics_{c}_current" for c in MAST_COILS if c != "sol"}
    idx = [j for j, c in enumerate(row["coil_input_column"])
           if str(c) in pcols]
    cR, cZ = np.asarray(row["coil_R"], float), np.asarray(row["coil_Z"], float)
    RR, ZZ = np.meshgrid(gR, gZ, indexing="xy")
    return (RR >= cR[idx].min()) & (RR <= cR[idx].max()) & \
           (ZZ >= cZ[idx].min()) & (ZZ <= cZ[idx].max())


def pick_blob(vac_k, Ip_k, Gp_set, target, gR, gZ, MC):
    """Gp_set: list of (Z_blob, Gp_stack). Returns best psi candidate."""
    best, be = None, np.inf
    for zb, Gp in Gp_set:
        for gi in range(len(BLOB_SCAN)):
            cand = vac_k + Ip_k * 1000.0 * Gp[gi]
            Ra, Za, *_ = find_o_point(cand, gR, gZ, MC)
            err = abs(Ra - target[0]) + abs(Za - target[1])
            if err < be:
                be, best = err, cand
    return best


def main():
    t0 = time.time()
    meta = np.load("cache/mast_public_test_meta.npz", allow_pickle=True)
    row = {k: meta[k] for k in meta.files}
    g = build_mast_green(row)
    MC = box_mask(row, g.grid_R, g.grid_Z)
    z = np.load("cache/mast_public_test_shots.npz")
    C, SHOT = z["C"], z["SHOT"]
    ref = np.load("submission_v2/mast_public_test.npz")

    n_shots = int(SHOT.max()) + 1
    sample = np.linspace(0, n_shots - 1, N_SAMPLE).astype(int)
    m = np.isin(SHOT, sample)
    Cs, SHOTs = C[m], SHOT[m]
    vac = g.vacuum_psi(Cs[:, :len(MAST_COILS)])
    Ip = Cs[:, 13]
    print(f"{m.sum()} frames in {N_SAMPLE} sample shots ({time.time()-t0:.0f}s)",
          flush=True)

    Gp001 = np.stack([plasma_filament_green(g.grid_R, g.grid_Z, r, 0.01,
                                            spread=SPREAD) for r in BLOB_SCAN])
    Gp000 = np.stack([plasma_filament_green(g.grid_R, g.grid_Z, r, 0.00,
                                            spread=SPREAD) for r in BLOB_SCAN])
    gp_cache = {}  # rounded Z -> Gp stack (variant B)

    def gp_at(zb):
        key = round(float(zb), 2)
        if key not in gp_cache:
            gp_cache[key] = np.stack([plasma_filament_green(
                g.grid_R, g.grid_Z, r, key, spread=SPREAD) for r in BLOB_SCAN])
        return gp_cache[key]

    stats = {k: [] for k in ("base", "A", "B")}
    vac_op = []
    for si, shot in enumerate(sample):
        ms = SHOTs == shot
        ref_psi = ref[f"shot_{shot:04d}_psirz"].astype(np.float64)
        idxs = np.where(ms)[0]
        T = min(len(idxs), ref_psi.shape[0])
        outs = {k: np.empty_like(ref_psi[:T]) for k in stats}
        for k in range(T):
            j = idxs[k]
            vop = find_o_point(vac[j], g.grid_R, g.grid_Z, MC)
            vac_op.append(vop[:2])
            outs["base"][k] = pick_blob(vac[j], Ip[j], [(0.01, Gp001)],
                                        (0.90, 0.01), g.grid_R, g.grid_Z, MC)
            outs["A"][k] = pick_blob(vac[j], Ip[j], [(0.00, Gp000)],
                                     (0.85, 0.00), g.grid_R, g.grid_Z, MC)
            tgt = (vop[0], vop[1])
            outs["B"][k] = pick_blob(vac[j], Ip[j], [(round(vop[1], 2),
                                                      gp_at(vop[1]))],
                                     tgt, g.grid_R, g.grid_Z, MC)
        for name in stats:
            d = outs[name] - ref_psi[:T]
            rmse = float(np.sqrt((d ** 2).mean()))
            ss_res = float((d ** 2).sum())
            ss_tot = float(((ref_psi[:T] - ref_psi[:T].mean()) ** 2).sum())
            stats[name].append((rmse, 1 - ss_res / max(ss_tot, 1e-30)))
        if (si + 1) % 10 == 0:
            print(f"  {si+1}/{N_SAMPLE} shots ({time.time()-t0:.0f}s)",
                  flush=True)
    vac_op = np.array(vac_op)
    print(f"vacuum O-point: R mean {vac_op[:,0].mean():.3f} "
          f"[{np.percentile(vac_op[:,0],5):.3f},{np.percentile(vac_op[:,0],95):.3f}]"
          f"  Z mean {vac_op[:,1].mean():.3f} "
          f"[{np.percentile(vac_op[:,1],5):.3f},{np.percentile(vac_op[:,1],95):.3f}]")
    for name, v in stats.items():
        v = np.array(v)
        print(f"variant {name}: vs v2 npz  RMSE mean {v[:,0].mean():.5f}  "
              f"R2 mean {v[:,1].mean():.5f}  min {v[:,1].min():.5f}")


if __name__ == "__main__":
    main()
