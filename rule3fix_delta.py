"""Label-free delta between the Rule-3-fixed MAST pipeline output and the
submitted v2 npz (dev fold). No MAST labels exist or are read — this compares
our own prediction arrays only.
"""
import numpy as np

old = np.load("submission_v2/mast_public_test.npz")
new = np.load("submission_rule3fix/mast_public_test.npz")

shots = sorted({k.rsplit("_", 1)[0] for k in old.files})
r2s, rmses = [], []
q_max = b_max = 0.0
for s in shots:
    po = old[f"{s}_psirz"].astype(np.float64)
    pn = new[f"{s}_psirz"].astype(np.float64)
    T = min(len(po), len(pn))
    po, pn = po[:T], pn[:T]
    d = pn - po
    rmses.append(float(np.sqrt((d ** 2).mean())))
    ss_res = float((d ** 2).sum())
    ss_tot = float(((po - po.mean()) ** 2).sum())
    r2s.append(1 - ss_res / max(ss_tot, 1e-30))
    q_max = max(q_max, float(np.abs(new[f"{s}_q95"] - old[f"{s}_q95"]).max()))
    b_max = max(b_max, float(np.abs(new[f"{s}_betaN"] - old[f"{s}_betaN"]).max()))

r2s, rmses = np.array(r2s), np.array(rmses)
print(f"shots: {len(shots)}")
print(f"psi vs v2: R2 mean {r2s.mean():.4f}  median {np.median(r2s):.4f}  "
      f"p5 {np.percentile(r2s, 5):.4f}  min {r2s.min():.4f}")
print(f"psi RMSE mean {rmses.mean():.5f}  max {rmses.max():.5f}")
print(f"q95 max|diff| {q_max:.2e}   betaN max|diff| {b_max:.2e}")
