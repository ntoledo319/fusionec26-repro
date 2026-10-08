"""Fast LOCAL structural validation of a submission npz against the cached
public-test inputs (no network). Mirrors starter/validate_submission.py:
every shot key present, (T,65,65) float psirz finite, (T,) float scalars,
no unexpected keys.
"""
import sys
from pathlib import Path

import numpy as np

SCALARS = ["q95", "betaN"]


def main() -> int:
    npz = Path(sys.argv[1])
    config = sys.argv[2]  # diii_d_public_test | mast_public_test
    z = np.load(f"cache/{config}_shots.npz")
    SHOT = z["SHOT"]
    n_shots = int(SHOT.max()) + 1
    T_per = np.bincount(SHOT)
    sub = dict(np.load(npz, allow_pickle=False))
    errors = []
    expected = set()
    for i in range(n_shots):
        T = int(T_per[i])
        for name, shape in [("psirz", (T, 65, 65)), ("q95", (T,)),
                            ("betaN", (T,))]:
            k = f"shot_{i:04d}_{name}"
            expected.add(k)
            if k not in sub:
                errors.append(f"{k}: MISSING (expected {shape})")
                continue
            a = sub[k]
            if a.shape != shape:
                errors.append(f"{k}: shape {a.shape}, expected {shape}")
            if not np.issubdtype(a.dtype, np.floating):
                errors.append(f"{k}: dtype {a.dtype}")
        if not np.isfinite(sub[f"shot_{i:04d}_psirz"]).all():
            errors.append(f"shot_{i:04d}_psirz: NaN/Inf")
    extra = [k for k in sub if k not in expected]
    if extra:
        errors.append(f"unexpected keys: {extra[:5]}")
    if errors:
        print(f"FAIL {npz}: {len(errors)} problems")
        for e in errors[:20]:
            print("  -", e)
        return 1
    print(f"OK {npz}: {n_shots} shots, all keys/shapes/dtypes valid "
          f"(local check vs cached inputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
