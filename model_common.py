"""Shared feature extraction for the PCA+ridge fusion-equilibrium baseline.

Two feature views of one shot, both interpolated onto efit_times:

- full_features: DIII-D only, the 21 raw magnetics channels (as experiments.py).
- shared_features: 7 machine-agnostic quantities computable on DIII-D and MAST
  alike (Ip, solenoid, TF, shaping-coil mean/std/up-down asymmetry/mean-abs),
  used for the zero-shot MAST transfer model.

Only input columns are read (magnetics_*, efit_times). Never efit_* targets or
magnetics_dsep.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

STARTER = Path(__file__).resolve().parent / "starter"
sys.path.insert(0, str(STARTER))

from data_fixes import fix_d3d_ip_times  # noqa: E402

D3D_SHAPING = [f"F{i}{ab}" for i in range(1, 10) for ab in "AB"]  # 18 coils
D3D_MAIN = ["ECOILA", "bcoil"]
D3D_SIGNALS = D3D_MAIN + D3D_SHAPING + ["plasma_current"]  # 21, starter order

MAST_SHAPING = [f"p{i}{ul}_current" for i in range(2, 7) for ul in "lu"]  # 10 coils
MAST_MAIN = ["sol_current", "tf_current", "efps_current"]

EFIT_GRID = 65


def _interp_to_efit(times: np.ndarray, values: np.ndarray,
                    efit_times: np.ndarray) -> np.ndarray:
    """Linear interp of one signal onto efit_times; NaN-safe, 0-filled fallback."""
    mask = np.isfinite(times) & np.isfinite(values)
    if mask.sum() < 2:
        return np.zeros(len(efit_times), dtype=np.float32)
    f = interp1d(times[mask], values[mask], kind="linear",
                 fill_value="extrapolate", bounds_error=False)
    out = f(efit_times).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _mag_col(row: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) for a magnetics column, with the DIII-D Ip erratum fix."""
    if name == "plasma_current" and row.get("source", "DIII-D") == "DIII-D" \
            and "magnetics_plasma_current_times" in row:
        times = fix_d3d_ip_times(row)
        return times, np.asarray(row["magnetics_plasma_current"], dtype=np.float32)
    return (np.asarray(row["magnetics_time"], dtype=np.float64),
            np.asarray(row[f"magnetics_{name}"], dtype=np.float32))


def full_features_d3d(row: dict) -> np.ndarray:
    """(T, 21) raw magnetics at efit_times — DIII-D feature view for Challenge 1."""
    efit_times = np.asarray(row["efit_times"], dtype=np.float64)
    cols = []
    for sig in D3D_SIGNALS:
        if f"magnetics_{sig}" in row:
            t, v = _mag_col(row, sig)
            cols.append(_interp_to_efit(t, v, efit_times))
        else:
            cols.append(np.zeros(len(efit_times), dtype=np.float32))
    return np.column_stack(cols)


def shared_features(row: dict) -> np.ndarray:
    """(T, 7) machine-agnostic features at efit_times — works on both machines.

    [Ip, solenoid, TF, mean(shaping), std(shaping), mean(upper)-mean(lower),
     mean(|shaping|)]
    """
    source = row.get("source", "DIII-D")
    efit_times = np.asarray(row["efit_times"], dtype=np.float64)
    if source == "DIII-D":
        shaping, up, down = D3D_SHAPING, D3D_SHAPING[0::2], D3D_SHAPING[1::2]
        solenoid, tf = "ECOILA", "bcoil"
    else:
        shaping, up, down = MAST_SHAPING, MAST_SHAPING[0::2], MAST_SHAPING[1::2]
        solenoid, tf = "sol_current", "tf_current"

    def col(name):
        t, v = _mag_col(row, name)
        return _interp_to_efit(t, v, efit_times)

    ip = col("plasma_current")
    sol = col(solenoid)
    tfc = col(tf)
    sh = np.column_stack([col(s) for s in shaping])          # (T, n_shaping)
    up_m = np.column_stack([col(s) for s in up]).mean(axis=1)
    dn_m = np.column_stack([col(s) for s in down]).mean(axis=1)
    feats = [ip, sol, tfc, sh.mean(axis=1), sh.std(axis=1), up_m - dn_m,
             np.abs(sh).mean(axis=1)]
    return np.column_stack(feats).astype(np.float32)


def as_psirz_stack(raw) -> np.ndarray:
    """Normalize efit_psirz to (T, 65, 65) float32 (train rows only)."""
    try:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            return arr
    except (ValueError, TypeError):
        pass
    return np.stack([np.stack([np.asarray(r, dtype=np.float32) for r in grid])
                     for grid in raw])
