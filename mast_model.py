"""MAST v2 physics model — single source of truth for the MAST submission.

psi_pred = psi_vac + G_plasma(spread, axis) * Ip      [a = 1, b = 0: pure SI
physics, no fitted constants, no MAST labels used anywhere]

  - psi_vac: sum of coil-group Green's maps x shipped currents (turns folded
    per the starter README units note)
  - G_plasma: current blob (sub-filament spread) at a fixed axis =
    MAST design R0 = 0.85 m, midplane (public machine geometry), with
    spread = 0.40 m: blob full width 0.80 m ≈ 2/3 of the shipped P-coil
    radial bore (0.46–1.72 m → 1.25 m channel) and the same scale as MAST's
    published minor radius (a ≈ 0.6 m).
    Machine-geometry rule only — no MAST equilibrium data, no envelope.
  - q95 / betaN: RidgeCV heads on the 7 shared machine-agnostic features,
    trained on DIII-D train labels, inputs standardized with a scaler fit on
    the MAST public-test INPUTS (inputs are public; no labels touched)
"""
from __future__ import annotations

import numpy as np

from greens import MachineGreen, build_mast_green, plasma_filament_green

MAST_COILS = [f"p{i}{ul}" for i in range(2, 7) for ul in "lu"] + ["sol"]
SPREAD = 0.40
AXIS = (0.85, 0.00)   # MAST design R0, midplane (public machine geometry)


def predict_mast_psi(C: np.ndarray, g: MachineGreen) -> np.ndarray:
    """C: (T,14) coil currents at efit_times (order: MAST_COILS, tf, efps, Ip).
    Returns (T,65,65) float64."""
    Ic = C[:, :len(MAST_COILS)]
    Ip = C[:, 13]
    vac = g.vacuum_psi(Ic)
    Gp = plasma_filament_green(g.grid_R, g.grid_Z, AXIS[0], AXIS[1],
                               spread=SPREAD)
    return vac + (Ip * 1000.0)[:, None, None] * Gp[None]
