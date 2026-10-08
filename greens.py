"""Axisymmetric vacuum Green's functions for poloidal flux — machine-agnostic
physics features for the cross-machine (MAST) transfer.

Physics: a toroidal current filament of radius Rc at height Zc carrying current
I [A] produces poloidal flux (per radian, EFIT's V·s/rad convention)

    psi(R,Z) = mu0 * sqrt(R*Rc) * [ (2/k - k) K(k^2) - (2/k) E(k^2) ] * I / (2 pi)
             = mu0 * sqrt(R*Rc)/k * [ (1 - k^2/2) K(k^2) - E(k^2) ] * I / pi

    k^2 = 4 R Rc / ((R+Rc)^2 + (Z-Zc)^2)

K, E = complete elliptic integrals (scipy.special.ellipk/ellipe take m = k^2).
Filaments are spread over their conductor cross-section as sub-filaments to
soften the k -> 1 singularity when a coil sits close to (or inside) the grid.

Units handled per machine (see starter README "Cross-machine convention notes"):
  DIII-D F-coils : kA*turn  -> x1000 A*turn, filament at rectangle center
  DIII-D ECOILA  : kA, EFIT models the group as 48 single-turn elements spread
                   over the rectangle -> 48 sub-filaments, each I x1000 A
  MAST P-coils   : kA*turn total per coil -> x1000 A*turn spread over the coil's
                   N conductor elements (N = rows sharing the input column)
  MAST solenoid  : kA per turn -> each of 656 elements carries I x1000 A
  plasma current : kA on both machines -> x1000 A, filament at an estimated
                   current centroid (fit-time: measured axis; test-time: the
                   vacuum-field extremum or a fixed typical position)
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi


def green_filament(R: np.ndarray, Z: np.ndarray, Rc: float, Zc: float,
                   reg: float = 0.02) -> np.ndarray:
    """psi per ampere [Wb/rad/A] at grid (R,Z) from a unit filament at (Rc,Zc).
    R, Z: broadcastable arrays (meters). reg: softening length (m)."""
    R = np.asarray(R, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    k2 = 4.0 * R * Rc / ((R + Rc) ** 2 + (Z - Zc) ** 2 + reg ** 2)
    k2 = np.clip(k2, 1e-12, 1.0 - 1e-10)
    k = np.sqrt(k2)
    return MU0 * np.sqrt(np.maximum(R * Rc, 1e-12)) / k * (
        (1.0 - 0.5 * k2) * ellipk(k2) - ellipe(k2)) / np.pi


def green_rectangle(R: np.ndarray, Z: np.ndarray, Rc: float, Zc: float,
                    w: float, h: float, n_r: int, n_z: int) -> np.ndarray:
    """Green's function of a conductor rectangle (center Rc,Zc; width w, height
    h) as the mean of n_r x n_z sub-filaments -> psi per ampere-TURN x turns...
    i.e. returns psi per (A * total-turns) when the caller multiplies by the
    total ampere-turns: sub-filaments share the total ampere-turns equally."""
    g = np.zeros(np.broadcast(R, Z).shape, dtype=np.float64)
    rs = np.linspace(-0.5, 0.5, n_r) * w if n_r > 1 else np.array([0.0])
    zs = np.linspace(-0.5, 0.5, n_z) * h if n_z > 1 else np.array([0.0])
    for dr in rs:
        for dz in zs:
            g += green_filament(R, Z, Rc + dr, Zc + dz)
    return g / (len(rs) * len(zs))


class MachineGreen:
    """Per-coil-group Green's maps on the machine's 65x65 flux grid.

    groups: list of (name, G_map [65,65] psi per ampere-turn-unit-of-column)
    where the unit of column is exactly the shipped current value x1000
    (kA or kA*turn both become amperes/ampere-turns after x1000).
    """

    def __init__(self, groups: list[tuple[str, np.ndarray]], grid_R, grid_Z):
        self.names = [g[0] for g in groups]
        self.G = np.stack([g[1] for g in groups])       # (n_groups, 65, 65)
        self.grid_R = np.asarray(grid_R, float)
        self.grid_Z = np.asarray(grid_Z, float)

    def vacuum_psi(self, currents_kX: np.ndarray) -> np.ndarray:
        """currents: (T, n_groups) in shipped units (kA / kA*turn).
        Returns psi_vac (T, 65, 65) in Wb/rad."""
        return np.einsum("tg,gij->tij", currents_kX * 1000.0, self.G)


def build_d3d_green(row: dict) -> MachineGreen:
    """From any DIII-D row's coil_* geometry (19 lumped rectangles)."""
    gR = np.asarray(row["efit_grid_R"], float)
    gZ = np.asarray(row["efit_grid_Z"], float)
    R, Z = np.meshgrid(gR, gZ, indexing="xy")  # wait: (65,65) with R varying along columns
    return _build_d3d(row, R, Z, gR, gZ)


def _build_d3d(row, R, Z, gR, gZ):
    cic = list(row["coil_input_column"])
    cR = np.asarray(row["coil_R"], float)
    cZ = np.asarray(row["coil_Z"], float)
    cW = np.asarray(row["coil_width"], float)
    cH = np.asarray(row["coil_height"], float)
    groups = []
    for j, col in enumerate(cic):
        name = col.replace("magnetics_", "")
        if name == "ECOILA":
            # EFIT: 48 single-turn elements over the rectangle; current in kA.
            # Model: 2 x 24 sub-filaments, each carrying I (not I/48) x1000 A.
            g = green_rectangle(R, Z, cR[j], cZ[j], cW[j], cH[j], 2, 24) * 48.0
        else:
            # F-coils: total ampere-turns shipped (kA*turn) -> x1000.
            g = green_rectangle(R, Z, cR[j], cZ[j], cW[j], cH[j], 3, 3)
        groups.append((name, g))
    return MachineGreen(groups, gR, gZ)


def build_mast_green(row: dict) -> MachineGreen:
    """From a MAST row's coil_* geometry (812 conductor elements)."""
    gR = np.asarray(row["efit_grid_R"], float)
    gZ = np.asarray(row["efit_grid_Z"], float)
    R, Z = np.meshgrid(gR, gZ, indexing="xy")
    cic = list(row["coil_input_column"])
    cR = np.asarray(row["coil_R"], float)
    cZ = np.asarray(row["coil_Z"], float)
    cW = np.asarray(row["coil_width"], float)
    cH = np.asarray(row["coil_height"], float)
    by_col: dict[str, list[int]] = {}
    for j, col in enumerate(cic):
        by_col.setdefault(col, []).append(j)
    groups = []
    for col, idx in sorted(by_col.items()):
        name = col.replace("magnetics_", "").replace("_current", "")
        n = len(idx)
        g = np.zeros_like(R)
        for j in idx:
            # each element is one turn.
            #  - P-coils ship kA*turn TOTAL per coil: one turn carries I*1000/n
            #  - solenoid ships kA per turn: one turn carries I*1000
            g += green_rectangle(R, Z, cR[j], cZ[j], cW[j], cH[j], 2, 2)
        if name == "sol":
            pass                # map is per kA of shipped sol_current
        else:
            g = g / n           # map is per kA*turn of shipped p*_current
        groups.append((name, g))
    return MachineGreen(groups, gR, gZ)


def plasma_filament_green(grid_R, grid_Z, Rax: float, Zax: float,
                          spread: float = 0.15) -> np.ndarray:
    """Plasma as a blob of current around (Rax, Zax): mean of sub-filaments
    over a `spread`-scale cross -> psi per ampere of Ip."""
    R, Z = np.meshgrid(grid_R, grid_Z, indexing="xy")
    return green_rectangle(R, Z, Rax, Zax, 2 * spread, 2 * spread, 5, 5)
