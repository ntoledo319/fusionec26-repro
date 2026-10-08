"""Stream a public-test config ONCE and cache everything prediction pipelines
need, so model iteration never re-streams:

  cache/{config}_shots.npz   per-shot features stacked with shot-index column
    For diii_d_public_test: X (T,21) float32 full magnetics (Ip fix applied),
      XT (T,9) Thomson summaries, ET (T,) efit_times, SHOT (T,) int32
    For mast_public_test: X (T,7) shared features, C (T,11) coil currents
      (p2l..p6u, sol order) + Ip + tf + efps = (T,14), XT (T,9) Thomson,
      ET (T,) efit_times, SHOT (T,) int32
  cache/{config}_meta.npz    coil geometry of shot 0 + grid R/Z + efit_times per shot
  cache/{config}_stats.json  per-shot stats for the distribution-shift analysis
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

from cache_train import thomson_features, row_nbytes
from model_common import full_features_d3d, shared_features

REPO_ID = "Sophelio/fusion-equilibrium-challenge"
MAST_COILS = [f"p{i}{ul}" for i in range(2, 7) for ul in "lu"] + ["sol"]


def _interp(t, v, et):
    from scipy.interpolate import interp1d
    m = np.isfinite(t) & np.isfinite(v)
    if m.sum() < 2:
        return np.zeros(len(et), dtype=np.float32)
    return np.nan_to_num(
        interp1d(t[m], v[m], kind="linear", fill_value="extrapolate",
                 bounds_error=False)(et), nan=0.0).astype(np.float32)


def mast_coil_currents(row):
    """(T, 14): p2l..p6u, sol, tf, efps, plasma_current on efit_times."""
    et = np.asarray(row["efit_times"], dtype=np.float64)
    mt = np.asarray(row["magnetics_time"], dtype=np.float64)
    cols = []
    for c in MAST_COILS + ["tf", "efps"]:
        cols.append(_interp(mt, np.asarray(row[f"magnetics_{c}_current"], float),
                            et))
    cols.append(_interp(mt, np.asarray(row["magnetics_plasma_current"], float),
                        et))
    return np.column_stack(cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["diii_d_public_test", "mast_public_test",
                                         "diii_d_private_test", "mast_private_test"],
                    required=True)
    ap.add_argument("--max-shots", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("cache"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    split = "private_test" if "private" in args.config else "public_test"
    ds = load_dataset(REPO_ID, args.config, split=split, streaming=True)
    bufs: dict[str, list] = {}
    stats, meta = [], {}
    nbytes, n = 0, 0
    t0 = time.time()
    for i, row in enumerate(ds):
        if args.max_shots and i >= args.max_shots:
            break
        nbytes += row_nbytes(row)
        et = np.asarray(row["efit_times"], dtype=np.float64)
        T = len(et)
        if args.config == "diii_d_public_test":
            X = full_features_d3d(row)
            bufs.setdefault("X", []).append(X)
            ip = X[:, -1]
        else:
            bufs.setdefault("X", []).append(shared_features(row))
            C = mast_coil_currents(row)
            bufs.setdefault("C", []).append(C)
            ip = C[:, -1]
        bufs.setdefault("XT", []).append(thomson_features(row))
        bufs.setdefault("ET", []).append(et.astype(np.float64))
        bufs.setdefault("SHOT", []).append(np.full(T, i, dtype=np.int32))
        stats.append(dict(i=i, T=int(T),
                          ip_max=float(np.max(ip)), ip_mean=float(np.mean(ip)),
                          mag_len=int(len(row["magnetics_time"]))))
        if i == 0:
            meta = {k: np.asarray(row[k]) for k in
                    ("coil_R", "coil_Z", "coil_width", "coil_height",
                     "coil_angle1", "coil_angle2", "coil_name",
                     "coil_input_column", "efit_grid_R", "efit_grid_Z")}
        n = i + 1
        if n % 50 == 0:
            el = time.time() - t0
            print(f"  {n} shots  {el:.0f}s  ~{nbytes / 1e6:.0f} MB streamed",
                  flush=True)
    arrs = {k: np.concatenate(v) for k, v in bufs.items()}
    p = args.out / f"{args.config}_shots.npz"
    np.savez(p, **arrs)
    np.savez(args.out / f"{args.config}_meta.npz", **meta)
    (args.out / f"{args.config}_stats.json").write_text(json.dumps(stats))
    print(f"DONE {args.config}: {n} shots, ~{nbytes / 1e9:.2f} GB, "
          f"{p} ({p.stat().st_size / 1e6:.0f} MB), {time.time() - t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
