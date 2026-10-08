"""Stream the first N diii_d_train shots and cache everything needed to train
and held-out-score model variants WITHOUT re-streaming:

  cache/train_shard_XXX.npz  (100 shots each)
    Xf   (F,21) float32  full DIII-D magnetics features (Ip erratum fixed)
    Xs   (F,7)  float32  shared machine-agnostic features
    Xt   (F,9)  float32  Thomson summary features (+valid flag)
    Y    (F,4225) float32 flattened psirz
    Q,B  (F,) float64 q95, betaN
    SH   (F,) int32 stream shot index
  cache/train_meta.npz
    coil geometry of shot 0, efit_grid_R/Z of shot 0, per-shot stats

Shots are streamed sequentially; shard k holds shots [100k, 100k+100).
Approximate streamed MB is logged (sum of array nbytes per row).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.interpolate import interp1d

from model_common import as_psirz_stack, full_features_d3d, shared_features

REPO_ID = "Sophelio/fusion-equilibrium-challenge"
SHARD = 100


def _interp_series(t: np.ndarray, v: np.ndarray, efit_times: np.ndarray) -> np.ndarray:
    m = np.isfinite(t) & np.isfinite(v)
    if m.sum() < 2:
        return np.zeros(len(efit_times), dtype=np.float32)
    f = interp1d(t[m], v[m], kind="linear", fill_value="extrapolate",
                 bounds_error=False)
    return np.nan_to_num(f(efit_times), nan=0.0).astype(np.float32)


def thomson_features(row: dict) -> np.ndarray:
    """(T, 9): core peak Te, core mean Te, core peak ne, core peak p, core int p,
    core Te peakedness, edge peak Te, edge peak ne, valid flag — on efit_times."""
    efit_times = np.asarray(row["efit_times"], dtype=np.float64)
    T = len(efit_times)
    out = np.zeros((T, 9), dtype=np.float32)
    try:
        tt = np.asarray(row["thomson_core_times"], dtype=np.float64)
        Te = np.asarray(row["thomson_core_Te"], dtype=np.float64)  # (S, C)
        ne = np.asarray(row["thomson_core_ne"], dtype=np.float64)
        if Te.ndim == 2 and Te.size and ne.ndim == 2 and ne.size:
            S = min(Te.shape[0], ne.shape[0], len(tt))
            Te, ne, tt = Te[:S], ne[:S], tt[:S]
            with np.errstate(invalid="ignore"):
                p = ne * Te
                peak_Te = np.nanmax(Te, axis=1)
                mean_Te = np.nanmean(Te, axis=1)
                peak_ne = np.nanmax(ne, axis=1)
                peak_p = np.nanmax(p, axis=1)
                int_p = np.nansum(p, axis=1)
                peakiness = peak_Te / np.maximum(mean_Te, 1e-9)
            for j, s in enumerate([peak_Te, mean_Te, peak_ne, peak_p, int_p,
                                   peakiness]):
                out[:, j] = _interp_series(tt, s, efit_times)
            out[:, 8] = 1.0
    except (KeyError, ValueError, TypeError):
        pass
    try:
        tt = np.asarray(row["thomson_edge_times"], dtype=np.float64)
        Te = np.asarray(row["thomson_edge_Te"], dtype=np.float64)
        ne = np.asarray(row["thomson_edge_ne"], dtype=np.float64)
        if Te.ndim == 2 and Te.size and ne.ndim == 2 and ne.size:
            S = min(Te.shape[0], ne.shape[0], len(tt))
            Te, ne, tt = Te[:S], ne[:S], tt[:S]
            with np.errstate(invalid="ignore"):
                out[:, 6] = _interp_series(tt, np.nanmax(Te, axis=1), efit_times)
                out[:, 7] = _interp_series(tt, np.nanmax(ne, axis=1), efit_times)
    except (KeyError, ValueError, TypeError):
        pass
    return out


def row_nbytes(row: dict) -> int:
    tot = 0
    for v in row.values():
        try:
            tot += np.asarray(v).nbytes
        except (ValueError, TypeError):
            pass
    return tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shots", type=int, default=830)
    ap.add_argument("--skip", type=int, default=0,
                    help="skip this many leading shots (cache [skip, n-shots))")
    ap.add_argument("--shard-offset", type=int, default=0,
                    help="first shard index (avoid overwriting earlier shards)")
    ap.add_argument("--out", type=Path, default=Path("cache"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(REPO_ID, "diii_d_train", split="train", streaming=True)
    buf = {k: [] for k in ("Xf", "Xs", "Xt", "Y", "Q", "B", "SH")}
    stats, meta = [], {}
    nbytes = 0
    t0 = time.time()

    def flush(shard_idx: int, n_in_shard: int):
        arrs = {k: np.concatenate(v) for k, v in buf.items()}
        p = args.out / f"train_shard_{shard_idx:03d}.npz"
        np.savez(p, **arrs)
        print(f"  saved {p} shots={n_in_shard} frames={len(arrs['Y'])} "
              f"({p.stat().st_size / 1e6:.0f} MB)", flush=True)
        for k in buf:
            buf[k] = []

    shard, in_shard = args.shard_offset, 0
    for i, row in enumerate(ds):
        if i < args.skip:
            continue
        if i >= args.n_shots:
            break
        nbytes += row_nbytes(row)
        efit_times = np.asarray(row["efit_times"], dtype=np.float64)
        T = len(efit_times)
        psi = as_psirz_stack(row["efit_psirz"])
        n = min(T, psi.shape[0])
        Xf = full_features_d3d(row)[:n]
        buf["Xf"].append(Xf)
        buf["Xs"].append(shared_features(row)[:n])
        buf["Xt"].append(thomson_features(row)[:n])
        buf["Y"].append(psi[:n].reshape(n, -1))
        q = np.asarray(row["efit_q95"], dtype=np.float64).ravel()[:n]
        b = np.asarray(row["efit_beta_n"], dtype=np.float64).ravel()[:n]
        buf["Q"].append(q)
        buf["B"].append(b)
        buf["SH"].append(np.full(n, i, dtype=np.int32))
        ip = Xf[:, -1]
        stats.append(dict(
            i=i, T=int(T),
            ip_max=float(np.max(ip)), ip_mean=float(np.mean(ip)),
            mag_len=int(len(row["magnetics_time"])),
            psi_mean=float(np.mean(psi)), psi_std=float(np.std(psi)),
            q95_mean=float(np.nanmean(q)), beta_mean=float(np.nanmean(b)),
            n_thomson_core=int(np.asarray(row["thomson_core_Te"]).shape[-1])
            if row.get("thomson_core_Te") is not None else 0,
        ))
        if i == args.skip and not meta:
            meta = {k: np.asarray(row[k]) for k in
                    ("coil_R", "coil_Z", "coil_width", "coil_height",
                     "coil_angle1", "coil_angle2", "coil_name",
                     "coil_input_column", "efit_grid_R", "efit_grid_Z")}
        in_shard += 1
        if in_shard == SHARD:
            flush(shard, in_shard)
            shard, in_shard = shard + 1, 0
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  shot {i + 1}/{args.n_shots}  {el:.0f}s  "
                  f"~{nbytes / 1e6:.0f} MB streamed  "
                  f"eta {el / (i + 1) * (args.n_shots - i - 1) / 60:.0f} min",
                  flush=True)
    if in_shard:
        flush(shard, in_shard)
    if args.shard_offset == 0:
        np.savez(args.out / "train_meta.npz", **meta)
        (args.out / "train_stats.json").write_text(json.dumps(stats))
    else:
        (args.out / f"train_stats_{args.shard_offset}.json").write_text(
            json.dumps(stats))
    print(f"DONE {args.n_shots} shots, ~{nbytes / 1e9:.2f} GB streamed, "
          f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
