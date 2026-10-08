# FusionEC26 — Reproduction Package (team brass-meridian-ops)

Reproduction package for the Fusion Equilibrium Challenge (Codabench
competition 17739), Final phase 2026-10-19 → 2026-10-26. Contains everything
the organizers need for a full rebuild: model source, pinned environment,
trained weights, training and inference entrypoints, per-machine data
provenance, and the compute declaration.

## Layout

```
train_entrypoint.sh      (d) training entrypoint — rebuild from scratch
predict_entrypoint.sh    (e) inference entrypoint — regenerate predictions
requirements-pin.txt     (b) pinned environment (full freeze, Python 3.12.3)
model/                   (c) trained weights (see SHA256SUMS)
  model_v2_FINAL.pkl         DIII-D sign-split model (also MAST psi routing)
  model_v2_FINAL-mixed.pkl   MAST q95/betaN scalar heads (DIII-D-trained)
cache_train.py / cache_test.py        data streaming + caching
train_v2.py / train_v2_signsplit.py   model training
predict_v2_signsplit.py / mast_predict_v2.py   inference
greens.py / mast_model.py / model_common.py    physics + features
score_cached.py / make_heldout_preds_v2.py / validate_local.py   validation
rule3_axis_variants.py / rule3fix_delta.py     Rule-3 fix verification
RULE3_AUDIT.md           compliance audit + fix log (transparency)
starter/                 official starter kit, vendored @ commit a674291
                         (Sophelio, MIT license; scorer code + validators)
SHA256SUMS               manifest of every file in this package
```

The starter kit's `parquet_data/` demo shots (Git LFS) are not vendored here;
they are not needed for training, inference, or validation (validators stream
reference inputs from Hugging Face). Get them from the upstream starter repo
if wanted.

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-pin.txt
./train_entrypoint.sh      # ~3.5 h CPU (dominated by one-time HF streaming)
./predict_entrypoint.sh    # ~1.2 h CPU; CONFIG_D3D/CONFIG_MAST select the fold
```

`predict_entrypoint.sh` defaults to the public-test configs; for the Final
phase set `CONFIG_D3D=diii_d_private_test CONFIG_MAST=mast_private_test`.
Data source: HF dataset `Sophelio/fusion-equilibrium-challenge` (streaming).

## Data provenance statement (per machine)

### DIII-D (Challenge 1)
- **Training data:** HF dataset `Sophelio/fusion-equilibrium-challenge`, config
  `diii_d_train`, shots 0–1529 minus held-out 800–819 (1,510 shots, ~326k
  frames), inputs **and targets** (targets are the Challenge-1 supervised
  data). Streamed once to a local cache; the v1.1.0 Ip time-axis erratum fix
  (`starter/data_fixes.fix_d3d_ip_times`) applied.
- **Model:** per-Ip-sign StandardScaler → PCA-80 on flattened 65×65 ψ →
  multi-output RidgeCV; per-scalar RidgeCV heads for q95/betaN. Features: 21
  raw magnetics channels + 9 Thomson summaries interpolated onto `efit_times`.
  Sign routing by mean Ip (inputs only).
- **Validation/selection:** kit scorer on held-out DIII-D train shots 800–819
  and 600–619 (never trained on). Dev-leaderboard scores were used only to
  choose among submitted variants (v1 → v2 direction), never to fit a constant.
- **Held-out score (kit scorer):** S = 0.9090 (shots 800–819). Dev leaderboard
  (submission 929900): d3d_S = 0.9081.

### MAST (Challenge 2, zero-shot — no MAST training data exists)
- **No MAST/MAST-U equilibrium reconstructions or derivatives are used in any
  component of the MAST pipeline.** There is no `mast_train`; no MAST target of
  any kind was read for training, fitting, calibration, normalization, or
  selection of the submitted model.
- **ψ (flux map):** pure physics, a=1, b=0, no fitted constants:
  `ψ = ψ_vac + G_plasma·Ip`. ψ_vac from axisymmetric vacuum Green's functions
  (`greens.py`) built from the shipped per-shot `coil_*` geometry (812
  conductor elements) and shipped coil currents; G_plasma is a sub-filament
  current blob (full width 0.80 m ≈ 2/3 of the shipped P-coil radial bore — a
  machine-geometry rule, same scale as MAST's published minor radius a ≈ 0.6 m)
  placed per frame by an input-only scan so the model's own O-point lands on
  MAST's design major radius (R0 = 0.85 m, midplane — public machine
  geometry). The O-point search region is the shipped P-coil bounding box
  (`plasma_region_mask` in `mast_predict_v2.py`).
- **q95 / betaN:** RidgeCV heads on 7 machine-agnostic features, trained on
  **DIII-D** train labels (other machines' equilibria are permitted). Inputs
  are standardized with a scaler fit on the MAST **test inputs** (label-free
  normalization, explicitly permitted). q95 is re-centered to a typical-ST
  literature prior (7.0; published ST q95 range ~5–12) with the DIII-D-train
  q95 std; per-frame variation comes from the input-driven head.
- **The scorer's `mast_envelope.npz` is never used as a model input, feature,
  loss, or prior.** (The dev-phase v2 predictor briefly used it as the O-point
  search mask; removed in the Rule-3 fix pass of 2026-10-08 and replaced by the
  P-coil bounding-box mask — with all fixes in, the pipeline reproduces the v2
  dev-fold predictions at per-shot R² = 0.9875 (mean over all 1,206 shots) with
  bitwise-identical scalars. Full details in `RULE3_AUDIT.md`.)
- **Demo shots:** the 3 starter-kit MAST demo parquets (which ship with
  targets) were used during development for sanity validation only; no constant
  in the final pipeline is fitted to them. Disclosed per the honesty
  requirement.
- Dev leaderboard (submission 929900): mast_S = 0.3585.

## Compute declaration

No GPU was used at any point. Wall-clock on one x86-64 workstation
(Python 3.12, single process), from run logs:

| Stage | Wall-clock |
|---|---|
| Stream + cache DIII-D train (1,530 shots, ~106 GB) | ≈ 3.05 h |
| Stream + cache public tests (874 DIII-D; 1,206 MAST) | ≈ 1.01 h |
| Training (all variant/final fits) | ≈ 0.4 h |
| Public-test prediction (both machines) | ≈ 0.15 h |
| Held-out predictions + kit scoring | ≈ 1.2 h |
| v1 baseline (superseded) + diagnostics | ≈ 4–6 h |
| **Total, entire project** | **≈ 10–13 CPU-h wall-clock** |

Far below the 24 GPU-hr A100-80GB ceiling under any CPU-equivalence; this is a
CPU-only (compute-light) entry.

## Rebuild notes

- **PCA determinism:** `PCA(random_state=0)` is pinned in `train_v2.py` /
  `train_v2_signsplit.py`, so rebuilds are deterministic. The shipped weights
  predate the pin (trained with an unseeded draw) — the shipped `.pkl` files
  are authoritative; a from-scratch rebuild converges to an
  equivalent-but-not-bit-identical PCA basis. RidgeCV and scalers are
  deterministic.
- **Streaming order:** HF streaming of `diii_d_train` was observed sequential;
  rebuilds must stream the same first 1,530 shots. Cache builders log shot
  counts and GB streamed so a rebuild can verify.

## Disclosures (mirrored in the methods report)

- **AI-assisted workflow:** this pipeline was written and iterated by AI coding
  agents (Kimi Code CLI) under human operator direction. Explicitly allowed by
  the organizers.
- **Dev-score variant selection:** dev-leaderboard scores guided the v1 → v2
  direction and the choice among submitted variants (permitted). No constant
  was fitted from dev scores.
- **Demo-shot validation:** the 3 kit demo shots (with targets) were used for
  sanity validation during development; no constant in the final pipeline is
  fitted to them.
- **Rule-3 fix history:** the dev-phase predictor used the scorer's envelope
  mask as its O-point search mask; replaced with P-coil bounding-box geometry
  for the Final (prediction-neutral, R² = 0.9875 vs dev-fold predictions).
- **Compute-light badge** declared here (the fact-sheet field was hidden by a
  platform bug at submission time).

## License

Our code: MIT (see `LICENSE`). The vendored starter kit (`starter/`) is MIT by
Sophelio (see `starter/LICENSE`), pinned at upstream commit `a674291`
(2026-08-18).
