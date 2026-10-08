#!/usr/bin/env bash
# Training entrypoint — rebuilds the submitted models from scratch.
# Run from the repo root (the fusion-equilibrium lane directory).
# CPU-only; total ≈ 3.5 h wall-clock, dominated by one-time data streaming.
set -euo pipefail
PY=.venv/bin/python   # Python 3.12.3; see requirements-pin.txt

# 1. Stream + cache DIII-D training data (shots 0-829, then 830-1529; ~106 GB).
#    Source: HF dataset Sophelio/fusion-equilibrium-challenge, config diii_d_train.
$PY cache_train.py --n-shots 830
$PY cache_train.py --n-shots 1530 --skip 830 --shard-offset 9

# 2. Train the DIII-D sign-split model (also supplies MAST psi routing heads).
#    1,510 shots (0-1529 minus held-out 800-819), PCA-80, magnetics+Thomson.
#    NOTE: pin PCA random_state before the Final rebuild (see README "Rebuild notes").
$PY train_v2_signsplit.py --shots 1530 --exclude 800-819 \
    --components 80 --features magthom --tag FINAL

# 3. Train the mixed-population model supplying the MAST q95/betaN heads
#    (DIII-D labels only; no MAST data anywhere in training).
$PY train_v2.py --shots 1530 --components 80 --features magthom --tag FINAL-mixed

# Outputs: model/model_v2_FINAL.pkl, model/model_v2_FINAL-mixed.pkl
# Optional held-out verification (DIII-D labels, kit scorer):
#   $PY predict_v2_signsplit.py --model model/model_v2_FINAL.pkl --shots 800-819 --out heldout.npz
#   $PY score_cached.py --pred heldout.npz --shots 800-819 --tag rebuild
