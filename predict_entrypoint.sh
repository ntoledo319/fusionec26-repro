#!/usr/bin/env bash
# Inference entrypoint — regenerates the submission predictions from the trained
# weights. Run from the repo root (the fusion-equilibrium lane directory).
# CPU-only; ≈ 1.2 h wall-clock (dominated by one-time test-input streaming).
set -euo pipefail
PY=.venv/bin/python

# CONFIG pair: public test (dev-phase artifacts) or private test (Final phase).
# Final phase: CONFIG_D3D=diii_d_private_test CONFIG_MAST=mast_private_test
CONFIG_D3D=${CONFIG_D3D:-diii_d_public_test}
CONFIG_MAST=${CONFIG_MAST:-mast_public_test}
OUT=${OUT:-submission_regen}
mkdir -p "$OUT"

# 1. Stream + cache the test inputs once (~52 GB DIII-D, ~5 GB MAST).
$PY cache_test.py --config "$CONFIG_D3D"
$PY cache_test.py --config "$CONFIG_MAST"

# 2. DIII-D predictions (Challenge 1).
$PY predict_v2_signsplit.py --model model/model_v2_FINAL.pkl \
    --cache-config "$CONFIG_D3D" --out "$OUT/${CONFIG_D3D}.npz"

# 3. MAST predictions (Challenge 2, zero-shot physics + DIII-D-trained scalar
#    heads; no MAST targets exist or are used).
#    RULE-3: mast_predict_v2.py must be the FIXED version (P-coil box mask,
#    no mast_envelope.npz) before the Final run — see ../RULE3_AUDIT.md.
$PY mast_predict_v2.py --model model/model_v2_FINAL.pkl \
    --scalar-model model/model_v2_FINAL-mixed.pkl \
    --cache-config "$CONFIG_MAST" --out "$OUT/${CONFIG_MAST}.npz"

# 4. Kit structural validation, then zip both npz at the zip root.
$PY starter/validate_submission.py "$OUT/${CONFIG_D3D}.npz" --config "$CONFIG_D3D" --max-shots 0
$PY starter/validate_submission.py "$OUT/${CONFIG_MAST}.npz" --config "$CONFIG_MAST" --max-shots 0
python3 - "$OUT" <<'EOF'
import pathlib, sys, zipfile
out = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(out / "submission.zip", "w") as z:
    for p in out.glob("*.npz"):
        z.write(p, p.name)
print("wrote", out / "submission.zip")
EOF
