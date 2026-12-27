#!/usr/bin/env bash
set -euo pipefail
# Full-Height, Full-Width PHerc1545 Baseline v2 Production Launcher
# BBox: Z=[0,20960), Y=[0,7506), X=[0,7506) (even-aligned for 2-vx embed_aff.zarr; vol_shape=20961x7506x7506)
# Note: --tta / --tta-z-min tuned from @infra-data L4 Z-profile audit + @coordinator sign-off!
exec /home/ubuntu/qual-reverse-eng/.venv/bin/python \
  /home/ubuntu/qual-reverse-eng/runs/pherc1545_v2/run_pherc1545_v2.py \
  --run-dir /home/ubuntu/qual-reverse-eng/runs/pherc1545_v2 \
  --run-id pherc1545_v2 \
  --summary-name pherc1545_v2_summary.json \
  --bbox 0 20960 0 7506 0 7506 \
  --checkpoint /home/ubuntu/qual-reverse-eng/runs/surface_model_v2_1545/surface_model_v2_1545_ema.pt \
  --infer-batch-size 24 \
  --compile-mode max-autotune-no-cudagraphs \
  --tta mirror_x \
  --tta-z-min 15360 \
  --face-cache-half-width 16 \
  --face-cache-band-thr 0.35 \
  --stream-jobs 28 \
  --stitch-jobs 48 \
  --export-jobs 32 \
  --micro-crack-bridge \
  --v33-stitch \
  --rescue-embed-dist 0.70 \
  --v32-remesh \
  --max-feuilles 2400 \
  --min-area-mm2 40.0 \
  --dump-min-feuille-area-mm2 0.0 \
  --n-unwraps 0 \
  --studio-batch-size 32 \
  --sign-mode both \
  --skip-completed \
  "$@"
