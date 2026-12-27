#!/usr/bin/env bash
set -euo pipefail
# Fast 1-Slab Smoke Test Launcher for PHerc1545 Baseline v2 (Z=[8960,10240), Y=[0,7506), X=[0,7506))
# Verifies end-to-end fused Stage 1+1B, SlabExtractStreamer (aff_boost=2.0, H3), face_embed_cache,
# stitch v3.3, remesh v3.2, verify_tifxyz (20961x7506x7506), and fast_studio 100% in ~4 min!
exec /home/ubuntu/qual-reverse-eng/.venv/bin/python \
  /home/ubuntu/qual-reverse-eng/runs/pherc1545_v2/run_pherc1545_v2.py \
  --run-dir /home/ubuntu/qual-reverse-eng/runs/pherc1545_v2_smoke \
  --run-id pherc1545_v2_smoke \
  --summary-name pherc1545_v2_smoke_summary.json \
  --bbox 8960 10240 0 7506 0 7506 \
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
