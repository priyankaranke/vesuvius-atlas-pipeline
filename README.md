# Vesuvius Surface Pipeline

End-to-end, scroll-agnostic CT segmentation, continuous surface reconstruction, **100% Studio Ink inference**, **Text Clarity ranking**, and interactive 2D/3D web dashboards (`:8911` & `:8910`) for Herculaneum papyrus scrolls — engineered for **1× NVIDIA GH200** and **2× NVIDIA GH200** (over 50 Gbps private VPC).

Zero hardcoded scroll names, volume shapes, Z-ranges, S3 URLs, or umbilicus coordinates: point `work/pipeline/run_scroll_e2e.py` at **any** Vesuvius Zarr volume URL (or local Zarr path) and it automatically detects geometry, reconstructs full-scroll `.tifxyz` surfaces, runs 100% Studio Ink + Text Clarity scoring, registers live in both dashboards, and optionally packages lossless `.tar.zst` archives.

---

## Architecture Overview

```text
CT Zarr URL (HTTP/S3 or local)
  │
  ├─► Stage 0   [work/pipeline/scroll_config.py]
  │              Auto-detect (D,H,W), voxel_um, tight papyrus bbox, umbilicus centerline
  │              in <1s via multiscale pyramid + auto-discover ATLAS-15k / seed surfaces
  │
  ├─► Stage 1   [work/surface_model/train.py]  (optional warm-start finetune)
  │              Warm-start SurfaceModel (78.7M, Conv3d + ViT + 2-vx joint embedding head)
  │
  ├─► Stage 1+B [work/stage1_infer/infer_fused.py || work/perf_r2/slab_streamer.py]
  │              Fused Stage 1+1B inference overlapped with streaming fragment extraction
  │              (1× GH200 or 2× GH200 640-vx cube-aligned Z-sharded over private VPC)
  │              + face_embed_cache (CPU seam oracle cache)
  │
  ├─► Stage 2   [work/stage2_stitch/ + work/stage1b_embed/]
  │              stitch_raccords (v3.3 pass 1) → score_seams_embed (face cache + GPU)
  │              → stitch_raccords (v3.3 pass 2, --rescue-embed-dist 0.70)
  │              → export_and_render (v3.2 remesh) → exact-shape verify_tifxyz
  │
  ├─► Stage 3   [work/fast_refit/fast_studio.py + text_clarity.py + prebake_gallery_thumbs.py]
  │              100% Studio Ink (1× GH200 3-shard or 2× GH200 6-shard)
  │              + Text Clarity score (0..100 + stroke/valley/CC/row sub-metrics)
  │              + Submission Turbo (48%) pre-baked WebP thumbnails (subturbo_v2)
  │
  ├─► Stage 4   [work/dashboard/]
  │              Live auto-discovery in :8911 Fast Ink Gallery & :8910 3D WebGL Dashboard
  │              (both default-sorted by Text Clarity ↓)
  │
  └─► Stage 5   [work/pipeline/archive_scroll.py]
                 Lossless .tifxyz + Studio Ink .tar.zst bundles + SHA256SUMS.txt
                 + standalone rehydrate_scroll.py + optional rclone upload & intermediate offload
```

---

## Quick Start (Any New Scroll)

See **[REPRODUCE.md](REPRODUCE.md)** for full environment setup, checkpoint acquisition, 1× vs 2× GH200 commands, dashboard launch, verification gates, and archive rehydration.

### 1. Inspect Any Scroll Geometry (Zero GPU, `<1s` on GH200)
```bash
python work/pipeline/scroll_config.py \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --datasets-root ./datasets \
  --out ./runs/my_scroll_config.json
```

### 2. Run Full Pipeline End-to-End (1× GH200)
```bash
python work/pipeline/run_scroll_e2e.py \
  --scroll <SCROLL_ID> \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --single-gpu \
  --mode fast \
  --base-checkpoint ./runs/surface_model_v2/surface_model_v2_ema.pt \
  --studio-checkpoint /path/to/studio/model.safetensors \
  --fli-repo /path/to/first-letters-inference-optimized \
  --archive
```

### 3. Run Full Pipeline End-to-End (2× GH200 over Private VPC)
```bash
python work/pipeline/run_scroll_e2e.py \
  --scroll <SCROLL_ID> \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --hosts <HOST_A_PRIVATE_IP>,<HOST_B_PRIVATE_IP> \
  --mode fast \
  --base-checkpoint ./runs/surface_model_v2/surface_model_v2_ema.pt \
  --studio-checkpoint /path/to/studio/model.safetensors \
  --fli-repo /path/to/first-letters-inference-optimized \
  --archive --offload-intermediates
```
*(Add `--dry-run` to inspect auto-detected geometry, dual-GPU Z-split, and execution plan before running on GPU.)*

### 4. Launch Interactive Dashboards (`:8911` & `:8910`)
```bash
# Ultra-fast 2D Ink Gallery (:8911) — default sorted by Text Clarity ↓
python work/dashboard/fast_gallery_server.py \
  --host 127.0.0.1 --port 8911 --runs-dir ./runs --stars-file ./runs/gallery_stars.json

# Full 3D WebGL + 2D Studio Ink Dashboard (:8910) — default sorted by Text Clarity ↓
python work/dashboard/dashboard_server.py \
  --host 127.0.0.1 --port 8910 --runs-dir ./runs --pins-file ./runs/dashboard_pins.json --prewarm
```

---

## Repository Map

| Directory | Purpose |
|---|---|
| `work/pipeline/` | Hardware auto-detection & portable fallbacks (`hw_profile.py`), scroll-agnostic geometry auto-detection (`scroll_config.py`), unified 1×/2× GH200 E2E runner (`run_scroll_e2e.py`), Stage 5 archiver/rehydrator (`archive_scroll.py`) |
| `work/surface_model/` | `SurfaceModel` 3D architecture, targets, losses, dataset prep, and warm-start trainer |
| `work/stage1_infer/` | Fused Stage 1+1B tiled inference (`infer_fused.py`, `fused_model.py`, `tiling.py`, `face_embed_cache.py`) |
| `work/perf_r2/` | Streaming slab fragment extractor (`slab_streamer.py`, `aff_boost=2.0`, `--micro-crack-bridge`) |
| `work/stage1b_embed/` | Seam embedding oracle (`score_seams_embed.py`) |
| `work/stage2_stitch/` | `stitch_raccords.py` (v3.3), `export_and_render.py` (v3.2 remesh), `verify_tifxyz.py` |
| `work/fast_refit/` | GPU-resident Studio Ink (`fast_studio.py`), `text_clarity.py`, CT slab caching & ROI refit |
| `work/dashboard/` | `:8911` Fast Ink Gallery (`fast_gallery_server.py`), `:8910` 3D Dashboard (`dashboard_server.py`), `prebake_gallery_thumbs.py` |
| `work/v2_data/` & `work/v2_synth/` | Multi-scroll training data mining, similarity scoring, and 3D synthetic augmentations |
| `work/tests/` & `work/v2_diag/` | Parity benchmarks, locked Slab A/B verifier, Studio subset verifier, and repo generalization gate |
| `work/perf_10x/` | Performance profiling scorecard (`SCORECARD.md` & `scorecard.json`) |

---

## Verification & Quality Gates

All code changes are gated by automated unit, parity, and generalization tests:
- **Scroll generalization & clean repo gate:** `python work/tests/verify_repo_gate.py`
- **Pipeline & archiver tests:** `python work/pipeline/test_scroll_config.py && python work/pipeline/test_pipeline_e2e.py`
- **Dashboard (`:8911` & `:8910`) tests:** `python work/dashboard/test_fast_gallery.py && python work/dashboard/test_dashboard.py`
- **Performance & parity gates:** `work/tests/test_perf_parity.py`, `work/tests/verify_slab_gate.py`, `work/tests/verify_studio_subset.py`
