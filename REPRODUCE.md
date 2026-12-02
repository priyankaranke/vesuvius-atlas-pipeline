# Turnkey Reproduction Guide (`REPRODUCE.md`)

Complete, self-contained instructions so any fresh engineer or autonomous agent pointed strictly at `https://github.com/priyankaranke/vesuvius-atlas-pipeline` and a new scroll CT Zarr URL can reproduce the entire pipeline end-to-end on **1× GH200** or **2× GH200** without tribal knowledge.

---

## 1. System & Python Environment Setup

### Hardware Requirements
- **Minimum (1× GPU):** 1× NVIDIA GH200 480GB (96–98 GiB HBM3, 64 ARM Grace CPU cores, 480+ GiB RAM, ≥1.5 TB NVMe scratch; works on H100/H200 80–141 GiB with adjusted `--infer-batch-size`).
- **Recommended (2× GPU Cluster):** 2× GH200 connected over private VPC (`<1 ms` RTT, `≥25–50 Gbps` TCP) with passwordless SSH between Host A and Host B.

### Install Dependencies (Ubuntu 22.04/24.04, CUDA 12.8+)
```bash
sudo apt-get update && sudo apt-get install -y build-essential g++ zstd rsync tmux git
git clone https://github.com/priyankaranke/vesuvius-atlas-pipeline.git
cd vesuvius-atlas-pipeline

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy scikit-image tifffile pillow zarr numcodecs pyarrow zstandard numba
```

### Hardware Auto-Detection Profiles (`work/pipeline/hw_profile.py`)

`run_scroll_e2e.py` automatically detects the host GPU compute capability (`SM`), VRAM capacity, CPU architecture (`aarch64` Grace vs `x86_64`), core count, host RAM, and `/dev/shm` size — activating **GH200-specific accelerations** when present while preserving **guaranteed portable fallbacks** on H100, Ampere/Ada, or CPU-only machines:

| Profile | Auto-Detected Hardware | Key Optimizations / Fallback Behavior |
|---|---|---|
| **`gh200`** | NVIDIA GH200 (`SM >= 9.0`, `>=90 GiB` HBM3, ARM64 Grace, `>=200 GiB` RAM, 900 GB/s NVLink-C2C) | Hopper SM90 64-ch WGMMA, fused Triton stem, `CUDNN_ATTENTION`, & online-calibrated FP8 decoder (`--fp8-decoder`, `infer_bs=16`, `--no-fp8` opt-out); `/dev/shm` zero-disk streaming (`--pred` omitted on export); 64c Grace `8×8` extract (`--extract-jobs 8 --extract-max-cpu-threads 64`); `grad_ckpt=False` (`bs=6×2` 1× / `bs=6×1` 2× DDP); `studio_bs=80` (3 shards/GPU, lossless `stride=64`), `-march=native` (Neoverse V2 NEON/SVE2), `mine_workers=56` |
| **`h100`** | NVIDIA H100 / H200 (`SM >= 9.0`, `70–89 GiB` HBM3, `x86_64`) | Hopper SM90/FP8 enabled; 80 GiB VRAM-safe `grad_ckpt=True` (`bs=6×2`); `infer_bs=16`, `studio_bs=64` (2 shards/GPU), `-march=native` (AVX2/AVX-512) |
| **`generic`** | A100 40/80 GiB, L40S 48 GiB, RTX 4090 24 GiB (`SM < 9.0` or `<70 GiB` VRAM) | Portable BF16/FP16 path (`--fp8` auto-disabled); disk-backed Zarr; VRAM-tiered `infer_bs` (`4/8/16`) & `train_bs` (`2/4/6`); `grad_ckpt=True`; 1 Studio shard/GPU; portable `-O3` C++ |
| **`cpu`** | No CUDA GPU detected | Safe CPU-only defaults for Stage 0 mining, Stage 2 stitch/export, dashboards (`:8910`/`:8911`), Stage 5 archive/rehydrate, and `--dry-run` |

Inspect the active profile on any machine or force the portable fallback pathway explicitly:
```bash
# Inspect auto-detected hardware profile
python work/pipeline/hw_profile.py

# Force portable fallback (e.g. for CI or non-GH200 testing)
python work/pipeline/run_scroll_e2e.py --ct-url <S3_OR_LOCAL_ZARR_URL> --hw-profile generic --dry-run
```

### Verify Clean Clone & Unit Tests (CPU-only, ~3s)
```bash
python work/tests/verify_repo_gate.py
python work/pipeline/test_hw_profile.py -v
python work/pipeline/test_scroll_config.py -v
python work/pipeline/test_pipeline_e2e.py -v
python work/dashboard/test_fast_gallery.py -v
python work/dashboard/test_dashboard.py -v
```

---

## 2. Required Model Checkpoints & External Assets

| Asset | Path Flag | Description |
|---|---|---|
| **`AtlasLarge` v2 EMA checkpoint** | `--base-checkpoint` | Pretrained multi-scroll 3D surface + normal + 2-vx embedding model (`atlas_large_v2_ema.pt`, ~333 MB). |
| **Studio Ink checkpoint** | `--studio-checkpoint` | `first_letters_inference` Studio Ink weights (`model.safetensors`). |
| **`first-letters-inference` repo** | `--fli-repo` | Local checkout of `first-letters-inference-optimized` used by `fast_studio.py`. |
| **Optional GT / seed surfaces** | `--datasets-root`, `--seed-dir` | `ATLAS-15k-meta` parquet metadata or `.tifxyz`/`.obj` seed surfaces if running Stage 0 mining + Stage 1 warm-start finetune. |

---

## 3. Dual-GH200 Private VPC Setup (Optional, for 2× Speedup)

Configure passwordless SSH over the private VPC interface between Host A (`<HOST_A_VPC>`) and Host B (`<HOST_B_VPC>`):

```bash
# On Host A:
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_gh2_ed25519
cat ~/.ssh/id_gh2_ed25519.pub  # Append to Host B ~/.ssh/authorized_keys

cat <<'EOF' >> ~/.ssh/config
Host <HOST_B_VPC> gh200-b
    HostName <HOST_B_VPC>
    User ubuntu
    IdentityFile ~/.ssh/id_gh2_ed25519
    IdentitiesOnly yes
    StrictHostKeyChecking accept-new
EOF
chmod 600 ~/.ssh/config

# Verify 0-prompt SSH & throughput:
ssh ubuntu@<HOST_B_VPC> hostname
```
Mirror the reverse entry on Host B (`<HOST_A_VPC>` / `gh200-a`) and ensure both hosts have identical repo checkouts at the same path and `.venv`.

---

## 4. Running the Generalized Pipeline on Any Scroll

### Step A — Auto-Detect Scroll Geometry (`<1s` on GH200)
`work/pipeline/scroll_config.py` inspects `.zarray`/`.zattrs`, fetches the coarsest multiscale pyramid level (e.g. level 5), and automatically derives `(D, H, W)`, `voxel_um`, even-aligned papyrus bounding box `[z0, z1, y0, y1, x0, x1]`, median + Z-varying umbilicus `(x, y)` centerline, and available seed surfaces:

```bash
python work/pipeline/scroll_config.py \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --datasets-root ./datasets \
  --out ./runs/<run_id>/scroll_config.json
```
Optional overrides:
- `--scroll <NAME>` (if not encoded in URL)
- `--voxel-um <FLOAT>` (override auto-detected micron spacing)
- `--umbilicus <X>,<Y>` (override auto-estimated scroll center)
- `--bbox z0 z1 y0 y1 x0 x1` (restrict to a specific slab/ROI; automatically even-aligned)
- `--seed-dir <PATH>` (repeatable; adds custom `.tifxyz`/`.obj` seed directories)

### Step B — Dry-Run Plan Verification
```bash
python work/pipeline/run_scroll_e2e.py \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --hosts <HOST_A_VPC>,<HOST_B_VPC> \
  --dry-run
```
Inspect `./runs/<run_id>/e2e_plan.json` to confirm auto-detected shape, voxel size, papyrus bbox, umbilicus, and 640-vx cube-aligned Dual-GH200 Z-split.

### Step C — Execute Full E2E Run

#### Option 1: Single GH200 (`--single-gpu`)
```bash
python work/pipeline/run_scroll_e2e.py \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --single-gpu \
  --mode fast \
  --base-checkpoint ./runs/atlas_large_v2/atlas_large_v2_ema.pt \
  --studio-checkpoint ~/studio-scratch-export-check-20261028/published/model.safetensors \
  --fli-repo ~/first-letters-inference-optimized \
  --runs-root ./runs \
  --skip-completed \
  --archive
```

#### Option 2: Dual GH200 (`--hosts hostA,hostB`)
```bash
python work/pipeline/run_scroll_e2e.py \
  --ct-url <S3_OR_LOCAL_ZARR_URL> \
  --hosts <HOST_A_VPC>,<HOST_B_VPC> \
  --mode fast \
  --base-checkpoint ./runs/atlas_large_v2/atlas_large_v2_ema.pt \
  --studio-checkpoint ~/studio-scratch-export-check-20261028/published/model.safetensors \
  --fli-repo ~/first-letters-inference-optimized \
  --runs-root ./runs \
  --skip-completed \
  --archive --offload-intermediates
```

### Important Operational Flags
- `--skip-finetune`: Skip Stage 0 mining + Stage 1 warm-start finetune and run directly with `--base-checkpoint`.
- `--tta mirror_x --tta-z-min <Z>`: Enable upper-Z mirror TTA on difficult high-Z compressed regions.
- `--face-cache-half-width 32 --face-cache-band-thr 0.25`: Achieves `>99%` CPU cache hit rate in `score_seams_embed`.
- `--no-stage1-zarr`: Stream slabs directly in RAM into fragment extraction when supported by `infer_fused.py` (avoids ~500 GB intermediate Zarr disk I/O).
- `--rclone-remote gdrive:vesuvius_archives`: Automatically upload verified `.tar.zst` bundles + `SHA256SUMS.txt` + `rehydrate_scroll.py` + `README.md` to Google Drive.
- `--skip-completed`: Safe resumability across any stage recorded `returncode == 0` in `stage_timings.json`.
- Always wrap concurrent GPU experiments on shared hosts with `flock /tmp/gh200_gpu.lock <cmd>`.

---

## 5. Text Clarity Backfill & Live Dashboards (`:8911` & `:8910`)

Both web dashboards auto-discover every `<runs_dir>/*/export/` track and **default-sort all sheets by `Text Clarity ↓`** (with `Ink Area ↓`, `Ink % ↓`, `p99 Prob ↓`, and `Surface Area ↓` available in the sort menu, and automatic fallback to `Ink Area ↓` on legacy unscored tracks).

### Backfill `text_clarity_score` on Existing Tracks
```bash
python work/fast_refit/text_clarity.py \
  --export-dir ./runs/<run_id>/export \
  --workers 32
```

### Pre-Bake `subturbo_v2` WebP Thumbnails (Instant `:8911` Browsing)
```bash
python work/dashboard/prebake_gallery_thumbs.py \
  --export-dir ./runs/<run_id>/export \
  --workers 32
```

### Start Both Dashboards (Recommended inside `tmux`)
```bash
# :8911 Ultra-Fast 2D Ink Gallery
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python work/dashboard/fast_gallery_server.py \
  --host 127.0.0.1 --port 8911 \
  --runs-dir ./runs --stars-file ./runs/gallery_stars.json

# :8910 Full 3D WebGL + 2D Studio Ink Dashboard
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python work/dashboard/dashboard_server.py \
  --host 127.0.0.1 --port 8910 \
  --runs-dir ./runs --pins-file ./runs/dashboard_pins.json --prewarm
```
SSH port-forward from a local workstation:
```bash
ssh -L 8910:127.0.0.1:8910 -L 8911:127.0.0.1:8911 ubuntu@<HOST_A_PUBLIC_IP>
```
Open `http://localhost:8911` (2D Ink Gallery) and `http://localhost:8910` (3D Dashboard).

---

## 6. Stage 5 Archiving & Zero-Dependency Rehydration

### Create Verified Lossless Archive & Offload Heavy Intermediates
```bash
python work/pipeline/archive_scroll.py \
  --run-dir ./runs/<run_id> \
  --archive-dir ./runs/<run_id>_archive \
  --offload-intermediates \
  [--drop-stage1-zarr] \
  [--rclone-remote gdrive:vesuvius_archives]
```
This preserves `export/tifxyz/` and `export/studio/` in-place so `:8910`/`:8911` remain live, while reclaiming hundreds of GB of disposable `extract/`, `face_embed_cache/`, `stitch/`, and derived `.obj`/`.ply` meshes.

### Rehydrate Any Archive on a Fresh Machine
Every archive bundle includes a standalone `rehydrate_scroll.py` (no repo clone required):
```bash
python3 rehydrate_scroll.py \
  --rehydrate \
  --bundle-dir ./<run_id>_archive \
  --out-dir ./runs/<run_id> \
  [--rebuild-meshes --workers 16]
```

---

## 7. Parity & Regression Verification Gates

Before promoting any kernel, model, or C++ optimization:
```bash
# 1. Clean-clone & zero-hardcode gate
python work/tests/verify_repo_gate.py

# 2. Locked Slab A & Slab B benchmark gate (<= 1.0% ceiling, 100% verify_tifxyz PASS)
flock /tmp/gh200_gpu.lock python work/tests/verify_slab_gate.py --help

# 3. 30-sheet Studio Ink parity + visual contact sheet check
flock /tmp/gh200_gpu.lock python work/tests/verify_studio_subset.py --help
```
