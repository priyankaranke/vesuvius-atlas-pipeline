# Turnkey Reproduction Guide (`REPRODUCE.md`)

Complete, self-contained instructions so any fresh engineer or autonomous agent pointed strictly at `https://github.com/priyankaranke/vesuvius-surface-pipeline` and a new scroll CT Zarr URL can reproduce the entire pipeline end-to-end on **1× GH200** or **2× GH200** without tribal knowledge.

---

## 1. System & Python Environment Setup

### Hardware Requirements
- **Minimum (1× GPU):** 1× NVIDIA GH200 480GB (96–98 GiB HBM3, 64 ARM Grace CPU cores, 480+ GiB RAM, ≥1.5 TB NVMe scratch; works on H100/H200 80–141 GiB with adjusted `--infer-batch-size`).
- **Recommended (2× GPU Cluster):** 2× GH200 connected over private VPC (`<1 ms` RTT, `≥25–50 Gbps` TCP) with passwordless SSH between Host A and Host B.

### Install Dependencies (Ubuntu 22.04/24.04, CUDA 12.8+)
```bash
sudo apt-get update && sudo apt-get install -y build-essential g++ zstd rsync tmux git
git clone https://github.com/priyankaranke/vesuvius-surface-pipeline.git
cd vesuvius-surface-pipeline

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
| **`SurfaceModel` v2 EMA checkpoint** | `--base-checkpoint` | Pretrained multi-scroll 3D surface + normal + 2-vx embedding model ([`paranke/vesuvius-surface-model-v2`](https://huggingface.co/paranke/vesuvius-surface-model-v2), `surface_model_v2_ema.pt`, ~334 MB): `hf download paranke/vesuvius-surface-model-v2 surface_model_v2_ema.pt --local-dir ./runs/surface_model_v2`. |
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
  --base-checkpoint ./runs/surface_model_v2/surface_model_v2_ema.pt \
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
  --base-checkpoint ./runs/surface_model_v2/surface_model_v2_ema.pt \
  --studio-checkpoint ~/studio-scratch-export-check-20261028/published/model.safetensors \
  --fli-repo ~/first-letters-inference-optimized \
  --runs-root ./runs \
  --skip-completed \
  --archive --offload-intermediates
```

### Important Operational Flags
- `--skip-finetune`: Skip Stage 0 mining + Stage 1 warm-start finetune and run directly with `--base-checkpoint`.
- `--tta mirror_x --tta-z-min <Z>`: Enable upper-Z mirror TTA on difficult high-Z compressed regions.
- `--face-cache-half-width 32 --face-cache-band-thr 0.25`: Achieves `>98.5%` CPU cache hit rate in `score_seams_embed`.
- `--keep-stage1-zarr`: Persist ~500 GB `stage1.zarr` on disk (by default on GH200, zero-disk `/dev/shm` streaming is enabled and `--pred` is omitted on export).
- `--rclone-remote gdrive:vesuvius_archives`: Automatically upload verified `.tar.zst` bundles + `SHA256SUMS.txt` + `rehydrate_scroll.py` + `README.md` to Google Drive.
- `--skip-completed`: Safe resumability across any stage recorded `returncode == 0` in `stage_timings.json`.
- Always wrap concurrent GPU experiments on shared hosts with `flock /tmp/gh200_gpu.lock <cmd>`.
- **GH200 NUMA HBM3 Page-Cache Tip:** On Grace-Hopper Linux kernels, GPU HBM3 (NUMA Node 1) can absorb clean filesystem page cache after heavy NVMe I/O (appearing in `nvidia-smi` with no processes). Before launching full-scroll runs, flush clean caches on both nodes: `sudo sh -c "sync && echo 3 > /proc/sys/vm/drop_caches"`.

---

## 4.5. Verified Live Timed Dual-GH200 E2E Benchmark (`run_scroll_e2e.py`)

Measured live end-to-end across **2× NVIDIA GH200 480GB** over 50 Gbps private VPC (`172.26.134.208` + `172.26.135.221`) on the locked 160-cube, 600-sheet Slab A benchmark (`--hosts 172.26.134.208,gh200-b --archive`, zero disk `stage1.zarr`, lossless `--studio-stride 64`):

| Stage | Live Dual-GH200 Wall | Key Metric |
|---|---:|---|
| Stage 1+1B (`infer_fused` + `/dev/shm` + Grace `8×8`, cost-balanced 2-shard) | **`6.21 min`** (`372.7s`, VPC merge `13.8s`) | `160` cubes, `34,417` frags (`452.9`/cube), `55.3 blk/s` dense |
| Stage 2A `stitch_raccords` Pass 1 (C++17 + binary IPC + face cache) | **`6.44 s`** | `SEAMC001` binary + `face_cache.pkl` |
| Stage 2B `score_seams_embed` (C++17 `.femb` + Hopper fallback) | **`56.13 s`** | `SEAMS001` binary |
| Stage 2C `stitch_raccords` Pass 2 (face-cache replay + C++17 UF) | **`1.16 s`** | `ge50 = 649.67 cm²`, `top1 = 10.72 cm²` |
| Stage 2D `export_and_render` (zero-disk `--pred` omitted) | **`19.89 s`** | `600` sheets, `739.05 cm²`, `purity_med = 1.0202` |
| Stage 2E `verify_tifxyz` (exact volume bounds) | **`0.26 s`** | **`600/600 PASS (100.0%)`** |
| Stage 3 `studio_infer` (Dual-GH200 6-shard, 100% of 600 sheets) | **`10.57 min`** (`A: 10.52m, B: 10.41m` = 99% bal) | Top-50 ink **`4,963.98 mm²`** vs ref `4,963.40` (**`+0.012%`**), `600/600` inline clarity + `subturbo_v2` thumbs |
| Stage 4 Live `:8911`/`:8910` Auto-Discovery | **`<1 s`** | Live `600/600` scored + clarity-sorted (`top = 52.53`) |
| Stage 5 `archive_scroll.py` (lossless `.tar.zst` + `SHA256SUMS.txt`) | **`1.44 s`** | `584 MB` verified archives + `rehydrate_scroll.py` |
| **TOTAL LIVE DUAL-GH200 E2E WALL** | **`18.18 min` (`1,090.6 s`)** | **Zero-compromise parity (`+0.012%` ink, `100.0%` tifxyz)** |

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
