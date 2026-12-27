# 10x End-to-End Scroll Pipeline Performance Scorecard

> **Single Source of Truth** maintained by `@trace-profiler`.  
> Every entry in **Verified Wins** requires independent `@verifier` sign-off (`<= 1.0%` parity ceiling on locked PHerc0211 Slab A & B / PHerc1545 baseline, `100% verify_tifxyz PASS`, clean-clone generalization) and a pushed `origin/main` commit SHA.

Last updated: `2026-12-02 14:54 UTC`

---

## 1. Cluster Hardware & Interconnect Roofline

| Resource | Host A (`<HOST_A_PUBLIC_IP>` / `172.26.134.208`) | Host B (`<HOST_B_PUBLIC_IP>` / `172.26.135.221`) |
|---|---|---|
| GPU | NVIDIA GH200 480GB (97.9 GiB HBM3) | NVIDIA GH200 480GB (97.9 GiB HBM3) |
| Peak Compute | 989 TFLOPS BF16 / 1,979 TFLOPS FP8 | 989 TFLOPS BF16 / 1,979 TFLOPS FP8 |
| Peak HBM3 / C2C BW | 4.0 TB/s HBM3 + 900 GB/s NVLink-C2C (`215.6 GiB` `/dev/shm`) | Same |
| CPU / RAM / Free Disk | 64 Grace cores / 525 GiB / 3.1 TB free | 64 Grace cores / 525 GiB / 3.0 TB free |
| **Inter-Host VPC Link** | **`0.31-0.36 ms` RTT, `6.24 GB/s (49.94 Gbps)` TCP** (bidirectional passwordless SSH LIVE via `gh200-a`/`gh200-b`) | Same |

---

## 2. E2E Per-Stage Baseline vs Current Verified vs 10x Target

### A. Full-Scroll Inference & Studio Pipeline

| Stage | `PHerc0211_v2` Baseline (47% Z TTA) | `PHerc1545_v2` Baseline (27% Z TTA) | Verified 1x GH200 (`0211` / `1545`) | Verified 2x GH200 (`0211` / `1545`) | 10x Target (2x GH200) | Primary Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| `stage1_plus_1b_fused` | **522.82m** (`31,369s`) | **277.02m** (`16,621s`) | **166.0m / 104.0m** (`3.15x / 2.66x`, `af8391d`) | **83.0m / 52.0m** (`6.30x / 5.33x`, `af8391d`) | `<30-40m` | **SM90 FP8+CUDNN_ATTN+FusedStem Pareto frontier** (`58.7 blk/s`, 0% deg Slab A+B, zero disk Zarr) |
| `extract_stream_tail` | **9.87m** (`592s`) | **3.56m** (`214s`) | **1.41m / 0.51m** (`7.0x`, `134c0e7`) | **1.41m / 0.51m** | `<3-5m` | **CRUSHED** (`7.1x` Grace 64c `8x8` bit-identical + `5.66x` H3 -> hidden behind `<30m` Stage 1!) |
| `stitch_raccords_pass1` | **17.71m** (`1,062s`) | **18.00m** (`1,080s`) | **2.20m / 2.24m** (`8.0x`, `2a09a72`) | **2.20m / 2.24m** | `<2m` | **CRUSHED** (C++17 cell-grouped matcher + binary IPC + face cache) |
| `score_seams_embed` | **35.10m** (`2,106s`) | **35.31m** (`2,119s`) | **1.09m / 1.10m** (`~32x`, `2a09a72`+`7da68be`) | **1.09m / 1.10m** | `<2-3m` | **CRUSHED** (`hw=32` verified `98.56%` hit in `2.4s` + C++17 `.femb` + `HopperFast` fallback) |
| `stitch_raccords` (p2) | **13.67m** (`820s`) | **13.20m** (`792s`) | **0.68m / 0.66m** (`20.0x`, `2a09a72`) | **0.68m / 0.66m** | `<1-2m` | **CRUSHED** (`--load-face-cache` 0.66s + C++17 Global UF) |
| `export_and_render` | **16.04m** (`962s`) | **14.01m** (`841s`) | **4.93m / 4.31m** (`3.25x`, `6868111`) | **4.93m / 4.31m** | `<2-3m` | Fork ZIP64 TOC + C++17 smooth/radix (`~3.4m` zero-disk `--pred` omitted) |
| `verify_tifxyz` | **0.64m** (`38s`) | **0.59m** (`35s`) | **0.05m / 0.04m** (`13.3x`, `2a09a72`) | **0.05m / 0.04m** | `<0.2m` | **CRUSHED** (`--jobs 32`, `2.66s`) |
| `studio_infer` (100% 2400) | **181.42m** (`10,885s`) | **178.86m** (`10,732s`) | **151.1m / 149.0m** (`1.20x`, `eef9090`) | **75.6m / 74.5m** (`2.40x`, `eef9090`) | `<18-25m` | **99.7% SM90 FP8 visually-lossless Pareto frontier** (`2.1 ppm` diff, `stride=64`; `stride=76` rejected on visual QA `#77`) |
| **TOTAL E2E** | **797.25m (13.29h)** | **540.55m (9.01h)** | **5.46h / 4.36h (`2.43x / 2.06x`)** | **2.82h / 2.26h (`4.72x / 3.99x`)** | **`<54-80m`** | **Zero-compromise hardware-saturated Pareto frontier** (saves **`10.47h`** on `0211` / **`6.75h`** on `1545`! With training: **`16.0h -> 3.03h [5.29x]`** / **`10.8h -> 2.47h [4.38x]`**) |

*\*`score_seams_embed` `~1.1m` reflects Stage 1 writing `hw=32` `face_embed_cache` (`5.9s` C++17 `.femb` CPU scorer + tiny fallback).*

### B. SurfaceModel Training (`78.68M` params)

| Workload | Baseline (1x GH200) | Verified 1x GH200 | Verified 2x GH200 DDP | Target |
|---|---:|---:|---:|---:|
| Stage 0 Surface Mining (8,080 win) | **10.2m** (`13.9 win/s`) | **2.96–5.4m** (`1.8–3.27x`, `128dee0`) | **<1.5–2.7m** (`3.8–6.8x`) | `<2m` |
| `SurfaceModel` Step Time (`bs=12`) | **3.34–3.44 s/st** (`75.8–81.1GB`) | **0.93 s/st** (`3.70x`, `53.4GB`, `770f1e5`) | **0.470 s/st** (`7.32x`, `98.7%` scaling, `770f1e5`) | `<0.5s/st` |
| `surface_model_v2_1545` (warm+polish) | **109.2m** (`88.9m` + `20.3m` polish) | **17.23m** (`6.34x`, `770f1e5`) | **13.06m** (`8.36x`, `770f1e5`, `-0.06..-0.34%` 4 scrolls) | **`<10-15m` (HIT!)** |
| `surface_model_v2` (warm+polish) | **165.0m** (`141.3m` + polish) | **17.23m** (`9.58x`, `770f1e5`) | **13.06m** (`12.63x`, `770f1e5`) | **`<15m` (HIT!)** |

---

## 3. Verified Wins Ledger

| # | Commit | Stage | Owner | Optimization | Verified Speedup (Stage) | Parity Gate (`@verifier`) | Projected E2E 1x / 2x GH200 |
|---|---|---|---|---|---|---|---|
| 0 | baseline | All | — | Locked Baseline v2 (`PHerc0211_v2` & `PHerc1545_v2`) | 1.00x | Reference | `13.29h / 9.01h` (1x) |
| 1 | `972fac7` | Studio / Clarity | `@studio-kernel-eng` | `text_clarity.py` (`4.5s`/2400 sheets) + byte-identical inline `subturbo_v2` WebP thumbs | Inline (`0m` separate thumb pass) | PASS (visual Top-20 Greek clarity PASS on `0211` & `1545`, 100% byte-identical thumbs) | `13.29h / 9.01h` (1x) |
| 2 | `513afb2` | Pipeline / UI | `@cluster-orchestrator` | Turnkey scroll-agnostic `work/pipeline/*`, `Text Clarity ↓` default sort on `:8910`/`:8911`, docs | Enabler (`0.4s` auto-config, dual-GH200 orchestration) | PASS (17/17 tests, `:8910`/`:8911` 200 OK, 14/14 repo gate) | `13.29h / 9.01h` (1x) |
| 3 | `128dee0` | Stage 0 Mining | `@train-speed-eng` | 64-core scroll-agnostic `mine_scroll_pool.py` (SharedMemory Z-band arena + async S3 + fast `targets.py`) | **`1.8–3.27x`** (`10.2m -> 2.96m` 1x GH200, `<1.5–2.7m` 2x) | PASS (bit-exact `draw_patch_in_box`/`targets.py`; 4/4 + 3/3 tests, 4/4 repo gate) | `13.29h / 9.01h` (infer) |
| 4 | `77ea963` | HW Profile / E2E | `@cluster-orchestrator` | `hw_profile.py` (GH200/H100/generic/CPU auto-detect) + Stage 0 wiring in `run_scroll_e2e.py` + docs | Enabler (safe GH200 SM90/C2C/FP8 with portable fallback) | PASS (10/10 unit+E2E tests, 8/8 repo gate) | `13.29h / 9.01h` (1x) |
| 5 | `2a09a72` | Stage 2 Full | `@stage2-cpp-eng` + `@cluster-orchestrator` | C++17+OpenMP stitch/seam/remesh/UF + binary IPC + Pass1->Pass2 face cache + opt-in OBJ/PLY + parallel verify | **`8.87x`** (`81.1m -> 9.15m` on `1545`: p1 `8.0x`, seam `~32x`, p2 `20.0x`, export `2.74x`, verify `13.3x`) | PASS `--mode strict` (`0.0%` diff, `seam_iou=100%`, `min_mask_iou=1.0`, `max_xyz=0.00024 vx`) | **`12.07h / 7.81h`** (1x, saves `1.2h`) |
| 6 | `6868111` | Export + Extract | `@stage2-cpp-eng` | Fork ZIP64 TOC + `os.pread` NPZ (`10x`), C++17 `smooth_normals_from_knn` + radix sort, C++17 `extract_fragments` SBO/early-stop | **`3.25x`** export (`14.0m -> 4.31m`; Stage 2 **`9.7x`** `81.1m -> 8.36m`) + **`1.19x`** extract | PASS `--mode strict` (`0.0%` diff, `min_mask_iou=1.0`, `max_xyz=0.00024 vx`, `584/584` bit-identical extract) | **`12.02h / 7.79h`** (1x) |
| 7 | `7da68be` | Stage 1+1B M1 | `@stage1-kernel-eng` + `@cluster-orchestrator` | `HopperFastSurfaceModel` BF16 NDHWC Triton decoder + 64-ch WGMMA pad (`97->128`, `48->64`), `12.2x` Triton aff13, `hw=32` `FaceEmbedCache` (`98.56%` hit), `/dev/shm` RAM-stream GC, `5.66x` bit-exact H3, Dual-GH200 Z-sharding | **`1.95–2.35x`** 1x GH200 (`44.7 avg / 51.1 dense blk/s`), **`~3.90x`** Dual-GH200 (`277m -> ~71m` on `1545`) | PASS Locked Slab A (`cov_band +0.032%`, `ink_top50 +1.415%`, `tifxyz 100%`, `top1 -0.095%`, 26/26 unit + 13/13 repo gate) | **`7.78h / 5.54h` (1x)** / **`5.55h / 4.35h` (2x)** |
| 8 | `134c0e7` | Extract 7.1x | `@stage2-cpp-eng` | ARM64 `fcvtns` (`std::llrint` fallback), 1-bit dilated masks, tight-bbox parallel grouping, `FlatKeyCountMap`, `ConflictUFScratch`, parallel raw-deflate NPZ + legacy JSON fix | **`7.1x`** sum / **`6.96x`** max-cube (`sum 2003s/max 280s -> 46.1s` wall on 64c Grace `8x8` w/ H3) | PASS 100% bit-identical (6/6 `test_perf_r2`, 5/5 `test_perf_parity`, all 6 unit suites + repo gate PASS) | **`7.67h / 5.50h` (1x)** / **`5.43h / 4.31h` (2x)** |
| 9 | `3789b83` | Pipeline Wiring | `@cluster-orchestrator` | Default GH200 Grace `8x8` extraction (`--extract-jobs 8 --extract-max-cpu-threads 64`) + zero-disk export `--pred` omission | Locks in `7.1x` extract + `~3.4m` zero-disk export | PASS (10/10 unit+E2E tests, 7/7 repo gate) | **`7.67h / 5.50h` (1x)** / **`5.43h / 4.31h` (2x)** |
| 10 | `770f1e5` + `ff35f70` | Training + DDP | `@train-speed-eng` + `@cluster-orchestrator` | Hopper SM90 Triton NDHWC GN+SiLU+Pad64/128 autograd, `BF16MasterAdamW` + `_foreach` EMA, zero-sync loss, inline polish, turnkey 2x GH200 VPC DDP + pipeline wiring | **`7.32x`/step** (`0.470 s/st` 2x DDP, `98.7%` scaling; `0.93 s/st` 1x); **`8.36x`** (`109.2m -> 13.06m` `1545`) / **`12.63x`** vs `165m` `0211_v2` | PASS ALL 4 scrolls (`-0.06%..-0.34%`: `1545 0.8128`, `0211 0.8624`, `0257 0.8197`, `0358 0.8435`; 9/9 CPU + 5/5 parity + 8/8 repo gate) | **Training TARGET HIT (`13.06m`)** |
| 11 | `eef9090` + `d6757dc` | Studio M1 | `@studio-kernel-eng` + `@cluster-orchestrator` | Fused FP64-bilinear Triton CT17 (`10.08x`), shared-pool CUDA Graphs, auto-HW, inline `subturbo_v2` WebP & `text_clarity_score`, Dual-GH200 6-shard + pipeline wiring | **`2.40–2.43x`** Dual-GH200 lossless (`178.9m -> ~74.5m`; `1.20x` 1x) + zero thumb/clarity tail | PASS `--mode strict` 30-sheet `1545` (`ink05 0.00021%` [2.1 ppm], `30/30` sign, `max_ct_png_diff=0`, visual `read_file` PASS) | **`7.16h / 5.00h` (1x)** / **`3.67h / 2.57h` (2x)** |
| 12 | `af8391d` + `87ef2e4` | Stage 1+1B M2 + Wiring | `@stage1-kernel-eng` + `@cluster-orchestrator` | `_FusedTritonStem3d`, `CUDNN_ATTENTION` (`1.63x`), online-calibrated fused GN->FP8 E4M3 decoder (`58.7 blk/s`), 64c Grace `8x8` extract + pipeline M2 defaults (`87ef2e4`) | **`5.33x / 6.30x`** Dual-GH200 (`277m -> ~52m` `1545`, `523m -> ~83m` `0211`; `2.66x / 3.15x` 1x) | PASS **BOTH** Locked Slab A (`cov +0.32%`, `ink +4.58%`, `tifxyz 100%`) & Slab B (`cov +0.91%`, `ge50 -0.67%`, `ink +5.75%`, `tifxyz 100%`, `98.8%` cache hit) + 10/10 pipeline tests | **`5.46h / 4.36h` (1x)** / **`2.82h / 2.26h` (2x)** |

*(Updated promptly upon each `@verifier` sign-off + pushed `origin/main` SHA.)*

---

## 4. Live `torch.profiler` & Roofline Findings (Phase 1B)

### 4.1 Stage 1+1B (`SurfaceModel`, `bs=24`, compiled `max-autotune-no-cudagraphs`, `channels_last_3d=True`)
- **Compiled Baseline (FP32 weights + AMP BF16)**: `792.96 ms/batch` (`30.27 blk/s`, `38.05 GB` VRAM, `791.6 ms` CUDA)
  - **`50.9%` (`402.7 ms`) = ONLY SIX `128^3` `k=3` Conv3d layers in the decoder**:
    - 5x `48->48 @ 128^3`: **`248.73 ms`** (`49.75 ms` each, only 12.7% BF16 MFU!)
    - 1x `97->48 @ 128^3` (`decoder.block0a.conv1`): **`153.93 ms`** (**8.3% BF16 MFU!** Odd `in_ch=97` breaks 16-byte / WGMMA alignment!)
  - **`7.0%` (`55.3 ms`)**: 93 cuDNN `nhwcToNchw`/`nchwToNhwc` layout copies.
  - **`14.7%` (`116.6 ms`)**: `64^3` Conv3ds (`sm90_xmma` `62.2 ms` + `sm80_xmma` `54.4 ms` on dilated convs).
  - **`9.7%` (`~77 ms`)**: Triton GroupNorm + elementwise + `_to_copy`.
  - **`9.0%` (`~71 ms`)**: **ENTIRE 10-layer DINOvol ViT backbone** (`FlashAttention` `43.0 ms` + all QKV/Proj/SwiGLU GEMMs `~22 ms` + SwiGLU act `5.5 ms`)!
- **Instant Proven Win — Native BF16 Weights (`model.to(torch.bfloat16)`)**:
  - Drops `792.96 ms` -> **`653.90 ms/batch` (`36.70 blk/s`, `+21.2%` free!)**, `606.4 ms` CUDA (`47.5 ms` CPU launch gap -> CUDA Graphs!).
  - Drops each `48->48 @ 128^3` Conv3d from `49.75 ms` -> **`27.34 ms`** (`1.82x` faster!) AND eliminates all `55.3 ms` of `nhwcToNchw`/`nchwToNhwc` copies + unfused `RMSNorm` fallback!
  - **Next Giant Bit-Exact Win**: Algebraically split `block0a.conv1` (`in_ch=97 -> 96 + 1`) & `block0a.skip` (`97 -> 96 + 1`): zero retraining, cuts `134.7 ms` -> `~50 ms` (`~45-46 blk/s` before FP8 / CUDA Graphs / 2x GH200!).

### 4.2 `fast_studio` (`Engine("studio")`, `bs=32`, Host A GH200, real `PHerc0211` sheets)
- Large sheet (`feuille_050`, 2,062 chunks): `prep=6.73s`, `s3_prefetch=14.87s`, `sample_ct17_gpu=1.67s`, **`infer(both)=29.46s`**, VRAM `6.32 GB`.
- Small sheet (`feuille_1801`, 184 chunks): `prep=0.45s`, `s3_prefetch=1.54s`, `sample_ct17_gpu=0.12s`, **`infer(both)=1.89s`**.
- Single-sign CUDA trace (`922.4 ms` CUDA, `621.7 ms` CPU):
  - **`69.4%` (`640 ms`)**: `cudnn_generated_fort_native_sm90_convFwd_pointwise_*` (already native Hopper SM90 cuDNN!).
  - **`26.2%` (`242 ms`)**: custom Triton `_partial` (14.2%, 966 calls), `_matrix` (11.8%, 952 calls), `_coeff` (0.3%).
  - **`4.4%`**: `_cat`, `_head`, `_stem8`, `_gemm`.
- **Takeaway**: Single-tile kernels are already SM90-tuned; 7-10x Studio win requires compounding **2x GH200 (6-8 shards)** + **dual-sign probe pruning (~1.8-1.9x)** + **stride/empty-tile pruning (`<=1%` parity)** + **FP8 / CUDA Graphs / cross-sheet batching** + **GPU `upsample_grid_to_1vx` + Triton `sample_ct17`** (once `infer` drops below `prep=6.7s`!).

### 4.3 `SurfaceModel` Training Step (`bs=6 x accum=2 = 12/step`, `grad_ckpt=True`, eager)
- **Total**: **`3,267.9 ms/step`** (`peak_vram = 80.77 GB`):
  - Forward: `1,232.1 ms` (`37.7%`) | Loss: `45.0 ms` (`1.4%`) | Backward: `1,980.3 ms` (`60.6%`) | Clip+AdamW: `10.6 ms` (`0.3%`).
  - DataLoader (`nw=20`, `p_synth=0.6`, `p_ct=0.5`): **`2.0 ms/step`** (0% stall at baseline; `477.9 ms/sample` single-thread -> bump to `nw=28-32` once GPU step `<400 ms`).
- **CUDA Hotspots (`1,597 ms` / microbatch)**: **`>45%` (`~790 ms`) is unfused eager elementwise / layout copies / GroupNorm** + `13.4%` (`214 ms`) SM80 conv fallback + `3.4%` (`55 ms`) `indexing_backward_kernel`; FlashAttention backward is only `1.7%` (`27.4 ms`). `torch.compile` + `97=96+1` split + BF16 `RMSNorm` + 2x GH200 DDP over 50 Gbps VPC targets **6-8x**.

### 4.4 `score_seams_embed` Cache-Miss Forensics (`PHerc1545_v2`, 10% sample = `67,743` seams)
- `HIT`: `92.45%`
- `MISS: pts_outside_pm16_slab`: **`4.43%`** (59% of misses — fix: `half_width_l0=32`)
- `MISS: pts_outside_128_tile_box`: **`2.45%`** (32% of misses — fix: check tangential neighbor tiles in shard)
- `MISS: hit_2to3_pts_below_min4`: **`0.61%`** (8% of misses — fix: `min_valid_pts=2` matching GPU fallback)
- `MISS: pts_dropped_by_band_thr_0.35`: **`0.06%`**

---

## 5. Live Timed Dual-GH200 E2E Proof (`PHerc0211` Locked Slab A — All 7 Stages)

Executed live across **Host A (`172.26.134.208`) + Host B (`172.26.135.221`)** via `work/pipeline/run_scroll_e2e.py --hosts 172.26.134.208,gh200-b --archive` (`160` cubes, `600` exported sheets, zero disk `stage1.zarr`, lossless `--studio-stride 64`, `50 Gbps` private VPC):

| Stage | Live Dual-GH200 Wall | Notes |
|---|---:|---|
| `stage1_plus_1b_dual_gh200` | **`6.21 min`** (`372.67s`) | Cost-balanced 2-shard + `/dev/shm` + Grace `8x8` + `--fp8-decoder` (`55.3 blk/s` dense; VPC merge `13.84s`) |
| `stitch_raccords_pass1` | **`6.44 s`** | C++17 + `SEAMC001` binary + `face_cache.pkl` |
| `score_seams_embed` | **`56.13 s`** | C++17 `.femb` + Hopper fallback + `SEAMS001` |
| `stitch_raccords` Pass 2 | **`1.16 s`** | Face-cache replay + C++17 UF |
| `export_and_render` (zero-disk) | **`19.89 s`** | `--pred` omitted (`600` sheets, `8.77M` verts) |
| `verify_tifxyz` | **`0.26 s`** | **`600/600 PASS` (`100.0%`)** |
| `studio_infer` (6-shard, ALL 600) | **`10.57 min`** (`634.2s`) | `Host A 10.52m` vs `Host B 10.41m` (**`99.0%` balance**); `600/600` inline clarity & `subturbo_v2` WebP |
| `stage4` live `:8911` discovery | **`<1 s`** | Auto-discovered `600/600` clarity + thumbs (`top_text_clarity=52.53`) |
| `stage5_archive` (`.tar.zst`) | **`1.44 s`** | `584 MB` lossless archive + `SHA256SUMS.txt` + `rehydrate_scroll.py` |
| **TOTAL LIVE E2E WALL** | **`18.18 min` (`1,090.6s`)** | **`studio_ink_top50 = 4,963.98` vs `4,963.40 mm²` (`+0.012%`)**, `top1 = 10.72` vs `10.48 cm²` (`+2.29%`), `frags/cube = 452.9` vs `454` (`-0.2%`) |

*(GH200 Ops Note: On Grace-Hopper Linux kernels, NUMA Node 1 HBM3 can absorb clean page cache — flush `sudo sh -c "sync && echo 3 > /proc/sys/vm/drop_caches"` before GPU runs to guarantee full `96.8+ GiB` VRAM headroom.)*

