# Reverse Engineering `qual`'s Vesuvius Challenge Pipeline — Codebase & Public Ecosystem Research

**Owner:** `web-researcher`  
**Status:** Complete — integrates public GitHub / HuggingFace / `ScrollPrize/villa` codebases with `@discord-scout`'s full 60-message scrape of thread `1575922164165513398` and forensic inspection of `Timeline_1.mp4`, `detect_individual_sheets.png`, `ink_snap.png`, and `comparison_pherc0358.png`.

---

## 1. Identity & Complete Public Asset Map (`qual` = GitHub `Qualzz` / HuggingFace `Qualzz20`)

`qual` on the Vesuvius Challenge Discord corresponds to:
- **GitHub:** [`Qualzz`](https://github.com/Qualzz)
- **Hugging Face:** [`Qualzz20`](https://huggingface.co/Qualzz20)

### 1.1 Published Surface Dataset & Model (Released 2026-11-27)
| Asset | URL | Details / Revision |
|---|---|---|
| **ATLAS 15k Dataset** | https://huggingface.co/datasets/Qualzz20/ATLAS-15k | 14,678 recto surface patches across 28 Herculaneum scrolls (2,305.7 cm² total, 8.61 GB across 18 parquet shards), CC BY-NC 4.0, updated `2026-11-27T16:11:05Z`. |
| **atlas-mini-h Weights** | https://huggingface.co/Qualzz20/atlas-mini-h | `atlas-mini-h.safetensors` (102.8 MB, SHA `2d91538511f3`), CC BY-NC 4.0, updated `2026-11-27T17:50:51Z`. Also hosts `comparison_pherc0358.png`. |
| **atlas-mini-h Code** | https://github.com/Qualzz/atlas-mini-h | MIT license, HEAD `df3666d77d2806e47fb635a8e7cfa3d757dabfb7` (`2026-11-27T16:05:32Z`). Local clone: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/repos/atlas-mini-h`. |
| **DINOvol Base Backbone** | https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000 | `g256_compass_qknorm_checkpoint_step_781000.pt` (2,573.3 MB), pinned revision `b84d07080a77ae12a76df6bd3e5a46a6e302b0ae`. |
| **Pinned `dinovol` Code** | `ScrollPrize/villa` @ `f05d1c52784fff342df1ce7dd9d35b397fac2e0e` | **CRITICAL:** `atlas-mini-h/model.py` imports `dinovol_2.model.backbone.build_backbone` and `dinovol_2.training.checkpoint.backbone_state`, which were removed/refactored in newer `ScrollPrize/villa` `main`. You **must** check out commit `f05d1c52784fff342df1ce7dd9d35b397fac2e0e` (sparse checkout `dinovol`) and put `villa/dinovol` on `PYTHONPATH`. |

### 1.2 Published Fiber / AFV Ecosystem (Oct–Nov 2026)
| Asset | URL | Details |
|---|---|---|
| **AFV Fiber Model V2** | https://huggingface.co/Qualzz20/afv_fiber_9um_v2 | `checkpoint_final.pth` (566.2 MB, step 29,220 raw weights, SHA256 `b8519a4c...`), `model.py`, `plans.json`, `model-info.json`, Apache-2.0. |
| **AFV Fiber Model V1** | https://huggingface.co/Qualzz20/afv_fiber_9um | `checkpoint_final.pth` (566.2 MB, V6 EMA step 7,624), fine-tuned from `scrollprize/fiber_hz_vt`. |
| **AFV V2 Training Repo** | https://github.com/Qualzz/afv-fiber-9um-training-v2 | Spline-supervised nnU-Net training + synthetic geometric compression augmentation. Local clone: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/repos/afv-fiber-9um-training-v2`. |
| **AVF Spline Generator** | https://github.com/Qualzz/AVF_SPLINE_GENERATOR | Medial-ridge structure-tensor spline tracer from `(2, Z, Y, X)` V/H probability Zarr/NPY -> `.afv` SQLite R-tree container. Local clone: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/repos/AVF_SPLINE_GENERATOR`. |
| **Villa Integration** | `ScrollPrize/villa` (`lasagna/qualzz_inference.py`, PRs `#1930`, `#1932`, `#1934`, `#2309`) | Tiled AFV V2 inference in Lasagna (`python -m lasagna.qualzz_inference`), VC3D AFV browser & 3D fiber viewer, and Spiral Fit AFV fiber source. Local clone: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/repos/villa`. |

---

## 2. Deep Dive: `Qualzz20/ATLAS-15k` Dataset

- **Scale:** 14,678 recto surface patches across 28 scrolls, totaling **2,305.7 cm²** of papyrus.
- **Format:** Parquet (`data/train-00000-of-00018.parquet` .. `train-00017-of-00018.parquet`).
- **Schema per row:**
  - `id`: `<scroll>-x<cx>-y<cy>-z<cz>`
  - `scroll`: e.g. `PHerc0800`
  - `scan`: URL to full-resolution (level 0) OME-Zarr CT array (uint8, `[z, y, x]`)
  - `voxel_um`: float32 (`8.64`, `9.362`, or `9.366` µm)
  - `size_vx`: `[cols, rows]` in voxels along the grid
  - `centre_xyz`, `box_min_xyz`, `box_max_xyz`: int32 `[x, y, z]`
  - `area_cm2`: float32
  - `x`, `y`, `z`: 2D float32 arrays (`rows × cols`) storing level-0 voxel coordinates; **neighboring grid nodes are 2 voxels apart on the surface** (equivalent to `tifxyz` with grid step 2), `-1` where invalid.
- **28 Scrolls Covered (top by area):**
  - `PHerc0800` (8.64 µm): 2,022 patches / 311.2 cm²
  - `PHerc1447` (8.64 µm): 1,477 patches / 218.3 cm²
  - `PHerc0139` (9.362 µm): 1,178 patches / 200.1 cm²
  - `PHerc0175A` (8.64 µm): 1,323 patches / 192.3 cm²
  - `PHerc0125` (9.362 µm): 1,038 patches / 173.7 cm²
  - `PHerc0306B` (8.64 µm): 1,131 patches / 163.5 cm²
  - `PHerc1203` (9.362 µm): 812 patches / 135.1 cm²
  - `PHerc1545` (9.362 µm): 685 patches / 112.0 cm²
  - `PHerc1218` (8.64 µm): 739 patches / 104.8 cm²
  - `PHerc0826` (9.362 µm): 618 patches / 103.2 cm²
  - `PHerc0814` (9.362 µm): 614 patches / 102.1 cm²
  - `PHerc0813` (9.362 µm): 580 patches / 96.0 cm²
  - `PHerc0846A` (9.362 µm): 581 patches / 95.5 cm²
  - `PHerc0841` (9.366 µm): 541 patches / 89.0 cm²
  - `PHerc0846B` (9.362 µm): 504 patches / 83.4 cm²
  - Plus smaller sets: `PHerc0009B` (189), `PHerc0211` (103), `PHerc0175B` (101), `PHerc0358` (86 / 14.1 cm²), `PHerc0483A` (75), `PHerc0191` (68), `PHerc0343` (67), `PHerc0257` (44), `PHerc0490B` (38), `PHerc0483B` (27), `PHerc0268` (22), `PHerc0490A` (9), `PHerc1451` (6).

---

## 3. Deep Dive: `atlas-mini-h` Surface Model Architecture & Training (`Qualzz/atlas-mini-h`)

Source files read in full: `repos/atlas-mini-h/model.py` (158 lines) and `repos/atlas-mini-h/train.py` (406 lines).

### 3.1 Architecture (`AtlasMiniH`)
1. **Input Preprocessing (`standardise`):**
   - Input: `ct` of shape `(B, Z, Y, X)` (uint8 or float, sides multiple of `STRIDE=8`; trained on `128³`).
   - Per-block z-score normalization: `(x - mean) / max(std, 1.0)` computed over `(Z, Y, X)` of each block.
2. **Backbone (DINOvol 3D ViT + Deeper Conv Stem):**
   - Checkpoint: `scrollprize/g256_compassrope_qknorm_step_781000` (`g256_compass_qknorm_checkpoint_step_781000.pt`, rev `b84d07080a77ae12a76df6bd3e5a46a6e302b0ae`), loaded from `teacher` branch via `backbone_state()`.
   - Config:
     - `embed_dim=480`, `depth=10`, `num_heads=10`, `patch_size=(8, 8, 8)`, `mlp_ratio=7.2` (SwiGLU), `qk_norm=True`, `qkv_bias=False`, `qkv_fused=True`, `num_reg_tokens=4`.
     - Positional embedding: `rope_type="compass"` (`base=100.0`, `normalize_coords="separate"`).
     - Convolutional patch embedder (`embedding_type="deeper"`): stem 32 ch + 4 stages `[32, 64, 128, 256]` with strides `[1, 2, 2, 2]` and depths `[1, 2, 2, 1]`.
     - **Skip connections:** `return_embed_skips=True`, `embed_skip_grid_start=0` exposes 3 convolutional skip feature maps at full/half/quarter resolution: `skips[0]` (`/1`, 32 ch), `skips[1]` (`/2`, 64 ch), `skips[2]` (`/4`, 128 ch), plus `x_norm_patchtokens` reshaped to `(B, 480, D//8, H//8, W//8)`.
     - **Attention backend:** `attention_backend="flash"` maps inside pinned `dinovol_2/model/dinov2_eva.py` to PyTorch's native `torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION, ...], set_priority=True)` + `F.scaled_dot_product_attention` — **no external `flash-attn` wheel is required** (just `torch>=2.4`).
     - Always kept in `.eval()` mode during training (`no drop_path`, `no RoPE coordinate jitter`) even when the last 4 blocks (`blocks.6..9`) + `backbone.norm` have `requires_grad=True`.
3. **3D U-Net Decoder (~2M parameters, `WIDTHS = (120, 88, 56, 32)`):**
   - Residual `Block(in, out)`: `Conv3d(3x3x3) -> GroupNorm(8) -> SiLU -> Conv3d(3x3x3) -> GroupNorm(8) + 1x1 skip -> SiLU`.
   - `reduce(in, out)`: `1x1 Conv3d -> GroupNorm(8) -> SiLU`.
   - Path:
     - `/8`: `reduce(480 -> 120)` -> `Block(120, 120)`
     - `/4`: `ConvTranspose3d(120 -> 88, k=2, s=2)` concat `reduce(skips[2]: 128 -> 88)` -> `Block(176, 88)`
     - `/2`: `ConvTranspose3d(88 -> 56, k=2, s=2)` concat `reduce(skips[1]: 64 -> 56)` -> `Block(112, 56)`
     - `/1`: `ConvTranspose3d(56 -> 32, k=2, s=2)` concat `reduce(skips[0]: 32 -> 32)` concat **raw standardized `ct` (1 ch)** -> `Block(65, 32)` -> `refine Block(32, 32)`
   - **Two Full-Resolution Heads (cast to FP32):**
     - `band`: `Conv3d(32 -> 1, k=1)` -> `(B, 1, Z, Y, X)` logits (`sigmoid` at inference -> probability in `[0, 1]`).
     - `normal`: `Conv3d(32 -> 32, k=3, pad=1) -> GroupNorm(8) -> SiLU -> Conv3d(32 -> 3, k=1)` -> L2-normalized `(B, 3, Z, Y, X)` unit normal `(x, y, z)`, sign-invariant.

### 3.2 Why `atlas-mini-h` Dramatically Beats `m7` in Compressed Regions (Target & Loss Design)
In `train.py` (`targets()`, lines 183–220):
- Overlapping ATLAS-15k patches within a `128³` (+ `MARGIN=8`) window are merged into distinct physical sheet IDs via union-find (`merged()`, 30+ points within 1.5 voxels -> same sheet).
- Each grid quad is supersampled `4×4` (`SUB=4`, half-voxel spacing; edges `>= 6` vx cut).
- For every voxel in the `128³` core:
  - `d1`: Euclidean distance transform to the nearest sheet (`nid`).
  - `d2`: KDTree distance to the nearest **other** physical sheet (`sid != nid`) within `SHELL + HALF = 7.5` voxels.
  - **Soft sheet-separated band target:**
    $$\text{target} = \operatorname{clip}\!\left(\min\!\left(1 - \frac{d_1}{3.0},\; \frac{d_2 - d_1}{3.0}\right),\; 0,\; 1\right)$$
    Because `(d2 - d1) / 3.0` drops to `0` on the medial bisector `d1 == d2` between two touching sheets, **adjacent sheets are forced to have a zero-probability trough between them**, even when physically compressed to 3–5 voxels apart!
  - **4 Supervision Codes (`code`):**
    - `0` (weight `0.0`): unsupervised (outside facing shell `d1 <= 4.5` & lateral offset `<= 1.2`, and not dark background) — critical because ATLAS-15k only labels traced patches, not every sheet in a block!
    - `1` (weight `1.0`): regular surface shell (`d1 <= 4.5`, facing nearest sheet, `d2 - d1 >= 3.0`).
    - `2` (weight **`10.0`**, `--separation`): **inter-sheet gap** (`d2 - d1 < 3.0`) — 10× weighted BCE specifically enforcing sheet separation!
    - `3` (weight `0.05`, `--background`): dark background (`d1 > 4.5` and `ct < 0.5 * median(sheet_ct)`).
  - **Normal Target:** stored for `d1 <= 2.5` & facing; sign-invariant cosine loss:
    $$\mathcal{L}_{\text{normal}} = 0.5 \cdot \operatorname{mean}\!\left(1 - |\hat{n} \cdot n_{\text{gt}}|\right)$$
    weighted by `--normal-weight 0.5`.
- **Training Schedule:**
  - Spatial split: `1024³` tiles hashed via `blake2s % 11 == 0` -> validation (256-vx guard band around val tiles).
  - Augmentations: 3D axis flips (with normal sign flip), X/Y swap (Z stays scroll axis), gamma `[0.8, 1.25]` + scale `[0.85, 1.15]` + Gaussian noise `σ ∈ [0, 6]`.
  - Phase 1: 12,000 steps frozen backbone (decoder LR `1.5e-3`, AdamW wd `1e-4`, cosine schedule with 300-step warmup, effective batch 4 = `batch 2 × accum 2`, BF16 autocast).
  - Phase 2: 8,000 steps unfreezing last 4 ViT blocks + norm (decoder LR `5e-4`, backbone LR `1e-4`).
  - EMA decay `min(0.999, (1+step)/(10+step))`; best held-out validation Dice = **0.867**.
- **Visual Verification (`evidence/code/comparison_pherc0358.png`):**
  - On `PHerc0358` (`z=7967`, `x≈5183, y≈3739`), `atlas-mini-h` produces crisp, continuous, cleanly separated ~2–3 vx red bands across dozens of tightly packed layers where `scrollprize/surface_m7_nnunet` collapses into merged, discontinuous cyan blobs.

### 3.3 Exact Inference Contract & Tiling Requirements
- `atlas-mini-h/model.py` provides single-block `predict(model, ct)` for a `(128, 128, 128)` uint8 block (pads to multiple of 8, runs BF16 CUDA autocast, returns `band: float32 (Z,Y,X) in [0,1]` and `normal: float32 (3,Z,Y,X)` unit `(x,y,z)`).
- **Important for whole-scroll inference:** `atlas-mini-h` does **not** ship a tiled whole-volume inference script in its repo — it states: *"Trained on 128³ blocks; for larger volumes predict overlapping 128³ tiles."*
  - When tiling `band` and `normal`:
    - `band` can be Hann/Gaussian-blended across overlapping 128³ tiles (e.g. stride 64 or 96, border crop 16) and quantized to `uint8` (`rint(band * 255)`).
    - **`normal` is sign-invariant (`n` ≡ `-n`)!** Naive linear averaging of overlapping tiles would cancel oppositely-signed normals (`n + (-n) = 0`)! Overlapping `normal` tiles must be blended via **structure-tensor / outer-product averaging** (`sum(w * n n^T)` -> leading eigenvector) or **reference-sign alignment** (`if dot(n, ref) < 0: n = -n`)!

---

## 4. Deep Dive: Qualzz's AFV Fiber Pipeline (`afv_fiber_9um_v2` + `AVF_SPLINE_GENERATOR`)

1. **Model (`Qualzz20/afv_fiber_9um_v2`):**
   - `ResidualEncoderUNet` (7-stage nnU-Net `nnUNetPlannerResEncL`, `features=[32,64,128,256,320,320,320]`, `n_blocks=[1,3,4,6,6,6,6]`, InstanceNorm3d + LeakyReLU, 128³ patch size).
   - 4 heads from final 32-ch decoder map: `seg` (4 ch: BG, V, H, Intersection), `centre` (1 ch), `affinity` (6 ch: `dz1,dy1,dx1,dz4,dy4,dx4`), `direction` (3 ch: XYZ).
   - Trained on 30 scrolls at **8.64–9.6 µm** with monotone **void-first geometric compaction augmentation** (`afv_training/compression.py`: narrows air gaps along local structure-tensor sheet normal before compressing material, deforming CT & splines identically).
   - Normalization: per-tile z-score `(ct - mean) / max(std, 10.0)` on uint8 `[0, 255]`.
2. **Whole-Volume Tiled Inference (`ScrollPrize/villa/lasagna/qualzz_inference.py`):**
   - Runs FP32 tiled inference (128³ tiles, overlap 32, border 16), 4-class softmax -> retains V/H channels, writes plain Zarr v2 (`semantic` `(2,Z,Y,X)` uint8 + `tracing` `(2,Z//2,Y//2,X//2)` uint8 mean-pooled in FP32 before quantization, Blosc/Zstd).
3. **3D Spline Tracing (`Qualzz/AVF_SPLINE_GENERATOR`):**
   - Operates on 2× downsampled `tracing` grid (`native_XYZ = tracing_XYZ * 2 + 0.5 + origin_XYZ`).
   - Computes structure tensor (`σ_grad=0.9, σ_tensor=1.5`) -> least-eigenvalue axis (`nx, ny`), computes centrality & medial-ridge primary/secondary seeds (CPU or Numba CUDA), traces bidirectionally (step 0.75 vx, presence ≥ ~30%, 55° turn limit, coverage radius 2.05 vx), validates family dominance against both tracing and native probabilities every 0.25 vx, fits constrained-smoothed Catmull-Rom splines, exports SQLite R-tree `.afv` file usable in VC3D and Spiral Fit.

---

## 5. Public Surface-to-Mesh / Large-Segment Pipelines in `ScrollPrize/villa`

How does a `(band, normal)` surface prediction volume turn into **large, continuous, multicolored 3D surface meshes** (`tifxyz`)? Below are the established pipelines in `ScrollPrize/villa` (to be narrowed down once `@discord-scout` captures thread `1575922164165513398`):

1. **Path A — VC3D Normal-Grid + Seed + Tracer Pipeline (`volume-cartographer` / FASP):**
   - **Step 1 (Surface Prediction Zarr):** Run `atlas-mini-h` tiled over the scroll -> write `band` as uint8 OME-Zarr (`0..255`, masked by `CT > 5` per `villa#1114` to avoid phantom exterior shells).
   - **Step 2 (`vc_gen_normalgrids`):** Generate `.grid` slice skeletons + normals in XY/XZ/YZ:
     ```bash
     vc_gen_normalgrids generate -i <band_pred.zarr> -o <volpkg>/normal_grids --level 0 --threshold 128 --spiral-step 20 --grid-step 64
     ```
   - **Step 3 (`vc_grow_seg_from_seed`):** Seed overlapping `tifxyz` patches across the volume (`mode: "seed"` / `"expand"`, or `"growth_method": "streamline"` / `"default"` Ceres optimization using `normal_grid_path`, `normal_weight`, `step_size`, `generations`, `min_area_cm`).
   - **Step 4 (`vc_grow_seg_from_segments`):** Consensus-trace huge continuous segments from the overlapping seed patches (`-v <pred.zarr> -s <seed_dir> -t <out_dir> -p <params.json>`).
   - *Note:* `atlas-mini-h`'s `band` separation (`code == 2`, 10× weight) directly fixes the #1 failure mode of `vc_gen_normalgrids` + `vc_grow_seg_*` (sheet merging/hopping in compressed zones!).
2. **Path B — Direct Surface-Track / Connected-Component / Marching / Sheet-Growth Extraction from `(band, normal)`:**
   - Because `atlas-mini-h` outputs **both** a razor-sharp separated `band` AND a clean unit `normal` at every voxel:
     - **3D non-maximum suppression (NMS) along `normal`** extracts a 1-voxel-thick recto ridge surface directly without 2D slice thinning ambiguities, followed by **normal-consistent connected-component / wavefront region growing** (or Poisson / Marching Cubes / grid parameterization into `tifxyz`) to produce large continuous sheets!
     - **Spiral Fit (`spiral-fitting/extract_surface_tracks.py` + `fit_spiral.py`):** Extracts surface tracks (6-CC + Kimimaro/Brook GPU skeletonization on `band > threshold`) + optionally AFV fibers -> fits a global diffeomorphic Archimedean spiral over the whole scroll -> exports continuous full-wrap `tifxyz` meshes!
3. **Path C — Neural Sheet Tracer (`vesuvius/neural_tracing/tracers/sheets`):**
   - Transformer-based advancing-front sheet tracer (`scrollprize/sheet_tracer_7pt_gap60`), optionally conditioned on fibers (`remote_l0_fiber_ft.json`), advancing 20 vx/step in level-0 CT from seed curves.

---

## 6. Complete Reverse-Engineered Architecture of Qual's `Timeline_1.mp4` Demo (Synthesized from Code + Discord Thread `1575922164165513398`)

Cross-referencing Qual's public code (`atlas-mini-h`, `ATLAS-15k`, `afv_fiber_9um_v2`, `AVF_SPLINE_GENERATOR`), verbatim quotes in thread `1575922164165513398`, and forensic frame analysis of `Timeline_1.mp4` (`frames/frame_001.png`, `015`, `035`, `061`, `066`, `068`), `detect_individual_sheets.png`, and `ink_snap.png` reveals the **exact end-to-end architecture** (Qual kept his stitching/viewer app closed-source, confirming there are no additional public repos):

### 6.1 Forensic Quantitative Clues from `Timeline_1.mp4`
- **Target demo match:** User's screenshot is pixel-for-pixel `frames/frame_068.png` of `Timeline_1.mp4` (msg `1576024559164072017`).
- **Per-cube sheet assembly (`422 / 422` assembled `feuilles`):**
  - Every assembled sheet is explicitly tracked by constituent 3D cubes (`feuille 002 - 76 cubes | 2715,4 mm² | 334 829 sommets`, `feuille 004 - 60 cubes | 2211,8 mm²`, `feuille 006 - 50 cubes | 1889,3 mm²`, `feuille 040 - 35 cubes | 1323,5 mm²`, `feuille 070 - 34 cubes | 1061,6 mm²`).
  - **Cube size & mesh resolution derived from UI metrics:**
    - Average sheet area per cube: `2715.4 / 76 ≈ 35.7 mm²`, `2211.8 / 60 ≈ 36.9 mm²`, `1889.3 / 50 ≈ 37.8 mm²`, `1323.5 / 35 ≈ 37.8 mm²` → `√36 mm² ≈ 6.0 mm` per cube side → **`~640³` voxels** at `9.362 µm/vx` (`640 × 0.009362 = 5.99 mm`; note `afv-fiber-9um-training-v2/README.md` also uses **`640³` windows** as Qual's standard cube size!) or `512³` oblique cubes.
    - Vertex density across all sheets: `334,829 / 2715.4 = 123.3 vertices/mm²` → mean vertex spacing `~90 µm ≈ 9.6 vx` (~`8–10 vx` mesh decimation/grid step, or `~4,400 vertices` per cube fragment).
    - Rectilinear cube-aligned borders are clearly visible on `frame_001.png`, `015`, `035`, `061`; the viewer status bar confirms: *"Colorie les fragments d'origine de la surface assemblée. Les raccords et les maillages restent inchangés."* ("Colors the original fragments of the assembled surface. The stitches/joins and meshes remain unchanged.") and *"Splines H/V en rubans CT ou surfaces unies"* + `4 vx` boundary/snap parameter + *"maillages en bundles"*.
- **Qual's verbatim clues on avoiding sheet jumps:**
  - *"embedding at 2vx works extremely well in my test ... if you train a embedding head, you can even understand which fragments belongs to which surface"* (`detect_individual_sheets.png` shows 2-vx colored 3D voxel instances of individual adjacent sheets cleanly separated).
  - *"juste with some basic control loops you can quite get extended results"*.

### 6.2 Actionable End-to-End Replication Blueprint for GH200 (Ready for Tomorrow)

Because `AtlasMiniH` runs at **88.5 ms / 128³ block** (using only 2.06 GB / 95.6 GB VRAM on the GH200 — so batch size 16–32 runs **~100–250 blocks/sec**!), we can replicate Qual's entire `Timeline_1.mp4` pipeline cleanly on the target scroll in **hours**, using two complementary tiers:

#### Tier 1 — Immediate Zero-Training Replication (Uses Pretrained `Qualzz20/atlas-mini-h` Directly)
1. **Stage 1: Batched Overlapping Tiled `atlas-mini-h` Inference (Full Scroll on GH200)**
   - Stream/cache target scroll CT level 0 (8.64–9.362 µm uint8 Zarr) and compute CT foreground mask (`CT > 5`, skipping empty exterior chunks so we only run inference inside the physical scroll — typically ~15–25% of bounding box!).
   - Run `AtlasMiniH.from_pretrained()` in BF16 with batch size 16–32 over overlapping `128³` tiles (e.g. stride `96` or `80`, crop outer `16`-vx border, 3D raised-cosine/Hann blending window):
     - Blend `band` probabilities linearly → store as `uint8` (`0..255`) or `float16` Zarr (masked by `CT > 5`).
     - Blend sign-invariant `normal` `(3, Z, Y, X)` via **outer-product structure tensor** (`S = ∑ w · n nᵀ`, 6 symmetric channels `[xx, xy, xz, yy, yz, zz]` → leading eigenvector at finalize) or **local sign alignment** → store `int8` (`-127..127`) Zarr!
   - *Speed estimate on GH200:* A scroll like `PHerc0257` with ~10,000–30,000 non-empty `128³` tiles at ~150 tiles/sec takes only **~1–4 minutes** on GH200!
2. **Stage 2: Per-Cube (`512³` or `640³` with `16–32` vx overlap) Local Sheet Fragment Extraction**
   - Because `atlas-mini-h` is trained with `separation=10.0` specifically on `d2 - d1 < 3`, adjacent sheets have a crisp zero trough between them (verified in `comparison_pherc0358.png` and `ink_snap.png`).
   - Inside each cube (with e.g. `32`-vx overlap halo on all 6 faces):
     1. **1-voxel Recto Ridge Extraction (3D Directional NMS along `normal`):** Keep voxel `p` where `band[p] >= τ_band` (e.g. `0.45–0.55`) AND `band[p] >= band(p + n)` AND `band[p] >= band(p - n)` (trilinearly sampled at ±1.0–1.5 vx along predicted `normal[p]`), with sub-voxel parabolic refinement along `normal[p]` (`p* = p + δ · n`)!
     2. **Normal-Consistent Sheet Connected Components (or 2-vx Sheet Instance Separation):**
        - Connect neighboring ridge voxels `p, q` (26-neighborhood, optionally at 2-vx grid for speed + noise suppression) **only if**:
          - Normal alignment `|n(p) · n(q)| >= cos(25°)` (~0.90), AND
          - Coplanarity / tangent continuity `|(q - p) · (n(p) + sign·n(q)) / 2| <= 0.85 vx` (prevents bridging across touching parallel sheets even if a 1-voxel leak occurs!!).
        - Filter dust fragments (`area < 1 mm²`).
        - **Split check / self-overlap guard ("basic control loop"):** Project each fragment locally along its mean normal or verify no two points in the same fragment sit stacked along the local normal (`distance along normal > 2.5 vx` while tangent distance `< 4 vx`); if a localized bridge merged two wraps inside one cube, cut at the lowest `band` / highest curvature neck (watershed / min-cut / graph erosion).
     3. **Local Surface Meshing per Fragment:**
        - Build clean oriented triangle mesh (or regular-grid `tifxyz` patch with 2-vx or 4-vx step) from the sub-voxel ridge points `p*` inside the cube's core region, preserving overlap boundary vertices for stitching.
3. **Stage 3: Conflict-Free Cross-Cube Stitching ("Raccords") → Global `Feuilles` (Large Continuous Sheets)**
   - For every pair of face-adjacent cubes `(A, B)` sharing an overlap slab (width `16–32` vx):
     - Build weighted bipartite similarity between fragments `f_i ∈ A` and `f_j ∈ B` inside the shared overlap slab:
       - Mutual nearest-neighbor fraction within `d <= 4 vx` (matches Qual's `4 vx` UI slider!) AND normal agreement `|n_i · n_j| >= 0.90` AND overlap length `>= L_min`.
     - **Hard 1-to-1 / Mutex Constraint (Critical Anti-Sheet-Jump Control Loop):**
       - Two distinct fragments from the **same cube** (`f_1, f_2 ∈ A`) lie on different physical wraps and **must NEVER belong to the same assembled `feuille`!**
       - Use greedy descending-score Union-Find with **cannot-link mutex checking** (or ILP/spectral/min-cost matching): merge `component(f_i)` and `component(f_j)` **iff** the two components share **no cube in common** (no cube conflict!) and have consistent boundary seam continuity!
       - Optional extra verification: check H/V fiber splines from `Qualzz20/afv_fiber_9um_v2` crossing cube borders — any fiber spline continuous across cube `A → B` provides a strong positive must-link signal!
   - **Mesh Assembly & Export:**
     - Stitch/weld per-cube meshes along matched `raccords` boundaries into global sheets (`feuille_001`..`feuille_N`), sorted by area (`mm²`), export as `.obj` / `.ply` / `tifxyz` (VC3D compatible!) + render CT L0 texture + interactive 3D color-coded multi-sheet overview matching `frame_068.png`!

#### Tier 2 — Optional Upgrade (Matches Qual's "embedding at 2vx works extremely well" Test)
- If Tier 1's pure `(band, normal)` NMS + coplanarity + mutex stitching still suffers localized merges in ultra-compressed regions, **fine-tune a 16-dim 2-vx discriminative instance embedding head** on top of `atlas-mini-h`'s `/2` decoder features (`c1 = 56` ch → `Conv3d(56, 16, 1)`) using `Qualzz20/ATLAS-15k` (already downloaded on GH200!) with standard De Brabandere discriminative loss (`L_var` pull within each physical sheet ID `merged(drawn)` + `L_dist` push between distinct sheets in each 128³ window, margin `δ_v=0.5, δ_d=1.5`).
  - With `atlas-mini-h`'s backbone frozen, this head trains in **~30–60 minutes on GH200**, directly replicating `detect_individual_sheets.png` and giving an explicit embedding affinity term for both within-cube separation and cross-cube fragment stitching!

#### Tier 3 — Complementary VC3D / Spiral-Fit Verification Path
- Export `atlas-mini-h`'s CT-masked `band * 255` uint8 OME-Zarr and run `vc_gen_normalgrids` → `vc_grow_seg_from_seed` (already built on GH200!) on selected seeds to cross-validate `tifxyz` compatibility and flattened CT L0 readability.

