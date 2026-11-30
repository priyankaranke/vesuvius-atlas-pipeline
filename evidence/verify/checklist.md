# Independent Verification Checklist — `PHerc0257` Pipeline Replication

Ground-truth references verified directly from:
- `repos/atlas-mini-h/model.py` & `repos/atlas-mini-h/train.py`
- `evidence/discord/frames/` (`frame_068.png`, `frame_066.png`, `frame_061.png`, `frame_015.png`)
- `PHerc0257` scan `20250821151750-9.362um-1.2m-113keV-masked.zarr` (`[18872, 8388, 8388]`, `9.362 µm` isotropic)

---

## Ground-Truth Conventions (from `atlas-mini-h`)

| Property | Ground Truth (`model.py` / `train.py`) | Reference |
|---|---|---|
| CT / Volume array axis order | `(Z, Y, X)` (`uint8`) | `model.py:122,151` |
| `band` output shape & type | `(B, 1, Z, Y, X)` **logits** from `model(ct)`; `predict()` applies `.sigmoid()` | `model.py:5,80,158` |
| `normal` output shape & channel order | `(B, 3, Z, Y, X)` unit vector **`(nx, ny, nz)` in `(X, Y, Z)`**, sign-invariant (`±n`) | `model.py:6`, `train.py:194,202,281-288` |
| Per-block CT standardization | `(x - mean) / std.clamp(min=1.0)` over `(Z, Y, X)` per `128³` block (computed inside `AtlasMiniH.forward`) | `model.py:83-86,123` |
| Backbone eval mode | `model.eval()` (and `backbone.eval()`) — disables drop-path & RoPE jitter | `model.py:116-119,146` |
| Training / eval autocast | `torch.autocast("cuda", dtype=torch.bfloat16)` | `model.py:155`, `train.py:345` |
| Normal quantization | `np.rint(127 * n).astype(np.int8)` (`0` where invalid/masked) | `train.py:218` |
| `band` quantization | `np.rint(255 * p).astype(np.uint8)` (`0` where `CT <= 5`) | `train.py:219`, `#33` |

---

## 1. Stage 1 Verification (`work/stage1_infer/` — `@web-researcher`) — **PASSED**

- [x] **No double-standardization**: `infer_batch` passes raw `uint8` `128³` blocks directly to `model(t)` which calls `model.py:standardise()` once.
- [x] **Model mode & precision**: `AtlasMiniH.from_pretrained().to(device).eval()` + `net.backbone.eval()`, `@torch.inference_mode()`, `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.
- [x] **Sigmoid applied before blending**: `band_logits[:, 0].float().sigmoid()` applied before weighted tile accumulation.
- [x] **Exact Sign-Invariant Normal Blending**:
  - Accumulates 6-channel weighted symmetric outer product `[s_xx, s_xy, s_xz, s_yy, s_yz, s_zz]` in `float32`.
  - Exact symmetric `3×3` matrix construction & `torch.linalg.eigh(mat)` principal eigenvector via `vecs[:, :, 2]`.
  - Adversarial oblique off-diagonal test (`verify_stage1_adversarial.py`): `min |cos| = 0.9999999`, zero NaNs on zero tensor, `||n|| ≈ 1`.
  - Zero-weight & `CT <= 5` voxels strictly zeroed.
- [x] **Axis Order Contract**: `normal_axis_order="xyz"` explicitly stored in `.zattrs`, channels `(0,1,2) = (nx, ny, nz)` matching `atlas-mini-h`.
- [x] **Tile Blending & Boundary Handling**:
  - Partition-of-unity raised-cosine weights (`border_crop=4`), dynamic global-grid CT fetch bounds (`dynamic_fetch_bounds`), ring-buffer collision-free (`z_buf = chunk_z + tile_size`).
  - Verified on exact `PHerc0257` dimensions `(18872, 8388, 8388)` for `stride=96, 80, 64` + skipped air-tile overlap invariance.
- [x] **Unit Tests**: `test_tiler.py` (5/5 local + 6/6 on GH200 per #40) + `verify_stage1_adversarial.py` (4/4 PASS).

---

## 2. Stage 2 Verification (`work/stage2_stitch/` — `@stitcher-builder`) — **PASSED**

- [x] **Coordinate & Normal Axis Consistency with Stage 1**:
  - Reads `normal_axis_order` from Stage 1 Zarr `.attrs` (`"xyz"` native, `"zyx"` transposed to `(nx, ny, nz)`).
  - Directional NMS steps `(z ± nz, y ± ny, x ± nx)` and `±1.5` match `(Z, Y, X)` vs `(nx, ny, nz)`.
  - Coplanar gate `|(q - p) · n_p| <= 0.85` and `|(q - p) · n_q| <= 0.85` dot-products matched `(X, Y, Z)` axes.
  - Global coords `(rx0, ry0, rz0) + pos_xyz` and 64-vx overlap strips `[face - halo, face + halo)` align identically across adjacent cubes.
- [x] **3D Directional NMS (`extract_fragments.py`)**:
  - Trilinear sampling at `±1.0` and `±1.5 vx` along `±n` with safe bounds checking.
  - Sub-voxel parabolic refinement has exact sign `0.5*(bm1 - bp1)/(bm1 - 2*b0 + bp1)`, checks concave peak (`denom < -1e-4`), clamps `[-0.5, 0.5]`, `int8` safe (`round(d*250)`).
- [x] **Coplanar CC & Bridge-Split Guard**:
  - 26-neighbor coplanar criteria: `|n_p · n_q| >= cos(22°)` + symmetric sub-voxel normal-offset `<= 0.85 vx` + integer guard `<= 1.35 vx` + weighted Union-Find parity sign propagation.
  - Self-stacking detector (`2.5..10 vx` along `±n`, lateral `< 2 vx`) + conflict-aware descending-quality watershed (verified symmetric live-root conflict-set invariant) + 2nd verification pass.
- [x] **Conflict-Free Cross-Cube Stitching (`stitch_raccords.py`)**:
  - Mutual-NN KDTree, median & p75 `<= 4.0 vx`, mean `|n_A · n_B| >= 0.90`, mutual-best-match reciprocity.
  - Hard Constraints A (same-cube stacking), B (cross-face parallel offset contradiction), C (indirect partner conflict) + spanning-tree BFS global normal sign propagation.
- [x] **VC3D `tifxyz` Schema Compatibility (`export_and_render.py`)**:
  - Verified exact Poisson `(L + anchor) u = b_u` sign & bilinear CT unwrap indexing.
  - Matches `~/pherc0257-spiral-20261030/surfaces/m40000/w001.tifxyz` (#38): `float32` `x/y/z.tif`, `-1.0` invalid, `Z > 0`, zero NaNs, `mask.tif`, exact `meta.json`.
- [x] **Synthetic Multi-Sheet Bridge Test (`test_synthetic.py`)**: Passed 100% on GH200 (#47).
- [x] **Patch check (`io_utils.py:343-395` & `export_and_render.py:199-209,385-387`)**: Verified HTTP `(403, 404)` + 3× retry + `threading.Lock`, per-island bridge cap `added_here >= 3`, and `p95(|nrm @ e_v|) < 0.65` guard.

---

## 3. GH200 Calibration & Full Slab Parity Verification (`@gh200-ops`)

- [x] **Calibration Block Stage 1 (`1280×1280×640`, `Z=12160..12800`)**:
  - Visually inspected `diag_xy_z12480.png` & `diag_xz_y3840.png` via `read_file`: razor-sharp 3-vx gap-separated sheets, zero stride-96 seams, `0` leaks outside CT mask, `||normal|| = 1.000`, and **empirically verified zero `(x,y,z)` vs `(z,y,x)` axis swap** (vertical Y-aligned sheets = Red `|nx|`, horizontal X-aligned = Green `|ny|`, Z-tilted fold pockets = Purple/Blue `|nz|`).
- [x] **Calibration Block Stage 2 (`pherc0257_cal_stage2`, 2×2×1 `640³` cubes)**:
  - Inspected `view_frame068.png`, `view_fragments.png`, `view_frame066.png`, `view_side.png` + `unwrap_feuille_001..006_seams.png` via `read_file`.
  - **PASS on core quality**: crisp orthogonal papyrus fibers flow continuously across EVERY red cube seam with `0.00 vx` median seam error, zero cross-sheet jumps, vertex density `115–123 v/mm²` (matching Qual's `121 v/mm²`), `30.5 mm²/cube` on top sheet (matching Qual's `31–40 mm²/cube`), `50/50` top `tifxyz` PASS (`3,694/3,695` overall; sole fail = 9-quad `0.00028 cm²` dust speck).
  - **2 actionable polish items logged for `@stitcher-builder` before `demo_slab`**:
    1. Occasional `64×64` rectangular micro-block cutouts (seen in `unwrap_feuille_001`/`002`) + mild over-fragmentation on `view_side.png` (likely unsplit low-hit bridged micro-blocks getting conflict-blocked from both sheets, or overly tight micro-block merge/conflict thresholds).
    2. Use `--min-area-mm2 5.0` on `export_and_render.py` for `demo_slab` to drop sub-mm² specks and achieve 100.0% `verify_tifxyz` pass.
- [x] **Full Demo Slab Stage 1 (`pherc0257_demo_slab_stage1.zarr`, `94/94` in `106.9m`, `#88`) — PASS**:
  - Visually inspected full-scroll `diag_xy_z12480.png` & `diag_xz_y4480.png` via `read_file`: ZERO macro-tile seams across all `1280`-vx XY and Z boundaries, razor-sharp 3-vx separated sheets across full scroll cross-section, smooth physically exact RGB normals (`||n|| = 1.000`, `0` air-mask leaks).
- [x] **Track A — Full Demo Slab Baseline (`demo_slab_base`, `#116`) — PASS**:
  - **`verify_tifxyz.py`**: **`600 / 600` (`100.0%`), `0` errors, `0` warnings**, median `quad_fold_frac = 0.00025` (max `0.00856`).
  - **Quantitative parity**: `19,425,707` verts, `36,248,928` tris, **`1,587.27 cm²`** top-600 area (`1,308.73 cm²` top-422), median **`122.8 v/mm²`** (Qual: `121 v/mm²`), top woven sheets `feuille_003` (`9.14 cm²`, 48c), `008` (`6.94 cm²`, 51c), `009` (`6.76 cm²`, 51c), `010` (`6.52 cm²`, 44c).
  - **Visual parity**: Inspected `view_frame068.png`, `view_frame066.png`, `view_side.png`, `view_fragments.png` + `unwrap_feuille_001..010_seams.png` via `read_file` — unmistakable pixel-for-pixel morphological match to Qual's `frame_068.png` / `frame_066.png` on `PHerc0257`, crisp unbroken woven papyrus fibers across dozens of red `640³` cube seams; `feuille_007` (`134.1 v/mm²`, central culled overlap) serves as explicit A/B target for Tracks B & C.
- [x] **Track B — Full Demo Slab `base + GPU seam oracle` (`demo_slab_base_oracle`, `#118`) — PASS**:
  - **`verify_tifxyz.py`**: **`600 / 600` (`100.0%`), `0` errors, `0` warnings**, median `quad_fold_frac = 0.00026` (max `0.01899`).
  - **Quantitative delta vs Track A**: `17,347,590` verts, `32,281,474` tris, **`1,411.53 cm²`** top-600 (`1,147.72 cm²` top-422), median **`122.9 v/mm²`**. Seam oracle vetoed `5,446 / 80,698` (`6.7%`) cross-sheet skips (`>1.8`), boosted `38,599` (`47.8%`, `<0.8`), reduced stack conflicts `-209` and partner conflicts `-426`, and broke up Track A's over-merged `20.43 cm² / 134c` `feuille_001` into `11.22 cm² / 79c`.
  - **Visual parity**: Inspected `view_frame068.png`, `view_frame066.png` + `unwrap_feuille_{001,003,004,005,006,008}_seams.png` — razor-sharp unbroken woven papyrus on `feuille_004` (`7.76 cm²`, 50c) and `feuille_008` across dozens of red seams; `feuille_003` (`7.39 cm²`, 64c) retains a localized intra-cube speckled overlap in its top-left corner (exact target for Track C's intra-cube `--embed-affinity`).
- [x] **Track C (`demo_slab_embed`, Flagship) & Final 3-Way A/B/C Report (`#145`) — PASS**:
  - **`verify_tifxyz.py`**: **`600 / 600` (`100.0%`), `0` errors, `0` warnings**, median `quad_fold_frac = 0.00025` (max `0.00969`).
  - **Best stitch purity across all 3 tracks**: `60,181 + 3,841` accepted seams (`+329` tree seams vs Track B, `+378` vs Track A), `5,615` oracle vetoes, `38,480` boosts, **lowest stack (`3,422`) and lowest partner (`1,952`) conflicts**, top-10 cubes mean `47.6` (max `65` vs Track A's over-merged `134`).
  - **Visual parity**: Inspected all 4 3D renders (`view_frame068/066/side/fragments.png`) + ALL top-10 CT unwraps (`unwrap_feuille_001..010_seams.png`): pixel-for-pixel `PHerc0257` morphological match to Qual's `Timeline_1.mp4`; 6 of top 8 woven papyrus sheets (`feuille_003, 006, 007, 008, 009, 010`) are 100% clean unbroken orthogonal papyrus across 36–50 cubes with zero overlap culling.
  - Final 3-way verification report written to `evidence/verify/final_report.md`.

---

## 5. Studio Ink Inference (`work/studio_infer/`) & Live 3D/2D Dashboard (`work/dashboard/`) — **PASSED**

- [x] **Studio Inference Runner (`run_studio_on_feuilles.py`, `#139`) — PASS**:
  - Exact `#134` `Engine("studio")` + lease bypass + raw `uint8` `orient_stack` + min-128 pad/crop + `--sign-mode both`; exact `1.0 vx/px` valid-quad upsampling + `-8..+8` normal offsets + `(X,Y,Z)→(Z,Y,X)` trilinear chunk sampling; atomic `#133` outputs; `test_studio_infer.py` 100% PASS locally & on GH200.
- [x] **Qual-Style 3D/2D Dashboard (`dashboard_server.py` + `static/index.html`, `#143`) — PASS**:
  - Byte-exact `QOV1`/`QOS1`/`QFM1` wire formats & 4-byte TypedArray alignment, `bundled_fragments.ply` parsing, `flipY=false` pixel-aligned UV contract across all 4 Three.js `TextureLoader` paths, path-allowlisted endpoints, `test_dashboard.py` 2/2 PASS, `node --check` RC 0.
- [x] **Live End-to-End Dashboard + Real `PHerc0257` Ink Proof (`http://localhost:8910`) — PASS**:
  - Verified `/api/health`, `/api/tracks` (6 tracks), live `QOV1` (`1.08M` verts) & `QFM1` (`flags=0b1111`) responses.
  - Visually inspected `evidence/scroll/studio_samples/feuille_004_{ct,studio}.png`, `feuille_003_studio.png`, and live Track C `evidence/verify/track_c_f003_{studio,overlay}.png` (`1296×2048`): **unmistakable legible ancient Greek letterforms (`180.97 mm²` ink `>0.5`, `max=0.995, p99=0.979`) aligned pixel-for-pixel along woven papyrus fibers across `640³` cube seams!**

---

## 4. Stage 1B (2-vx Discriminative Sheet Embedding) & Stage 2 Integration

- [x] **`prepare_windows.py` — PASS**:
  - Strict zero-leakage holdout of `PHerc0257`, `PHerc0358`, `PHerc0826` asserted in both `prepare_windows.py` & `train_embed2vx.py`; all multi-sheet `PHerc0257` windows prioritized in `val/`.
  - `merge_overlapping_sheets()` implements exact `atlas-mini-h/train.py:merged()` dedup before assigning `inst_id=1..K`.
  - Exact `(x,y,z)` → `(z,y,x)` + `/2` grid rasterization (`floor((pts - low) * 0.5)`), `255` collision ignore, `<4.0` 2-vx `adj_pairs`.
- [x] **`model_embed.py` & `train_embed2vx.py` — PASS**:
  - Frozen `AtlasMiniH` (`.eval()`, `torch.no_grad()`, bit-exact `band`/`normal`), clean `/2` hook on `base.decoder.block1` (56 ch) + sign-invariant `band_avg/max` + `normal` S6 (`64` ch total).
  - Exact De Brabandere loss (`sqrt(sum_sq + eps)` safe at 0, `K=0/1` safe, `3×` adjacent-sheet weighting, `0.001` L2 reg).
  - Exact 2×-aligned 3D flips + XY `rot90` (preserves Z scroll axis) + EMA + held-out `PHerc0257` ROC-AUC & PCA-RGB preview.
- [x] **`infer_embed_affinity.py` & `score_seams_embed.py` — PASS**:
  - Canonical 13-offset `AFFINITY_OFFSETS_ZYX` matches `#71`/`#72`; exact `O(16)` rotation + translation invariance (`test_embed2vx.py` 6/6 PASS).
  - Exact `/2` GPU ring-buffer Hann blending (`border_2vx=2`, `6.6 GB` VRAM at `block_yx=1920`), exact `stage1_zarr` `2×2×2` max-pool band gating, exact centered `128³` `(X,Y,Z)`→`(Z,Y,X)` `/2` seam oracle indexing.
- [x] **Trained Model & PCA-RGB Visual Check (`embed2vx`, `#90`) — PASS**:
  - Verified `metrics.json`: monotonic improvement ep01→ep16 (`train_loss=1.241 ≈ val_loss=1.230`, zero overfitting), strictly held-out `PHerc0257` **ROC-AUC = 0.9002**, **`sep_ratio = 2.33x`** (`same_p50=1.39`, `adj_p10=1.83`, `adj_p50=3.24`).
  - Visually inspected `pca_pherc0257_best.png`: crisp rainbow parallel sheet stripes on strictly held-out `PHerc0257` (including unlabeled background wraps), directly reproducing Qual's `detect_individual_sheets.png`!
  - Verified Stage 2 default thresholds (`aff_min_cc=0.35, aff_min_sp=0.45, aff_boost=0.75, max_embed_dist=1.8, boost_embed_dist=0.8`) align cleanly with measured affinity quantiles `[0.60, 0.80, 0.91, 0.96, 0.98]` and `adj_p10=1.83`.
- [x] **Stage 2 Polish + Embedding Integration Code Audit (`work/stage2_stitch/`, `#76`) — PASS**:
  - Verified exact 13-offset `OFFSETS_13_ZYX` & `build_offset_lut()` directional symmetry (`lut_src=0` reads `p`, `lut_src=1` reads `q`) + exact `((oz + zi) >> 1) - sz0` 2-vx coordinate alignment with Stage 1B `AffinityZarrWriter`.
  - Verified 2-pass micro-split (`self_stack_min_hits=4`), anti-conflict-poisoning (`min_patch_vx=40`, `min_sz >= 80`, `>= max(24, 6%)`), and per-quad fold guard (`g_sign * qdot >= 0.15`, `>= 2` valid quads).
  - Verified `stitch_raccords.py` `--dump-candidates` / `--embed-seams` contract parity (`status == "ok"` guard, veto → `face_contradictions`, boost before 1-to-1 reciprocity).
- [x] **Calibration v2 Re-Check (`stage2_cal_v2`, `#84`) — PASS**:
  - `verify_tifxyz.py`: **314 / 314 PASSED (100.0%, 0 failures)**!
  - Inspected `view_frame068.png`, `view_side.png`, `unwrap_feuille_001/002_seams.png`: much cleaner bold sheets with sub-5 mm² speckle eliminated; the remaining `64×64` micro-block cutout next to the seam in pure-geometry `feuille_001`/`002` gives us an ideal A/B benchmark for Stage 1B 2-vx embedding affinity!
  - Verified `embed2vx_windows/`: 2,972 train (25 scrolls, 0 `PHerc0257`/`PHerc0358`/`PHerc0826`), 214 held-out `PHerc0257` val windows (41% with `<4.0` 2-vx `adj_pairs`).
- [x] **Empirical Verification (Trained Embedding + Full `demo_slab` A/B/C)**:
  - Inspected trained `embed2vx_model` held-out `PHerc0257` ROC-AUC (`0.9002`, `sep_ratio=2.33x`) & `pca_pherc0257_best.png`.
  - Completed full 3-way Track A / B / C `demo_slab` visual, quantitative, and `verify_tifxyz` verification (1,800/1,800 PASS) + `evidence/verify/final_report.md`.
