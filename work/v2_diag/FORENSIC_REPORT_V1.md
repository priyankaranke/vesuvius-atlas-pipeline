# PHerc0211 Baseline v1 — Coverage, Continuity & Fragmentation Forensic Report + Locked 2-Slab Benchmark Suite

Generated: 2026-12-01 (read-only CPU audit of `runs/pherc0211_full/`, `runs/pherc0211_cal_surface_model_v32/`, `runs/pherc0800_demo_stage2_v3/`, `runs/pherc0257_demo_slab_stage2_embed/`).
Raw JSON data: `work/v2_diag/coverage_audit.json`, `work/v2_diag/baseline_v1_scorecard.json`.

---

## 1. Executive Summary — Why PHerc0211 v1 Looks Like a Fragmented Mosaic vs PHerc0800

1. **The Great Z-Divide (`Z < 10240` vs `Z >= 10240`):**
   - **Mid-Scroll / ScrollFiesta (`Slabs 05–07, Z=[6400, 10240)`):** Baseline v1 ALREADY matches or beats `PHerc0800`!
     - **`562–609 frags/cube`** (vs `PHerc0800`'s `670`), **`2,220–2,394 splits/cube`** (vs `PHerc0800`'s `2,207`), **`93.2–94.1%` ridge retention**, **`82–84%` area in `>=20 mm²`** (vs `PHerc0800`'s `77.0%`), **`75.0–77.9%` exported coverage of `band >= 0.35`**, **`79.3–82.2%` of CT**, and **`7,379–8,330 mm²` Studio Ink per slab (`15.4–15.8%`)**.
   - **Upper Scroll (`Slabs 09–14, Z=[11520, 19200)` — `8,291 cm²` = `53.4%` of ALL PHerc0211 papyrus!):**
     - Wraps compress tighter (`band35/ct` jumps `31.9% -> 38.5–39.0%`, `2×` more papyrus area per slab: `1,397–1,750 cm²` vs `843 cm²`), AND **`0 / 103` `ATLAS-15k` PHerc0211 patches exist in `Z=[10240, 15360)`** (plus `SurfaceModel-r1` held out PHerc0211 & its #1 tight-wrap twin `PHerc0358`, while training on `2,022` `PHerc0800` patches = `19.6×` more!).
     - Consequently, **intra-cube shattering explodes `4.9×`**: `frags/cube` jumps `562 -> 2,783`, `splits/cube` jumps `2,220 -> 6,903` (`3.1×`), `--min-voxels 600` culls **`25.1%` of NMS ridge voxels** (vs `5.9%` in Slab 06), trapped interior area (`0` cube faces) jumps **`4.3×`** (`4.1% -> 17.6%`), `>=20 mm²` survival crashes **`83.7% -> 37.5%`**, and exported `top-1200` band coverage plummets **`6.4×`** (`77.9% -> 12.2%` in Slab 10, `19.2%` in Slab 09) — **despite Slabs 09–11 having the HIGHEST Studio Ink density in the entire scroll (`17.1–18.1%`!)**.
2. **4-Stage Loss Waterfall (`15,530.7 cm²` extracted -> `4,867.8 cm²` exported):**
   - **Stage 1 (`band >= 0.35`):** Covers `35.6%` of `ct_mask > 0` (`38.5–39.0%` in tight upper slabs, `26.9%` in outer `80–100%R` ring where weak band `0.15..0.35` rises to `34.5%`). Radial variation in exported coverage is modest (`32.0–35.5%` across rings); Z-height tight-wrap compression is the dominant axis.
   - **Stage 2A (`extract_fragments`):** Voxel coverage of `band >= 0.35` is **`98.4–99.9%`**, proving papyrus IS extracted — but shattered:
     - **`19.26%` of all NMS ridge voxels culled** globally (`31.88B -> 25.74B`; `25.1%` in Slab 10).
     - **`86.2%` of fragments (`2.10M / 2.44M`) are `<0.5 mm²`** (`2,746 cm²` = `17.7%` area); **`<5 mm²` holds `42.7%` of all area (`6,629 cm²`)** vs only **`20.1%` on PHerc0800** and **`23.6%` on PHerc0257** (`2×` worse shattering!).
     - **`47.5%` of fragments (`1.16M`) = `1,942 cm²` (`12.5%` area; `17.6%` in Slab 10) touch `0` cube faces** (trapped inside cube — unreachable by any cross-cube stitcher!).
   - **Stage 2B (`stitch_raccords` — 60-Dense-Face Rejection Funnel):**
     - Of `19,655` geometrically-passing pairs (`med<=4`, `p75<=4`, `dot>=0.90`, `mv>=120`, `rec>=0.25`):
       - **Only `4,423` (`22.5%`) were scored by `score_seams_embed`** (because `seam_candidates.json` filtered to pass-1 `>=20 mm²` feuilles to save GPU hours!). Embed veto rate on scored pairs is only **`4.5%` (`199/4,423`)**.
       - **`7,739 / 19,456` (`39.8%`!) of geometrically-passing, embed-clean pairs were DROPPED by 1-to-1 reciprocity** — mostly because unscored `<20 mm²` split fragments could NOT trigger `v3.2` `1-to-N` embed rescue! Scoring **100% of seams via CPU `face_embed_cache` (`<15s`)** unlocks `~4×` more 1-to-N rescues!
     - **`18,401` pairs pass BOTH `dist <= 4.0 vx` AND `normal_dot >= 0.90`** but fail support (`1,014` only `mv<120` with `745` in `mv 30..119`; `3,618` only `recall<0.25`; `13,769` both).
     - **`8,683` pairs have `normal_dot >= 0.90` and `mv >= 120` within `4–8 vx`** (slight cross-cube misalignment/warp gaps — prime target for strict embed-gated gap bridging!).
     - Normal angle (`0.80..0.90` with `mv>=120`) is negligible (`5` pairs across 60 faces). Global UF conflict rejects are small (`5.2%` of reciprocal edges).
   - **Stage 2C (`export` Cutoff):** `pherc0211_full` exported **`79 sheets/slab`** (`top-1200` across `15.2` slabs = `31.7%` of total) vs `PHerc0800_v3`'s **`450 sheets/slab`** (`5.7×` higher sheet budget = `53.8%`). Raising cutoff: `top-2400 = 6,211 cm² (40.0%)`, `top-4000 = 7,206 cm² (46.4%, ~>=50mm²)`, `top-8396 (>=20mm²) = 8,570 cm² (55.2%)`.
   - **Per-Cube Sheet Fill (`mm²/cube`):** Qual's `Timeline_1.mp4` achieves **`36–38 mm²/cube`** (~100% of a `640²` face at `9.362 µm` = `35.9 mm²`); `pherc0211_full` exported median is **`12.17 mm²/cube`** (`17.12` top-50, `9.52` standalone Slab B) — showing even exported sheets lose >50% of each cube to intra-cube splits & unrescued 1-to-N seams!

---

## 2. Full-Height Z-by-Z Coverage & Fragmentation Table (`pherc0211_full`)

| Slab | Z Range | Cubes | Frg/c | Spl/c | Kept% | Trap% | Ext cm² | >=20 cm² | >=50 cm² | Top1200 | Top2400 | Top4000 | CovBand% | CovCT% | Ink>0.5 mm² | Ink% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | `[0, 1280)` | 86 | 77 | 521 | 13.8 | 44.9 | 10.7 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 0.0% | 0.0 | 0.0 |
| 01 | `[1280, 2560)` | 95 | 1579 | 4387 | 72.4 | 17.6 | 671.4 | 279.8 | 215.5 | 111.2 | 166.7 | 218.7 | 17.9% | 23.9% | 1210.3 | 13.7 |
| 02 | `[2560, 3840)` | 95 | 1455 | 4126 | 84.2 | 10.2 | 1076.9 | 668.1 | 555.1 | 364.3 | 482.2 | 559.2 | 39.0% | 51.2% | 4633.7 | 16.0 |
| 03 | `[3840, 5120)` | 84 | 1195 | 3641 | 86.8 | 7.8 | 983.3 | 703.5 | 635.0 | 495.2 | 581.7 | 636.8 | 56.8% | 65.0% | 6755.6 | 15.6 |
| 04 | `[5120, 6400)` | 87 | 965 | 3121 | 88.0 | 7.3 | 938.2 | 694.7 | 633.6 | 520.3 | 585.9 | 635.3 | 61.6% | 70.4% | 7259.3 | 15.4 |
| 05 | `[6400, 7680)` | 81 | 582 | 2225 | 93.2 | 4.5 | 857.5 | 708.9 | 665.8 | 579.7 | 624.6 | 666.8 | 75.5% | 79.3% | 8330.2 | 15.8 |
| **06 (Slab A)** | **`[7680, 8960)`** | **76** | **562** | **2220** | **94.1** | **4.1** | **843.3** | **706.1** | **658.5** | **575.5** | **627.0** | **660.1** | **77.9%** | **82.2%** | **8211.1** | **15.5** |
| 07 | `[8960, 10240)` | 77 | 609 | 2394 | 93.4 | 4.4 | 825.0 | 673.3 | 618.3 | 526.5 | 578.7 | 620.4 | 75.0% | 80.4% | 7378.7 | 15.4 |
| 08 | `[10240, 11520)` | 96 | 1367 | 3836 | 84.6 | 10.0 | 1028.1 | 630.5 | 520.9 | 376.1 | 450.2 | 526.0 | 45.4% | 58.5% | 5024.1 | 16.5 |
| **09 (Slab B)** | **`[11520, 12800)`** | **112** | **2665** | **6550** | **75.5** | **17.1** | **1396.6** | **557.6** | **436.1** | **247.6** | **359.7** | **440.4** | **19.2%** | **28.5%** | **3035.2** | **17.1** |
| 10 | `[12800, 14080)` | 133 | 2783 | 6903 | 74.9 | 17.6 | 1682.0 | 631.0 | 439.9 | 183.3 | 336.2 | 448.8 | 12.2% | 19.2% | 2213.4 | 18.1 |
| 11 | `[14080, 15360)` | 137 | 2612 | 6502 | 76.6 | 16.3 | 1750.2 | 694.9 | 497.8 | 259.6 | 383.5 | 509.1 | 15.4% | 23.5% | 3575.6 | 17.6 |
| 12 | `[15360, 16640)` | 129 | 2151 | 5648 | 79.9 | 14.0 | 1601.7 | 801.1 | 641.4 | 397.9 | 543.8 | 648.6 | 27.3% | 37.2% | 4397.9 | 14.7 |
| 13 | `[16640, 17920)` | 116 | 2286 | 6208 | 75.0 | 16.7 | 1267.5 | 562.4 | 443.7 | 244.4 | 365.1 | 449.9 | 21.1% | 31.1% | 1693.2 | 10.4 |
| 14 | `[17920, 19200)` | 76 | 1592 | 4138 | 75.8 | 16.0 | 593.0 | 254.8 | 181.5 | 45.1 | 125.6 | 184.7 | 9.2% | 14.8% | 225.4 | 8.5 |
| 15 | `[19200, 19416)` | 7 | 177 | 530 | 70.6 | 6.9 | 5.3 | 2.0 | 1.2 | 0.2 | 0.5 | 1.2 | 4.6% | 6.6% | 1.0 | 5.5 |

---

## 3. Side-by-Side Cross-Scroll Comparison

| Run | Slabs | Cubes | Frags/c | Splits/c | Area/c (cm²) | Frag Mean (mm²) | <5mm² Area% | >=20mm² % | >=50mm² % | Exp/Slab | Exp % | mm²/c (med) | Seams/c | UF Rej% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PHerc0800_demo_v3` | 1.0 | 166 | **670** | 2207 | 9.90 | **1.476** | **20.1%** | **77.0%** | **64.3%** | **450** | **53.8%** | 14.47 | 104.9 | 8.2% |
| `PHerc0257_demo_embed` | 4.5 | 475 | **678** | 1938 | 9.92 | **1.463** | **23.6%** | **72.3%** | **56.7%** | 133 | 31.2% | 12.66 | 134.8 | 8.7% |
| `PHerc0211_full_v1` (all) | 15.2 | 1487 | **1640** | 4467 | 10.44 | **0.637** | **42.7%** | **55.2%** | **46.0%** | **79** | **31.7%** | 12.17 | 219.9 | 5.2% |
| `PHerc0211_full` Slab A | 1.0 | 76 | **562** | 2220 | 11.10 | ~1.97 | — | **83.7%** | **78.1%** | — | **68.2%** | 13.88 | — | — |
| `PHerc0211_cal_v32` (Slab B) | 1.0 | 112 | **2673** | 6135 | 12.48 | **0.467** | **55.8%** | **37.4%** | **27.1%** | 600 | 34.2% | 9.52 | 281.6 | 2.7% |

---

## 4. Locked 2-Slab PHerc0211 Benchmark Suite (`work/v2_diag/benchmark_suite.py`)

Both slabs are **exact shape `(1280, 5120, 6400)` = `20` macro-tiles**, exact `640`-cube phase-aligned with `pherc0211_full`:
- **Slab A (High-Value Ink / ScrollFiesta Zone):** `--bbox 7680 8960 1280 6400 0 6400` (`76` active cubes, 100% inside ScrollFiesta `[6656, 10752)`, `27` ATLAS-15k patches).
- **Slab B (Hard Tight-Wrap Shattering & Inner-Bend Pocket):** `--bbox 11520 12800 640 5760 640 7040` (`112` active cubes, exact match to `pherc0211_cal_surface_model_v32`, `0` ATLAS-15k patches, representative of upper half `Z=[11520, 19200)`).

### 1-Command Scorer (`work/v2_diag/score_benchmark.py`)
```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/ubuntu/qual-reverse-eng/.venv/bin/python /home/ubuntu/qual-reverse-eng/v2_diag/score_benchmark.py <run_dir> [--slab A|B|auto]
```

### Baseline v1 Diagnostic Scorecard (Final `1200/1200` Studio Ink)

| Run | Slab | cov_band% | cov_ct% | tot_cm2 | ge50_cm2 | top100_cm2 | top1_cm2 | mm2/cube | purity | tifxyz% | ink>0.5_mm2 | ink_dens% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline_v1_Full (top-1200) | A | 77.6% | 82.0% | 843.3 | 658.5 | 360.7 | 8.20 | 13.88 | 1.0128 | 100.0% | 8711.9 | 15.20% |
| Baseline_v1_Full (top-1200) | B | 19.1% | 28.3% | 1396.6 | 436.1 | 213.6 | 8.07 | 11.87 | 1.0043 | 100.0% | 3870.3 | 15.74% |
| Baseline_v1_Standalone (top-600) | B | 35.5% | 46.3% | 1397.5 | 378.1 | 210.4 | 6.16 | 9.52 | 1.0171 | 100.0% | 2433.0† | 18.69% |

*Full-scroll Studio Ink scored on all `1200/1200` sheets (`studio_index.json`). †Standalone top-50 sheets scored.*
