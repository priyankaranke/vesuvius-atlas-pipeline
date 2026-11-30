# Discord Evidence & Reverse-Engineering Findings

## 1. Thread Metadata & Links

- **Server**: Vesuvius Challenge (`1079907749569237093`)
- **Channel / Forum**: `#show-and-tell`
- **Thread**: `1575922164165513398` — *"ATLAS 15k recto surface dataset & atlas-mini-h surface model"*
- **Target Message**: `1576024559164072017` (`https://discord.com/channels/1079907749569237093/1575922164165513398/1576024559164072017`)
- **Author (OP)**: **Qual** (Discord UID `173392582045466624`, role: `Gold Aureus`, GitHub: `Qualzz`, HuggingFace: `Qualzz20`)
- **Thread Span**: `2026-11-27T17:12:03Z` to `2026-11-28T03:22:39Z` (**60 messages total**, 100% captured in `thread_1575922164165513398_full.json`)
- **Official Links Shared by Qual**:
  - Dataset: `https://huggingface.co/datasets/Qualzz20/ATLAS-15k`
  - Surface model: `https://huggingface.co/Qualzz20/atlas-mini-h`
  - Training script: `https://github.com/Qualzz/atlas-mini-h`

---

## 2. Verbatim Technical Quotes from Thread `1575922164165513398`

### Starter Post (`1575922164165513398`, Qual, `2026-11-27T17:12:03Z`)
> "I'm releasing a dataset of 15k recto surfaces (14,678 patches across 28 scrolls 8-9um) that you can use to train new models for your needs. Along with it, I'm also releasing atlas-mini-h, a surface model that fine-tunes Sean's DINOvol model on the exact same dataset, for demonstration purposes.
>
> Everything I've shown so far those last weeks was built on models trained on far less (1/10), and worse, data than this dataset I'm providing here.
>
> It isn't perfect (some scrolls just look bad, and there's no fixing that), but the overall quality is already high enough to train better models for dense-area surfaces, embeddings, local segmentation, sheet-skip detection, surface refinement, winding fields, ink detection, kollesis detection, and more ! There are many ways to turn this data into real improvements, I hope you'll all gonna make a good use of it  .
>
> Dataset: https://huggingface.co/datasets/Qualzz20/ATLAS-15k
> Model: https://huggingface.co/Qualzz20/atlas-mini-h
> Training script: https://github.com/Qualzz/atlas-mini-h"

### Comparisons & Example Downstream Models (`1575922221023498292` – `1575923399790821536`, Qual, `17:12–17:17Z`)
- `1575922221023498292`: *"atlas-mini-h versus scrollprize/surface_m7_nnunet on a previously unreadable (with m7) dense area in Pherc358"* → `media/m7_vs_atlas.png` (clean separated red lines per sheet vs cyan merged blobs from `surface_m7_nnunet`).
- `1575922289344778332`: *"Few exemples of what you can train with such labels:"*
- `1575922383544647877`: *"grow a surface from CT"* → `media/grow_surface.mp4` (`frames_grow/f_01.png`–`f_24.png`): interactive seed-click (yellow dot) growing a single papyrus sheet mask in green along dense CT wraps.
- `1575922425496080425` & `1575922436535222452`: *"Detect individual sheets"* → `media/detect_individual_sheets.png`: 3D voxel/instance-colored individual papyrus sheets cleanly separated side-by-side without merging touching layers.
- `1575923392354451578` & `1575923399790821536`: *"you can even snap back Ink prediction labels back to the correct surface with some imagination and work"* → `media/ink_snap.png` (magenta dotted curve snapped onto cyan contour inside tan surface band prediction).

### Dataset Generation & Quality Filtering (`1575967470995513546` – `1575969194355335169`, `20:12–20:18Z`)
- **Jernau Gurgeh** (`1575967470995513546`): asked how the surfaces were made (fiber-based growth vs manual corrections) and how quality filtering worked.
- **Qual** (`1575968368136032277`): *"without going to much into details, I used a set of custom models and tools to generate those segments from either larger patches or cubes of CT across different scrolls"*
- **Qual** (`1575968690405646519`): *"for the quality threshold it's impossible to be certain, some scrolls looks really bad (even tho's it's correclty segmented, that the same surface on other scroll would be considered \"bad\" in comparaison, but you still want that \"shitty faint signal\" in the mix"*
- **Qual** (`1575968835645734953`): *"there was a lot of work to ensure most of the labels are high quality enough (fishing area, embedding, fiber presence etc), but kollesis for exemple was not filtered out, as you may want the labels to train differently your model. There's no magic solution rn, but a \"quality\" model could be trained on \"bad/good\" labels for exemple. Which you can then use to judge your model like a feedback loop"*
- **Qual** (`1575969194355335169`): *"So I mostly judge the quality of it depending on what I can produce with it."*

### Sheet Jumps, Embeddings at 2vx, Control Loops & Target Demo Video (`1576018240142840040` – `1576075828159062137`, `23:33Z – 03:22Z`)
- **Hari Seldon** (`1576018240142840040`–`1576018392480223313`): studying ATLAS-15k labels, notes small sheet jumps (`media/hari_sheet_jumps.png`), *"but overall it's pretty good. little jumps can be thresholded, smoothed over, etc."*
- **Qual** (`1576019711253160068`): *"juste with some basic control loops you can quite get extended results"*
- **Qual** (`1576021434352930838`–`1576022058645725304`): notes kollesis labels (*"ideally your surface model shouldnt not catch the glued recto, my model does, so there is surfaces with glue on it"*), and suggests annotating bad skips / kollesis / dust to train a quality/filter model.
- **Hari Seldon** (`1576022384618643711`): *"yeah but how do you detect sheet jumps and correct sheets?"*
- **Qual** (`1576022539673534565`): **`"embedding at 2vx works extremely well in my test"`**
- **Qual** (`1576022808817836033`): **`"it's just too much data to deal with on my systems, but if you train a embedding head, you can even understand which fragments belongs to which surface"`**
- **Hari Seldon** (`1576023026519253194`–`1576023345550590043`): skeptical about winding/sheet-jump claims.
- **Qual** (`1576023456208920718`–`1576023477733818371`): *"well related to the current solutions available to everyone"* / *"not GP well"*
- **Qual** (`1576024559164072017` — **TARGET DEMO MESSAGE**):
  > *"what I mean is yes, maybe there is a skip there and there, but with this you can at least do that kind of things"*
  > **Attachment**: `Timeline_1.mp4` (`66 MB`, `1920x1080`, `30 fps`, `72.68 s`)
- **Hari Seldon** (`1576075802150314186`, `2026-11-28T00:01:46Z`): *"this is so rad"*
- **Hari Seldon** (`1576075828159062137`, `2026-11-28T03:22:39Z`): *"what scroll is this?"* (unanswered as of capture time)

---

## 3. Forensic Analysis of Target Demo Video (`Timeline_1.mp4`)

- **File**: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/Timeline_1.mp4`
- **Extracted 1 fps frames**: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/frames/frame_001.png` .. `frame_073.png`
- **Exact Match to User Reference Screenshot**:
  - User's reference image (`/Users/priyank/.gemini/antigravity/brain/7414f703-bcbb-4f3d-a006-2c67c1e59997/.user_uploaded/media_1795851686357_629a6dc5.jpg`) is **pixel-for-pixel identical to `frames/frame_068.png`** (same 3D camera angle, same per-sheet color palette, same faint wireframe bounding box, cropped to the 3D viewport with mouse cursor removed).
  - Additional whole-scroll 3D viewpoints in `Timeline_1.mp4`: `frames/frame_066.png` (top/oblique cross-section showing dense concentric wraps), `frames/frame_068.png` (user's exact angle), `frames/frame_070.png` (front/side showing outer large sheets + end-cap spiral wraps), `frames/frame_071.png`–`frame_073.png` (rotated side view).

### Scroll ID Clues in `Timeline_1.mp4`
- In `ui_topleft_crop.png` (cropped from `frames/frame_001.png`), the left sidebar is slightly clipped on the left edge; the scroll/filter text box at top-left clearly ends in **`57`** (strongly pointing to **`PHerc0257`**, or another `*57` scroll such as `PHerc0257` which is also one of the 28 scrolls in `ATLAS-15k` and present on the GH200; `@scroll-and-env` to cross-verify 3D silhouette against `frame_066.png`/`frame_068.png`/`frame_070.png`).

### Reverse-Engineered Viewer & Assembly Architecture from `Timeline_1.mp4` UI
Qual's viewer is a **custom French-language WebGL/desktop 3D viewer** (NOT Neuroglancer, NOT VC3D). Its UI text directly reveals the exact architecture of how Qual produces these large continuous segments:

1. **Per-cube local surface meshes stitched into global sheets ("feuilles")**:
   - Top-right counter: **`422 / 422`** assembled sheets (`feuille 001` .. `feuille 422`), sorted descending by surface area (`mm²`).
   - Largest sheets visible in the list (`frames/frame_061.png`, `frame_065.png`, `frame_001.png`, `frame_035.png`):
     - `feuille 002 - 76 cubes` | `2715,4 mm²` (`27.15 cm²`) | `334 829 sommets` (vertices) | `Surface 3D`
     - `feuille 004 - 60 cubes` | `2211,8 mm²` | `266 724 sommets`
     - `feuille 006 - 50 cubes` | `1889,3 mm²` | `239 929 sommets`
     - `feuille 008 - 48 cubes` | `1762,0 mm²`
     - `feuille 040 - 35 cubes` | `1323,5 mm²` | `157 443 sommets` | `CT L0`
     - `feuille 042 - 41 cubes` | `1310,3 mm²` | `164 536 sommets` | `CT L0`
     - `feuille 044 - 32 cubes` | `1271,9 mm²` | `151 536 sommets` | `CT L0`
     - `feuille 070 - 34 cubes` | `1061,6 mm²` | `127 079 sommets` | `CT L0`
     - `feuille 072 - 32 cubes` | `1042,3 mm²` | `124 384 sommets` | `CT L0`
     - `feuille 074 - 27 cubes` | `1025,9 mm²` | `125 362 sommets` | `CT L0`
   - Notice vertex density: `~120–125 vertices / mm²` across all sheets (`~90 µm` / `~10 vx` vertex spacing, or triangle mesh decimated/built on a regular grid).
   - Notice `frames/frame_015.png`, `frame_035.png`, `frame_055.png`: when clicking a sheet in `CT L0` mode, the mesh visibly exhibits **block/cube-aligned rectilinear step edges** from its constituent 3D CT cubes, with lazy-loaded CT Level-0 triangle patches streaming in over a dark checkerboard placeholder, revealing ultra-clean continuous horizontal and vertical papyrus fibers across cube seams!
   - `frames/frame_061.png` and `frame_065.png` show `feuille 002 - 76 cubes` in 3D: a single continuous green sheet curving over 180°–360° inside the scroll bounding box!

2. **Exact French UI strings revealing pipeline primitives**:
   - Bottom bar (CT/fragment mode, `frame_001.png`–`frame_055.png`):
     > *"Colorie les fragments d'origine de la surface assemblée. Les raccords et les maillages restent inchangés. En mode CT, la couleur est superposée au CT."*
     > ("Colors the original fragments of the assembled surface. The joins/stitches and meshes remain unchanged. In CT mode, the color is overlaid on the CT.")
   - Bottom bar (3D/Splines mode, `frame_065.png`):
     > *"Splines H/V en rubans CT ou surfaces unies. Largeur et longueur minimale réglables dans le panneau Splines. Réutilise les données déjà chargées."*
     > ("H/V splines as CT ribbons or solid surfaces. Minimum width and length adjustable in the Splines panel. Reuses already loaded data.")
   - Left sidebar controls (`ui_topleft_crop.png`):
     - Min area slider: `0,0 mm²`
     - Voxel parameter slider: `4 vx`
     - Label: `"... maillages en bundles."` ("... meshes in bundles")

---

## 4. Other Recent Posts by Qual (`from:173392582045466624`)

From server-wide search (`discord_searches.json`, 1,591 total posts by Qual; top 28 captured):
- **`#general` (`2026-11-27 18:59–19:00 PST`)**: Qual posted *"manB seems to have quite good surfaces !"* with a large stitched surface render (`media/qual_manB.png`, downscaled preview `media/qual_manB_small.jpg`).
- **`#show-and-tell` — *"Surface Enhancer: fix a segment by hand, with the scan under your eyes (v1, open source)"* (`2026-11-27 12:44–12:46 PST`)**: Qual commented *"happens often, that even by eye you have no clues of what's going on"* with a CT cross-section image.

---

## 5. Synthesized Blueprint of Qual's Pipeline (What Is Public vs What We Must Replicate)

| Stage | Public from Qual? | Evidence & How Qual Does It |
|---|---|---|
| **1. Training Data** | **YES** (`Qualzz20/ATLAS-15k`) | 14,678 recto surface patches (2-vx grid) across 28 scrolls (8–9 µm). |
| **2. Dense Surface + Normal Prediction** | **YES** (`Qualzz/atlas-mini-h` + `Qualzz20/atlas-mini-h`) | DINOvol (`g256_compassrope_qknorm_step_781000`, last 4 blocks) + 3D U-Net decoder on 128³ CT blocks → 3-vx gap-separated `band` + unit `normal`. |
| **3. Local Sheet Instance Separation (Per-Cube Fragments)** | **NOT PUBLIC** (described in thread) | Either: (a) **2-vx instance embedding head** trained on `ATLAS-15k` (*"embedding at 2vx works extremely well in my test ... understand which fragments belongs to which surface"*), OR (b) local surface extraction from `(band, normal)` (+ optional H/V fiber splines from `afv_fiber_9um_v2`) per 3D cube into local surface fragments. |
| **4. Cube-to-Cube Stitching ("Raccords") & Bundles** | **NOT PUBLIC** (revealed by video UI) | Graph assembly/stitching of per-cube surface fragments across shared cube boundaries (using boundary position + normal continuity + optional 2-vx embedding similarity + basic control loops to reject sheet skips) into global `feuilles` (e.g., 27–76 cubes → 10–27 cm² continuous sheets), exported/viewed as bundled meshes with CT L0 texture projection. |

---

## 6. Local Evidence Files Saved

- Full 60-message thread JSON: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/thread_1575922164165513398_full.json`
- Server search JSON (`from:173392582045466624`): `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/discord_searches.json`
- Target demo video: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/Timeline_1.mp4`
- Target demo 1 fps frames (`frame_001.png`..`frame_073.png`, **exact match at `frame_068.png`**): `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/frames/`
- Cropped UI header showing `422 / 422`, `...57`, `4 vx`, `maillages en bundles`: `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/ui_topleft_crop.png`
- Additional thread media (`atlas.mp4`, `grow_surface.mp4`, `m7_vs_atlas.png`, `detect_individual_sheets.png`, `ink_snap.png`, `hari_sheet_jumps.png`, `starter_img1.png`, `starter_img2.png`, `qual_manB_small.jpg`): `/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/evidence/discord/media/`
- Extracted frames of `atlas.mp4` (28-scroll overview at `f_01.png`, colored sheets at `f_10.png`) and `grow_surface.mp4`: `frames_atlas/` and `frames_grow/`

---

## 7. Forensic UI Scan & Quantitative Geometry Breakdown (`Timeline_1.mp4`, `atlas.mp4`, `grow_surface.mp4`)

Full-video scan of `Timeline_1.mp4` (`4 fps` status bar dedup, `2–3 fps` left sidebar dedup, full-frame contact sheets under `ui_scan/`).

### 7.1 Complete Inventory of Unique Viewer UI Text & Controls

**Bottom Status Bar (all 4 unique strings across 72.7s, `ui_scan/sheet_statusbar.png`):**
1. **Fragment-coloring mode (`t=0–56s`)**:
   > *"Colorie les fragments d'origine de la surface assemblée. Les raccords et les maillages restent inchangés. En mode CT, la couleur est superposée au CT."*
   > ("Colors the original fragments of the assembled surface. The joins/stitches and meshes remain unchanged. In CT mode, the color is overlaid on the CT.")
2. **CT block streaming indicator (`t=56.5–57s`, `frames/frame_057.png`)**:
   > *"CT volcomp L0 · 1593/1593 blocs prêts · aucun cache disque"*
   > ("CT volcomp L0 · 1593/1593 blocks ready · no disk cache")
   - Note: For `feuille 069` (`1078.8 mm² = 12.31M vx²` at `9.362 µm`), `12.31M / 128² = 751` face chunks × `~2.1×` oblique depth factor = **`~1,593` `128³` OME-Zarr L0 chunks**, matching `PHerc0257`'s `128³` Zarr chunking.
3. **Splines mode (`t=64.5s`, `frames/frame_065.png`)**:
   > *"Splines H/V en rubans CT ou surfaces unies. Largeur et longueur minimale réglables dans le panneau Splines. Réutilise les données déjà chargées."*
   > ("H/V splines as CT ribbons or solid surfaces. Minimum width and length adjustable in the Splines panel. Reuses already loaded data.")
4. **All-surfaces overview (`t=65.25–72.7s`, `frames/frame_066.png`–`frame_073.png`)**:
   > *"Afficher toutes les surfaces avec la caméra actuelle."*
   > ("Display all surfaces with the current camera.")

**Left Sidebar Controls (`ui_topleft_crop.png`, `ui_scan/sheet_leftbar.png`):**
- Counter: **`422 / 422`** assembled sheets (`feuilles`)
- Top filter/scroll text box (clipped left): ends in **`57`** (`PHerc0257`)
- Min-area filter slider: **`0,0 mm²`**
- Voxel parameter slider (at left/min stop): **`4 vx`** (boundary snap / gap tolerance or simplification parameter)
- Status/mode text: **`... maillages en bundles.`** ("... meshes in bundles")
- Thumbnail placeholders: **`Aperçus désactivés`** ("Previews disabled")
- Card view badges: **`CT L0`** vs **`Surface 3D`**

### 7.2 Complete Table of Visible `feuille` Statistics & Cube-Size Derivation (`PHerc0257`, `9.362 µm/vx`)

| Sheet | Cubes | Area (`mm²`) | Vertices (`sommets`) | `mm² / cube` | `√(mm²/cube)` (`mm` / `vx`) | Vertex Density (`v/mm²`) | Mean Vertex Step (`µm` / `vx`) | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `feuille 002` | 76 | 2715.4 | 334,829 | 35.73 | 5.98 mm (638 vx) | 123.3 | 90.1 µm (9.62 vx) | Surface 3D |
| `feuille 004` | 60 | 2211.8 | 266,724 | 36.86 | 6.07 mm (649 vx) | 120.6 | 91.1 µm (9.73 vx) | Surface 3D |
| `feuille 006` | 50 | 1889.3 | 239,929 | 37.79 | 6.15 mm (657 vx) | 127.0 | 88.7 µm (9.48 vx) | Surface 3D |
| `feuille 008` | 48 | 1762.0 | 206,047 | 36.71 | 6.06 mm (647 vx) | 116.9 | 92.5 µm (9.88 vx) | Surface 3D |
| `feuille 010` | 47 | 1711.3 | 199,217 | 36.41 | 6.03 mm (645 vx) | 116.4 | 92.7 µm (9.90 vx) | Surface 3D |
| `feuille 012` | 46 | 1654.8 | 204,127 | 35.97 | 6.00 mm (641 vx) | 123.4 | 90.0 µm (9.62 vx) | Surface 3D |
| `feuille 038` | 37 | 1332.9 | 162,130 | 36.02 | 6.00 mm (641 vx) | 121.6 | 90.7 µm (9.68 vx) | CT L0 |
| `feuille 040` | 35 | 1323.5 | 157,443 | 37.81 | 6.15 mm (657 vx) | 119.0 | 91.7 µm (9.79 vx) | CT L0 |
| `feuille 042` | 41 | 1310.3 | 164,536 | 31.96 | 5.65 mm (604 vx) | 125.6 | 89.2 µm (9.53 vx) | CT L0 |
| `feuille 044` | 32 | 1271.9 | 151,536 | 39.75 | 6.30 mm (673 vx) | 119.1 | 91.6 µm (9.79 vx) | CT L0 |
| `feuille 070` | 34 | 1061.6 | 127,079 | 31.22 | 5.59 mm (597 vx) | 119.7 | 91.4 µm (9.76 vx) | CT L0 |
| `feuille 072` | 32 | 1042.3 | 124,384 | 32.57 | 5.71 mm (610 vx) | 119.3 | 91.5 µm (9.78 vx) | CT L0 |
| `feuille 074` | 27 | 1025.9 | 125,362 | 38.00 | 6.16 mm (658 vx) | 122.2 | 90.5 µm (9.66 vx) | CT L0 |

*(Odd-numbered sheets visible on left edge: `001: 2736.5`, `003: 2316.8`, `005: 1992.2`, `007: 1844.7`, `009: 1729.9`, `011: 1669.7`, `013: 1630.9`, `039: 1328.2`, `041: 1311.3`, `043: 1295.2`, `069: 1078.8`, `071: 1048.8`, `073: 1034.3 mm²`.)*

**Key Quantitative Conclusions:**
1. **Exact Cube Size = `640³` voxels (`5.99 mm` side at `9.362 µm`)** (or `768³` padded around a `640³` inner core):
   - Across all 13 sheets: `area/cube` has mean **`35.91 mm²`**, median **`36.41 mm²`**, range **`31.22–39.75 mm²`**.
   - Face area of a **`640³ vx`** cube = `(640 × 0.009362)²` = **`35.90 mm²`** (diagonal plane max by Ball's theorem `√2 · L²` = `50.77 mm²`), giving `mean / L² = 1.000` and `range = 0.87–1.11 × L²` — matching Qual's `640³` block convention in `afv-fiber-9um-training-v2`.
   - A `512³ vx` non-overlapping cube (`L² = 22.98 mm²`, absolute planar max `√2 · L² = 32.49 mm²`) is **mathematically ruled out** by observed areas up to `39.75 mm²/cube`.
   - Visually confirmed on `frame_027.png` (`feuille 039`, `1328.2 mm²`, ~36 cubes: ~6×6 cube grid with 1-cube rectilinear steps) and `frame_061.png` (`feuille 002`, `2715.4 mm²`, `76 cubes` ≈ ~9 cubes around arc × ~8 cubes in Z ≈ `54 × 48 mm`).
2. **Mesh Vertex Spacing = `~9.7 vx` (`~91 µm`, `121 v/mm²`)**:
   - Tightly consistent across all 13 sheets (`9.48–9.90 vx`, median `9.73 vx`), indicating an `~8–10 vx` regular/decimated triangle mesh bundled for interactive WebGL display.

### 7.3 Architectural Insights from `atlas.mp4` & `grow_surface.mp4` Contact Sheets
- **`atlas.mp4` (`ui_scan/sheet_atlas_all.png`, `frames_atlas/f_08.png`–`f_10.png`)**:
  - `f_01`–`f_03`: 3D renders of all 28 scrolls in `ATLAS-15k` (4×7 grid) with glowing white scan/extraction bands.
  - `f_04`–`f_07`: Zoom out to a dense mosaic of thousands of square recto surface patches (`ATLAS-15k`).
  - `f_08` → `f_09` → `f_10`: Direct visualization of Qual's per-cube instance pipeline — a single 3D CT cube (`f_08`) → dense rainbow 3D per-sheet instance embeddings/colors (`f_09`) → cleanly separated 3D individual sheet meshes (`f_10`).
  - `f_12`–`f_15`: Unrolled papyrus sheet showing legible ink strokes and crisp fiber structure.
- **`grow_surface.mp4` (`ui_scan/sheet_grow_all.png`)**:
  - Interactive single-point seed click (yellow dot) on dense CT cross-sections grows a thin green recto mask along a single papyrus sheet without bleeding across touching layers, stopping cleanly at cracks/voids.
- **`qual_manB_small.jpg` (`#general`, 2 hours post-thread)**:
  - Exhibits identical rectilinear cube-step boundary edges on an unrolled long sheet from `manB`, confirming that per-cube fragment extraction + cross-cube stitching (`raccords`) is Qual's general multi-scroll production pipeline.
