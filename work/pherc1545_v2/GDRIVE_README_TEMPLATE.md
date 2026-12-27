# PHerc1545 Baseline v2 — Lossless Segments & Studio Ink Archive

Full-height, full-width continuous segmentation and Studio Ink inference for **PHerc1545** (`20250821151648-9.362um-1.2m-113keV-masked.zarr`, `20961 × 7506 × 7506`, `9.362 µm`), produced with **`SurfaceModel-v2-1545`** + **Stage 2 v3.3** (`--micro-crack-bridge`, `--v33-stitch --rescue-embed-dist 0.70`, `--v32-remesh`, `--tta mirror_x --tta-z-min 15360`) and **`first_letters_inference`** Studio Ink (`sign_mode=both`).

## Headline Metrics
- **Exported Sheets (`feuilles`):** `{{TOTAL_SHEETS}}` (`100%` `verify_tifxyz` PASS, `0` OOB)
- **Total Reconstructed Papyrus Area:** `{{TOTAL_AREA_CM2}} cm²` (`mesh/frag` purity: `{{PURITY_RATIO}}`)
- **Studio Ink Scored:** `{{STUDIO_SCORED}} / {{TOTAL_SHEETS}}` (`100%`)
- **Total Detected Ink (`p > 0.5`):** `{{TOTAL_INK_CM2}} cm²` (`{{INK_DENSITY_PCT}}%` area-weighted density)

---

## Archive Contents & Disk Footprint

| File | Compressed Size | Uncompressed Size | Contents |
|---|---:|---:|---|
| `pherc1545_v2_tifxyz_fullres.tar.zst` | `{{TIFXYZ_ZST_SIZE}}` | `{{TIFXYZ_RAW_SIZE}}` | 100% lossless full-resolution `export/tifxyz/` (all `{{TOTAL_SHEETS}}` VC3D `.tifxyz` surface grids: `x.tif`, `y.tif`, `z.tif`, `mask.tif`, `meta.json`), `export/export_manifest.json`, `export/verify_tifxyz.json`, `export/renders/`, `pherc1545_v2_summary.json`, `stage_timings.json` |
| `pherc1545_v2_studio_ink_assets.tar.zst` | `{{STUDIO_ZST_SIZE}}` | `{{STUDIO_RAW_SIZE}}` | Full Studio Ink inference outputs `export/studio/` (all `{{TOTAL_SHEETS}}` `*_ct.png`, `*_studio.png`, `*_vertex_ct.bin`, `*_vertex_studio.bin`, `studio_index.json`) + `export/studio/thumbs/` (all `{{THUMBS_COUNT}}` pre-baked WebP thumbnails for `:8911`) |
| `SHA256SUMS.txt` | `<1 KB` | `<1 KB` | SHA-256 integrity checksums for both archives |
| `rehydrate_pherc1545_v2.py` | `~14 KB` | `~14 KB` | Zero-dependency Python script to verify, extract, and optionally re-inflate `.obj`/`.ply` meshes |

*(Note: Derived ASCII/binary `.obj`/`.ply` meshes are omitted from the archive to save ~15+ GB because they are 100% losslessly deterministic from `export/tifxyz/` via `--rebuild-meshes`.)*

---

## 1-Command Rehydration

### Prerequisites
- `zstd` (`brew install zstd` on macOS or `sudo apt install zstd` on Ubuntu) — or `pip install zstandard`
- Python 3.9+ (plus `pip install numpy tifffile pillow` only if running `--rebuild-meshes` or `--rebuild-thumbs`)

### 1. Verify Checksums & Extract (Instant Dashboard-Ready Layout)
```bash
python3 rehydrate_pherc1545_v2.py \
  --bundle-dir . \
  --out-dir ./runs/pherc1545_v2
```
This verifies `SHA256SUMS.txt` and restores the exact directory tree:
```text
runs/pherc1545_v2/
├── pherc1545_v2_summary.json
├── stage_timings.json
└── export/
    ├── export_manifest.json
    ├── verify_tifxyz.json
    ├── renders/
    ├── tifxyz/feuille_0001..feuille_2400/
    └── studio/
        ├── studio_index.json
        ├── feuille_*_{ct,studio}.png
        ├── feuille_*_vertex_{ct,studio}.bin
        └── thumbs/feuille_*_{overlay,ct,ink}.webp
```

### 2. Optional: Re-Inflate Full-Resolution `.obj` & `.ply` Meshes (Blender / MeshLab / VC3D)
Regenerates every per-sheet `export/meshes/feuille_*.obj` plus multi-sheet colored `export/bundled_feuilles.{obj,mtl}` and binary `export/bundled_feuilles.ply` directly from lossless `export/tifxyz/`:
```bash
python3 rehydrate_pherc1545_v2.py \
  --bundle-dir . \
  --out-dir ./runs/pherc1545_v2 \
  --rebuild-meshes --workers 16
```
*(Add `--skip-extract` if already extracted; add `--no-single-objs` to build only the bundled `.obj`/`.ply`.)*

---

## Viewing in the Interactive Dashboards (`:8910` & `:8911`)

Once extracted under `<runs_dir>/pherc1545_v2/`:

- **Ultra-Fast 2D Pre-Baked Ink Gallery (`http://localhost:8911`):**
  ```bash
  python dashboard/fast_gallery_server.py --host 127.0.0.1 --port 8911 --runs-dir ./runs
  ```
- **Full 3D WebGL + 2D Studio Ink Dashboard (`http://localhost:8910`):**
  ```bash
  python dashboard/dashboard_server.py --host 127.0.0.1 --port 8910 --runs-dir ./runs --prewarm
  ```
Both dashboards link to each other directly from the top bar (`⚡ Fast Ink Gallery (:8911)` ↔ `🧊 Full 3D Dashboard (:8910)`).

---

## SHA-256 Checksums
```text
{{SHA256SUMS_BLOCK}}
```
