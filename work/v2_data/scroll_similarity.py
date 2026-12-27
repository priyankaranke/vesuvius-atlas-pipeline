#!/usr/bin/env python3
"""Compute quantitative PHerc0211 CT/texture/tight-wrap similarity index across all 28 ATLAS-15k scrolls.

Reads (read-only):
  - datasets/ATLAS-15k-meta/data/*.parquet (all 28 scrolls, patch counts, voxel_um, tile density)
  - datasets/surface_model_windows/{train,val_pherc0211,val_pherc0257,val_pherc0358}/*.npz (CT & GT stats)
  - ~/m7-ink-dataset-20261117/train/*/sheet_stats.json (optional M7 Otsu/thickness/gap stats)

Outputs:
  - scroll_similarity.json (per-scroll features, PHerc0211 similarity score, and ready-to-use data-mix weights)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

KNOWN_HIGH_INK_SCROLLS = {
    "PHerc0211",
    "PHerc0139",
    "PHerc0814",
    "PHerc0009B",
    "PHerc0343",
    "PHerc0800",
    "PHerc0257",
    "PHerc1218",
    "PHerc1203",
    "PHerc0846A",
    "PHerc0846B",
}


def _window_stats(path_str: str) -> Optional[Tuple[str, dict]]:
    try:
        with np.load(path_str, allow_pickle=False) as d:
            scroll = str(d["scroll"])
            if "ct" in d:
                ct = d["ct"]
            else:
                ct = d["ct_src"][48:176, 48:176, 48:176]
            code = d["code"]
            curv = d["curv"]
            num_sheets = int(d["num_sheets"])
            n_adj = int(len(d["adj_pairs"]))

            surf_mask = code == 1
            sep_mask = code == 2
            bg_mask = code == 3
            sup_surf = surf_mask | sep_mask

            if surf_mask.sum() < 100:
                return None

            ct_f = ct.astype(np.float32)
            s_vals = ct_f[surf_mask]
            surf_med = float(np.median(s_vals))
            surf_iqr = float(np.percentile(s_vals, 75) - np.percentile(s_vals, 25))
            if bg_mask.sum() >= 50:
                bg_med = float(np.median(ct_f[bg_mask]))
            else:
                nz = ct_f[ct > 0]
                bg_med = float(np.percentile(nz, 15)) if nz.size else 0.0

            cnr = (surf_med - bg_med) / max(surf_iqr, 5.0)

            # High-frequency fiber/edge texture: mean |grad| on 2x-strided core around surface
            gx = np.abs(ct_f[:, :, 1:] - ct_f[:, :, :-1])
            gy = np.abs(ct_f[:, 1:, :] - ct_f[:, :-1, :])
            gz = np.abs(ct_f[1:, :, :] - ct_f[:-1, :, :])
            m_sub = sup_surf[:-1, :-1, :-1]
            grad_mag = np.sqrt(
                gx[:-1, :-1, :] ** 2 + gy[:-1, :, :-1] ** 2 + gz[:, :-1, :-1] ** 2
            )
            grad_surf = float(np.median(grad_mag[m_sub])) if m_sub.any() else 0.0

            # Tight-wrap indicator: fraction of supervised surface voxels in code==2 (between-sheets)
            sep_frac = float(sep_mask.sum() / max(int(sup_surf.sum()), 1))
            curv_p90 = float(np.percentile(curv[sup_surf], 90)) / 255.0 if sup_surf.any() else 0.0
            dark_frac = float((ct < 50).mean())
            ct_p50 = float(np.median(ct_f))
            ct_p90 = float(np.percentile(ct_f, 90))

            return (
                scroll,
                {
                    "surf_med": surf_med,
                    "surf_iqr": surf_iqr,
                    "bg_med": bg_med,
                    "cnr": cnr,
                    "grad_surf": grad_surf,
                    "sep_frac": sep_frac,
                    "curv_p90": curv_p90,
                    "dark_frac": dark_frac,
                    "ct_p50": ct_p50,
                    "ct_p90": ct_p90,
                    "num_sheets": float(num_sheets),
                    "n_adj": float(n_adj),
                },
            )
    except Exception:
        return None


def load_atlas_parquet_summary(atlas_dir: Path) -> Dict[str, dict]:
    import pyarrow.parquet as pq

    pdir = atlas_dir / "data" if (atlas_dir / "data").is_dir() else atlas_dir
    shards = sorted(pdir.glob("*.parquet"))
    by_scroll = defaultdict(list)
    for sp in shards:
        t = pq.read_table(
            sp, columns=["scroll", "scan", "voxel_um", "area_cm2", "box_min_xyz", "box_max_xyz"]
        )
        for r in t.to_pylist():
            by_scroll[r["scroll"]].append(r)

    out: Dict[str, dict] = {}
    for sc, rows in sorted(by_scroll.items()):
        tiles = defaultdict(int)
        for r in rows:
            b0, b1 = r["box_min_xyz"], r["box_max_xyz"]
            for bx in range(int(b0[0]) // 128, int(b1[0]) // 128 + 1):
                for by in range(int(b0[1]) // 128, int(b1[1]) // 128 + 1):
                    for bz in range(int(b0[2]) // 128, int(b1[2]) // 128 + 1):
                        tiles[(bx, by, bz)] += 1
        multi = sum(1 for v in tiles.values() if v >= 2)
        out[sc] = {
            "scroll": sc,
            "scan": rows[0]["scan"],
            "voxel_um": round(float(rows[0]["voxel_um"]), 3),
            "n_patches": len(rows),
            "area_cm2": round(float(sum(r["area_cm2"] for r in rows)), 2),
            "z_min": int(min(r["box_min_xyz"][2] for r in rows)),
            "z_max": int(max(r["box_max_xyz"][2] for r in rows)),
            "tiles_128": len(tiles),
            "multi_tiles_128": multi,
            "multi_tile_frac": round(multi / max(len(tiles), 1), 3),
        }
    return out


def load_m7_sheet_stats(m7_dir: Path) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if not m7_dir.is_dir():
        return out
    for p in sorted(m7_dir.glob("*/sheet_stats.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["scroll"]] = {
            "otsu": float(d["papyrus_threshold_otsu"]),
            "thk_p10": float(d["thickness_vox"]["p10"]),
            "thk_p50": float(d["thickness_vox"]["p50"]),
            "thk_p90": float(d["thickness_vox"]["p90"]),
            "gap_p10": float(d["gap_vox"]["p10"]),
            "gap_p50": float(d["gap_vox"]["p50"]),
            "gap_p90": float(d["gap_vox"]["p90"]),
            "m7_areas": int(d["areas"]),
            "m7_chunks": int(d["chunks"]),
            "m7_invalid_frac": round(float(d["invalid_frac"]), 4),
        }
    return out


def compute_similarity_index(
    atlas_dir: Path,
    windows_dir: Path,
    m7_train_dir: Path,
    *,
    max_per_scroll: int = 120,
    workers: int = 8,
    target_scroll: str = "PHerc0211",
) -> dict:
    t0 = time.perf_counter()
    atlas_meta = load_atlas_parquet_summary(atlas_dir)
    m7_stats = load_m7_sheet_stats(m7_train_dir)

    # Collect existing .npz windows per scroll across train and val_*
    by_scroll_paths: Dict[str, List[str]] = defaultdict(list)
    existing_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sub in sorted(windows_dir.iterdir()):
        if not sub.is_dir():
            continue
        for p in sorted(sub.glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            sc = p.stem.rsplit("_", 3)[0]
            by_scroll_paths[sc].append(str(p))
            existing_counts[sc][sub.name] += 1

    sample_paths: List[str] = []
    for sc, plist in sorted(by_scroll_paths.items()):
        if len(plist) <= max_per_scroll:
            sample_paths.extend(plist)
        else:
            idx = np.linspace(0, len(plist) - 1, max_per_scroll, dtype=int)
            sample_paths.extend(plist[int(i)] for i in idx)

    win_by_scroll: Dict[str, List[dict]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_window_stats, sample_paths, chunksize=8):
            if res is not None:
                sc, st = res
                win_by_scroll[sc].append(st)

    # Aggregate per-scroll metrics
    scrolls = sorted(atlas_meta.keys())
    records: Dict[str, dict] = {}
    for sc in scrolls:
        rec = dict(atlas_meta[sc])
        rec["existing_windows"] = dict(existing_counts.get(sc, {}))
        rec["known_high_ink"] = sc in KNOWN_HIGH_INK_SCROLLS
        if sc in m7_stats:
            rec["m7"] = m7_stats[sc]
        wlist = win_by_scroll.get(sc, [])
        rec["n_sampled_windows"] = len(wlist)
        if wlist:
            ct_agg = {}
            for k in wlist[0].keys():
                vals = [w[k] for w in wlist]
                ct_agg[k] = round(float(np.median(vals)), 4)
            ct_agg["num_sheets_mean"] = round(float(np.mean([w["num_sheets"] for w in wlist])), 3)
            ct_agg["n_adj_mean"] = round(float(np.mean([w["n_adj"] for w in wlist])), 3)
            rec["ct_gt"] = ct_agg
        records[sc] = rec

    # Build standardized feature vector matching PHerc0211:
    # (voxel_um, surf_med, cnr, grad_surf, sep_frac, curv_p90, dark_frac, otsu, thk_p50, gap_p50, gap_p90)
    feat_names = [
        ("voxel_um", 2.0),       # Exact 9.362um 113keV beamline match carries high weight
        ("surf_med", 1.2),       # Papyrus CT intensity
        ("cnr", 1.5),            # Papyrus-vs-void contrast/SNR
        ("grad_surf", 1.3),      # Fiber texture & edge gradient
        ("sep_frac", 1.8),       # Tight-wrap between-sheets fraction
        ("curv_p90", 1.0),       # Local bend curvature
        ("dark_frac", 0.8),      # Dark void pocket fraction
        ("otsu", 1.0),           # M7 Otsu threshold
        ("thk_p50", 1.2),        # Papyrus thickness (vx)
        ("gap_p50", 1.8),        # Median inter-wrap gap (tight-wrap spacing!)
        ("gap_p90", 1.2),        # 90th-pct inter-wrap gap
    ]

    def _get_feat(rec: dict, key: str) -> Optional[float]:
        if key == "voxel_um":
            return float(rec["voxel_um"])
        if key in ("otsu", "thk_p50", "gap_p50", "gap_p90"):
            m7 = rec.get("m7")
            return float(m7[key]) if m7 and key in m7 else None
        cg = rec.get("ct_gt")
        return float(cg[key]) if cg and key in cg else None

    # Compute mean/std per feature across available scrolls
    stats_mu: Dict[str, float] = {}
    stats_sd: Dict[str, float] = {}
    for k, _ in feat_names:
        vals = [v for sc in scrolls if (v := _get_feat(records[sc], k)) is not None]
        stats_mu[k] = float(np.mean(vals)) if vals else 0.0
        stats_sd[k] = max(float(np.std(vals)), 1e-4) if vals else 1.0

    tgt = records[target_scroll]
    ranked = []
    for sc in scrolls:
        rec = records[sc]
        d2 = 0.0
        wsum = 0.0
        diffs = {}
        for k, w in feat_names:
            va = _get_feat(rec, k)
            vb = _get_feat(tgt, k)
            if va is None or vb is None:
                continue
            z = (va - vb) / stats_sd[k]
            d2 += w * (z * z)
            wsum += w
            diffs[k] = round(float(z), 3)
        dist = math.sqrt(d2 / max(wsum, 1e-6))
        sim = math.exp(-0.75 * dist)
        rec["pherc0211_dist"] = round(dist, 4)
        rec["pherc0211_similarity"] = round(sim, 4)
        rec["feature_z_diffs"] = diffs
        ranked.append((sim, sc))

    ranked.sort(reverse=True)
    for rank_i, (_, sc) in enumerate(ranked, start=1):
        records[sc]["similarity_rank"] = rank_i

    # Recommended sampling multipliers for @surface-trainer & @fast-refit-eng
    mix_presets = {
        "v2_pherc0211_matched": {},
        "v2_high_ink_balanced": {},
    }
    for sc in scrolls:
        rec = records[sc]
        sim = rec["pherc0211_similarity"]
        is_ink = rec["known_high_ink"]
        if sc == target_scroll:
            w_match = 4.0
            w_ink = 4.0
        else:
            # Smoothly upweight PHerc0211 physical twins & 9.362um scrolls while preserving multi-scroll generalization
            w_match = round(0.4 + 2.0 * (sim ** 1.5) + (0.35 if is_ink else 0.0), 3)
            w_ink = round(0.5 + 1.2 * sim + (0.8 if is_ink else 0.0), 3)
        mix_presets["v2_pherc0211_matched"][sc] = w_match
        mix_presets["v2_high_ink_balanced"][sc] = w_ink

    return {
        "target_scroll": target_scroll,
        "computed_sec": round(time.perf_counter() - t0, 2),
        "n_scrolls": len(scrolls),
        "ranked_scrolls": [
            {
                "rank": records[sc]["similarity_rank"],
                "scroll": sc,
                "similarity": records[sc]["pherc0211_similarity"],
                "dist": records[sc]["pherc0211_dist"],
                "voxel_um": records[sc]["voxel_um"],
                "n_patches": records[sc]["n_patches"],
                "tiles_128": records[sc]["tiles_128"],
                "multi_tiles_128": records[sc]["multi_tiles_128"],
                "known_high_ink": records[sc]["known_high_ink"],
                "gap_p50": records[sc].get("m7", {}).get("gap_p50"),
                "thk_p50": records[sc].get("m7", {}).get("thk_p50"),
                "otsu": records[sc].get("m7", {}).get("otsu"),
                "cnr": records[sc].get("ct_gt", {}).get("cnr"),
                "sep_frac": records[sc].get("ct_gt", {}).get("sep_frac"),
                "grad_surf": records[sc].get("ct_gt", {}).get("grad_surf"),
                "weight_matched": mix_presets["v2_pherc0211_matched"][sc],
            }
            for _, sc in ranked
        ],
        "mix_presets": mix_presets,
        "scrolls": records,
    }


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/ATLAS-15k-meta"))
    p.add_argument("--windows-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets/surface_model_windows"))
    p.add_argument("--m7-train-dir", type=Path, default=Path("/home/ubuntu/m7-ink-dataset-20261117/train"))
    p.add_argument("--out", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/v2_data/scroll_similarity.json"))
    p.add_argument("--max-per-scroll", type=int, default=120)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    rep = compute_similarity_index(
        args.atlas_dir,
        args.windows_dir,
        args.m7_train_dir,
        max_per_scroll=args.max_per_scroll,
        workers=args.workers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"Computed PHerc0211 similarity index across {rep['n_scrolls']} scrolls in {rep['computed_sec']}s:")
    print(f"{'Rk':>2s} {'Scroll':11s} {'Sim':>5s} {'um':>5s} {'Ptc':>4s} {'Multi':>5s} {'Otsu':>5s} {'Thk':>4s} {'Gap':>4s} {'CNR':>5s} {'SepF':>5s} {'Grad':>5s} {'Ink':>3s} {'Wt':>5s}")
    for r in rep["ranked_scrolls"]:
        print(
            f"{r['rank']:2d} {r['scroll']:11s} {r['similarity']:5.3f} {r['voxel_um']:5.3f} "
            f"{r['n_patches']:4d} {r['multi_tiles_128']:5d} "
            f"{(r['otsu'] or 0):5.1f} {(r['thk_p50'] or 0):4.1f} {(r['gap_p50'] or 0):4.1f} "
            f"{(r['cnr'] or 0):5.2f} {(r['sep_frac'] or 0):5.3f} {(r['grad_surf'] or 0):5.1f} "
            f"{'Y' if r['known_high_ink'] else '.':>3s} {r['weight_matched']:5.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
