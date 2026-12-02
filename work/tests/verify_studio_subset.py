#!/usr/bin/env python3
"""Independent Studio Ink Parity & Visual Contact-Sheet Gate (`verify_studio_subset.py`).

Compares candidate Studio Ink outputs against the locked 30-sheet diverse subset
of PHerc0211 (Host A) or PHerc1545 (Host B) in `locked_verification_baselines.json`.

Also supports generating a visual 4x5 contact sheet of the top-20 sheets under
`text_clarity_score` (or any sort key) so `@verifier` can inspect actual Greek
text legibility directly via `read_file`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

BASELINES_PATH = Path(__file__).resolve().parent / "locked_verification_baselines.json"


def _load_subset(scroll: str) -> Dict[str, Any]:
    data = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    subsets = data["studio_locked_subsets"]
    if scroll not in subsets:
        raise ValueError(f"Unknown scroll {scroll!r}; expected one of {list(subsets.keys())}")
    return subsets[scroll]


def compare_studio_subset(
    scroll: str,
    opt_studio_dir: Path,
    ref_studio_dir: Optional[Path] = None,
    mode: str = "strict",
    check_pixels: bool = True,
) -> Dict[str, Any]:
    sub = _load_subset(scroll)
    ref_dir = ref_studio_dir or Path(sub["ref_studio_dir"])
    strict = mode == "strict"
    max_pct = 0.1 if strict else 1.0

    ref_idx = json.loads((ref_dir / "studio_index.json").read_text(encoding="utf-8"))["feuilles"]
    opt_idx = json.loads((opt_studio_dir / "studio_index.json").read_text(encoding="utf-8"))["feuilles"]

    sheets = sub["sheets"]
    missing = [s["name"] for s in sheets if s["name"] not in opt_idx]
    if missing:
        return {"pass": False, "error": f"Missing {len(missing)} locked sheets in opt_studio_dir", "missing": missing}

    ref_ink05 = 0.0
    opt_ink05 = 0.0
    ref_ink03 = 0.0
    opt_ink03 = 0.0
    sign_matches = 0
    bucket_totals: Dict[str, Dict[str, float]] = {}
    per_sheet: List[Dict[str, Any]] = []

    max_ct_diff = 0
    max_st_diff = 0
    max_bin_diff = 0
    st_diff_px = 0
    st_tot_px = 0

    for s in sheets:
        nm = s["name"]
        bkt = s["bucket"]
        ri, oi = ref_idx[nm], opt_idx[nm]
        r05, o05 = float(ri["ink_area_mm2_gt05"]), float(oi["ink_area_mm2_gt05"])
        r03, o03 = float(ri["ink_area_mm2_gt03"]), float(oi["ink_area_mm2_gt03"])
        ref_ink05 += r05
        opt_ink05 += o05
        ref_ink03 += r03
        opt_ink03 += o03
        if int(ri.get("best_sign", 0)) == int(oi.get("best_sign", 0)):
            sign_matches += 1

        bt = bucket_totals.setdefault(bkt, {"ref05": 0.0, "opt05": 0.0})
        bt["ref05"] += r05
        bt["opt05"] += o05

        s_diff_pct = 100.0 * abs(o05 - r05) / max(r05, 1e-6)
        per_sheet.append({
            "name": nm,
            "bucket": bkt,
            "ref_ink05": round(r05, 3),
            "opt_ink05": round(o05, 3),
            "diff_pct": round(s_diff_pct, 4),
            "ref_sign": ri.get("best_sign"),
            "opt_sign": oi.get("best_sign"),
        })

        if check_pixels:
            for suffix, kind in (("_ct.png", "ct"), ("_studio.png", "st")):
                rp, op = ref_dir / f"{nm}{suffix}", opt_studio_dir / f"{nm}{suffix}"
                if rp.exists() and op.exists():
                    ra = np.asarray(Image.open(rp))
                    oa = np.asarray(Image.open(op))
                    if ra.shape == oa.shape:
                        d = np.abs(ra.astype(np.int16) - oa.astype(np.int16))
                        if kind == "ct":
                            max_ct_diff = max(max_ct_diff, int(d.max()))
                        else:
                            max_st_diff = max(max_st_diff, int(d.max()))
                            st_diff_px += int(np.count_nonzero(d > 1))
                            st_tot_px += int(d.size)
            for suffix in ("_vertex_studio.bin", "_vertex_ct.bin"):
                rp, op = ref_dir / f"{nm}{suffix}", opt_studio_dir / f"{nm}{suffix}"
                if rp.exists() and op.exists():
                    ra = np.frombuffer(rp.read_bytes(), dtype=np.uint8)
                    oa = np.frombuffer(op.read_bytes(), dtype=np.uint8)
                    if ra.shape == oa.shape:
                        max_bin_diff = max(max_bin_diff, int(np.max(np.abs(ra.astype(np.int16) - oa.astype(np.int16)))))

    ink05_abs_diff_pct = 100.0 * abs(opt_ink05 - ref_ink05) / max(ref_ink05, 1e-6)
    ink05_deg_pct = 100.0 * max(0.0, ref_ink05 - opt_ink05) / max(ref_ink05, 1e-6)
    ink03_abs_diff_pct = 100.0 * abs(opt_ink03 - ref_ink03) / max(ref_ink03, 1e-6)
    ink03_deg_pct = 100.0 * max(0.0, ref_ink03 - opt_ink03) / max(ref_ink03, 1e-6)

    bucket_report = {}
    for bkt, vals in bucket_totals.items():
        bd = 100.0 * (vals["opt05"] - vals["ref05"]) / max(vals["ref05"], 1e-6)
        bucket_report[bkt] = {"ref05": round(vals["ref05"], 2), "opt05": round(vals["opt05"], 2), "delta_pct": round(bd, 4)}

    per_sheet.sort(key=lambda r: r["diff_pct"], reverse=True)
    if strict:
        passed = (ink05_abs_diff_pct <= max_pct) and (ink03_abs_diff_pct <= max_pct) and (max_ct_diff <= 1)
    else:
        passed = (ink05_deg_pct <= max_pct) and (ink03_deg_pct <= max_pct) and (ink05_abs_diff_pct <= 1.5)

    return {
        "pass": passed,
        "scroll": scroll,
        "mode": mode,
        "n_sheets": len(sheets),
        "ref_ink05_mm2": round(ref_ink05, 3),
        "opt_ink05_mm2": round(opt_ink05, 3),
        "ink05_abs_diff_pct": round(ink05_abs_diff_pct, 5),
        "ink05_deg_pct": round(ink05_deg_pct, 5),
        "ink03_abs_diff_pct": round(ink03_abs_diff_pct, 5),
        "ink03_deg_pct": round(ink03_deg_pct, 5),
        "sign_match": f"{sign_matches}/{len(sheets)}",
        "max_ct_png_diff_u8": max_ct_diff,
        "max_studio_png_diff_u8": max_st_diff,
        "studio_px_diff_gt1_pct": round(100.0 * st_diff_px / max(st_tot_px, 1), 5),
        "max_vertex_bin_diff_u8": max_bin_diff,
        "buckets": bucket_report,
        "top5_worst_sheets": per_sheet[:5],
    }


def make_contact_sheet(
    studio_dir: Path,
    out_png: Path,
    sort_key: str = "text_clarity_score",
    top_n: int = 20,
    cols: int = 5,
    cell_w: int = 360,
    cell_h: int = 360,
    reverse: bool = True,
) -> Path:
    idx = json.loads((studio_dir / "studio_index.json").read_text(encoding="utf-8"))["feuilles"]
    items = sorted(idx.items(), key=lambda kv: float(kv[1].get(sort_key, 0.0)), reverse=reverse)[:top_n]
    rows = (len(items) + cols - 1) // cols
    hdr_h = 34
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + hdr_h)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for i, (nm, info) in enumerate(items):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * (cell_h + hdr_h)
        st_p = studio_dir / info.get("studio_png", f"{nm}_studio.png")
        if st_p.exists():
            im = Image.open(st_p).convert("RGB")
            im.thumbnail((cell_w - 8, cell_h - 8))
            ox = x0 + (cell_w - im.width) // 2
            oy = y0 + hdr_h + (cell_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        score_v = float(info.get(sort_key, 0.0))
        ink_v = float(info.get("ink_area_mm2_gt05", 0.0))
        lbl = f"#{i+1} {nm} | {sort_key[:7]}={score_v:.2f} ink={ink_v:.0f}"
        draw.text((x0 + 6, y0 + 8), lbl, fill=(240, 240, 245))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scroll", choices=("PHerc0211", "PHerc1545"), default="PHerc1545")
    ap.add_argument("--opt-studio-dir", type=Path, default=None)
    ap.add_argument("--ref-studio-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=("strict", "max1pct"), default="strict")
    ap.add_argument("--no-pixels", action="store_true")
    ap.add_argument("--print-subset-names", action="store_true", help="Print comma-separated 30 locked sheet names")
    ap.add_argument("--contact-sheet-out", type=Path, default=None, help="Render top-20 visual contact sheet PNG")
    ap.add_argument("--sort-key", default="text_clarity_score")
    ap.add_argument("--bottom", action="store_true", help="Sort ascending (for bottom-20 inspection)")
    args = ap.parse_args(argv)

    if args.print_subset_names:
        sub = _load_subset(args.scroll)
        print(",".join(s["name"] for s in sub["sheets"]))
        return 0

    if args.contact_sheet_out is not None:
        sdir = args.opt_studio_dir or Path(_load_subset(args.scroll)["ref_studio_dir"])
        p = make_contact_sheet(sdir, args.contact_sheet_out, sort_key=args.sort_key, reverse=(not args.bottom))
        print(f"Saved visual contact sheet: {p}")
        return 0

    if args.opt_studio_dir is None:
        print("[ERROR] Specify --opt-studio-dir, --print-subset-names, or --contact-sheet-out", file=sys.stderr)
        return 2

    res = compare_studio_subset(
        scroll=args.scroll,
        opt_studio_dir=args.opt_studio_dir,
        ref_studio_dir=args.ref_studio_dir,
        mode=args.mode,
        check_pixels=(not args.no_pixels),
    )
    print(json.dumps(res, indent=2))
    print(f"[verify_studio_subset] OVERALL: {'PASS' if res.get('pass') else 'FAIL'}")
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
