#!/usr/bin/env python3
"""Automated zero-leakage auditor for SurfaceModel-v2-1545 training sources vs val_pherc1545.

Verifies:
1. Raw overlap counts between `val_pherc1545` (+ spatial guard band) and every `v2_1545` source dir
   (`pherc1545_atlas_all685`, `surface_model_windows/train`, `atlas_twins_noholdout`, etc.).
2. `pherc1545_atlas_all685` itself has ZERO raw overlap with `val_pherc1545` (when `--strict-primary-clean`).
3. After `surface_model.train.filter_paths_against_exclusions`, ALL surviving windows across ALL sources
   pass `verify_zero_leakage_against_exclusions` with ZERO spatial overlap (checking full 224^3 context).

Usage:
  python -m v2_data.audit_1545_leakage \
      --datasets-root /home/ubuntu/qual-reverse-eng/datasets \
      --val-dir /home/ubuntu/qual-reverse-eng/datasets/v2_data/val_pherc1545 \
      --guard 256
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from surface_model.train import (  # noqa: E402
    build_exclusions_from_val_dirs,
    filter_paths_against_exclusions,
    verify_zero_leakage_against_exclusions,
)
from v2_data.data_mix_presets import PRESETS  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets-root", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets"))
    p.add_argument("--val-dir", type=Path, default=None, help="Defaults to <datasets-root>/v2_data/val_pherc1545")
    p.add_argument("--preset", default="v2_1545", choices=sorted(PRESETS.keys()))
    p.add_argument("--guard", type=int, default=256)
    p.add_argument("--strict-primary-clean", action="store_true", help="Fail if pherc1545_atlas_all685 has any raw overlap")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    val_dir = args.val_dir or (args.datasets_root / "v2_data" / "val_pherc1545")
    exclusions = build_exclusions_from_val_dirs([val_dir], guard=args.guard)
    val_scrolls = sorted({ex.scroll for ex in exclusions})
    print(f"[audit] Val dir: {val_dir} -> {len(exclusions)} exclusion boxes (guard={args.guard} vx, scrolls={val_scrolls})")

    all_kept = []
    report_sources = []
    for rel, prob, weight, tag in PRESETS[args.preset]:
        sdir = args.datasets_root / rel
        if not sdir.is_dir():
            print(f"[audit] MISSING source '{tag}': {sdir}")
            report_sources.append({"tag": tag, "dir": str(sdir), "missing": True})
            continue
        raw = sorted(fp for fp in sdir.glob("*.npz") if not fp.name.endswith(".tmp.npz"))
        kept, excl = filter_paths_against_exclusions(raw, exclusions)
        all_kept.extend(kept)
        row = {
            "tag": tag,
            "dir": str(sdir),
            "prob": prob,
            "weight": weight,
            "raw_count": len(raw),
            "kept_count": len(kept),
            "excluded_count": len(excl),
            "excluded_sample": [fp.name for fp in excl[:20]],
        }
        report_sources.append(row)
        print(
            f"[audit] Source '{tag:24s}': raw={len(raw):5d}, kept={len(kept):5d}, "
            f"excluded={len(excl):4d} ({sdir})"
        )
        if args.strict_primary_clean and tag == "atlas15k_1545_all685" and excl:
            raise AssertionError(
                f"PRIMARY POOL LEAKAGE: {len(excl)} windows in {sdir} overlap {val_dir} (+{args.guard} vx): "
                f"{[fp.name for fp in excl[:5]]}"
            )

    verify_zero_leakage_against_exclusions(all_kept, exclusions)
    summary = {
        "preset": args.preset,
        "val_dir": str(val_dir),
        "guard": int(args.guard),
        "num_exclusion_boxes": len(exclusions),
        "total_surviving_train_windows": len(all_kept),
        "total_excluded_windows": sum(r.get("excluded_count", 0) for r in report_sources),
        "sources": report_sources,
        "zero_leakage_verified": True,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[audit] PASS: ZERO-LEAKAGE VERIFIED across all {len(all_kept)} surviving training windows "
        f"(filtered {summary['total_excluded_windows']} overlapping windows across legacy pools)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
