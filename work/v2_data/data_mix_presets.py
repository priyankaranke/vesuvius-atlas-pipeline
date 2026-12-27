#!/usr/bin/env python3
"""Programmatic PHerc0211-matched data-mix presets & CLI flag generator for SurfaceModel-v2 and fast_refit.

Usage:
  python -m v2_data.data_mix_presets --preset v2_full --datasets-root /home/ubuntu/qual-reverse-eng/datasets
  python -m v2_data.data_mix_presets --preset v2_gt_only --datasets-root /home/ubuntu/qual-reverse-eng/datasets
  python -m v2_data.data_mix_presets --preset fast_refit_anchor --datasets-root /home/ubuntu/qual-reverse-eng/datasets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


# Each entry: (rel_path_under_datasets_root, prob, sample_weight, tag)
PRESETS: Dict[str, List[Tuple[str, float, float, str]]] = {
    # Recommended primary SurfaceModel-v2 mix (combines all GT + @bootstrap-miner-2's filtered PHerc0211)
    "v2_full": [
        ("surface_model_windows/train", 0.25, 1.00, "atlas15k_r1_base"),
        ("v2_data/pherc0211_atlas_all103", 0.18, 1.00, "atlas15k_211_all103"),
        ("v2_data/atlas_twins_noholdout", 0.18, 1.00, "atlas15k_twins_noholdout"),
        ("v2_data/pherc0211_coh_gold", 0.12, 0.95, "coh_gold_211"),
        ("v2_data/s3_high_ink_bundles", 0.07, 0.95, "s3_high_ink"),
        ("pherc0211_bootstrap_v2/strict", 0.13, 1.00, "boot_211_strict"),
        ("pherc0211_bootstrap_v2/medium", 0.07, 0.80, "boot_211_medium"),
    ],
    # Pure GT-only ablation (ZERO self-training / bootstrap — great for ablating bootstrap lift!)
    "v2_gt_only": [
        ("surface_model_windows/train", 0.30, 1.00, "atlas15k_r1_base"),
        ("v2_data/pherc0211_atlas_all103", 0.24, 1.00, "atlas15k_211_all103"),
        ("v2_data/atlas_twins_noholdout", 0.22, 1.00, "atlas15k_twins_noholdout"),
        ("v2_data/pherc0211_coh_gold", 0.16, 0.95, "coh_gold_211"),
        ("v2_data/s3_high_ink_bundles", 0.08, 0.90, "s3_high_ink"),
    ],
    # Compact high-signal PHerc0211-matched anchor pool for @fast-refit-eng's sub-90s micro-finetuner
    "fast_refit_anchor": [
        ("v2_data/pherc0211_atlas_all103", 0.35, 1.00, "atlas15k_211_all103"),
        ("v2_data/atlas_twins_noholdout", 0.30, 1.00, "atlas15k_twins_noholdout"),
        ("v2_data/pherc0211_coh_gold", 0.20, 0.95, "coh_gold_211"),
        ("v2_data/s3_high_ink_bundles", 0.15, 0.90, "s3_high_ink"),
    ],
    # SurfaceModel-v2-1545 clean GT-only mix (heavy PHerc1545 ATLAS-15k GT + multi-scroll anchor; NO 211 bootstrap!)
    # Pair with `--exclude-val-dir <datasets_root>/v2_data/val_pherc1545 --exclude-val-guard 256` in surface_model.train
    # to guarantee zero spatial leakage from surface_model_windows/train and v2_data/atlas_twins_noholdout.
    "v2_1545": [
        ("v2_data/pherc1545_atlas_all685", 0.40, 1.00, "atlas15k_1545_all685"),
        ("surface_model_windows/train", 0.18, 1.00, "atlas15k_r1_base"),
        ("v2_data/atlas_twins_noholdout", 0.18, 1.00, "atlas15k_twins_noholdout"),
        ("v2_data/s3_high_ink_bundles", 0.10, 0.95, "s3_high_ink"),
        ("v2_data/pherc0211_atlas_all103", 0.08, 1.00, "atlas15k_211_all103"),
        ("v2_data/pherc0211_coh_gold", 0.06, 0.95, "coh_gold_211"),
    ],
}


def resolve_preset_specs(
    preset_name: str,
    datasets_root: Path,
    *,
    require_nonempty: bool = True,
) -> List[dict]:
    if preset_name not in PRESETS:
        raise KeyError(f"Unknown preset {preset_name!r}; available: {sorted(PRESETS)}")

    entries = []
    for rel, prob, weight, tag in PRESETS[preset_name]:
        dpath = datasets_root / rel
        n_npz = (
            sum(1 for p in dpath.glob("*.npz") if not p.name.endswith(".tmp.npz"))
            if dpath.is_dir()
            else 0
        )
        if require_nonempty and n_npz == 0:
            continue
        entries.append(
            {
                "path": str(dpath),
                "prob": prob,
                "weight": weight,
                "tag": tag,
                "n_npz": n_npz,
            }
        )

    # Renormalize probabilities to sum to 1.0 across available non-empty sources
    tot_p = sum(e["prob"] for e in entries)
    if tot_p > 0:
        for e in entries:
            e["prob"] = round(e["prob"] / tot_p, 4)
            e["cli_arg"] = f"{e['path']}:{e['prob']}:{e['weight']}:{e['tag']}"
    return entries


def build_source_dir_flags(preset_name: str, datasets_root: Path) -> List[str]:
    flags: List[str] = []
    for e in resolve_preset_specs(preset_name, datasets_root, require_nonempty=True):
        flags.extend(["--source-dir", e["cli_arg"]])
    return flags


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="v2_full")
    p.add_argument("--datasets-root", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/datasets"))
    p.add_argument("--include-empty", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    entries = resolve_preset_specs(
        args.preset, args.datasets_root, require_nonempty=(not args.include_empty)
    )
    if args.json:
        print(json.dumps(entries, indent=2))
    else:
        print(f"# Preset: {args.preset} (total available windows: {sum(e['n_npz'] for e in entries)})")
        for e in entries:
            print(f"  --source-dir {e['cli_arg']}  # n={e['n_npz']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
