#!/usr/bin/env python3
"""Pre-materialize a bank of hard synthetic deformed canonical SurfaceModel-v2 `.npz` windows on SSD.

Useful for:
1. `@fast-refit-eng`'s sub-90-second RAM-resident Z-band micro-finetunes (zero CPU warp wait!).
2. Rapid controlled ablations comparing deformation profiles (`default`, `pherc0211_hard`, `mild_refit`).

Every output `.npz` strictly follows `@surface-trainer` #89 canonical schema (`ct`, `target`, `surface`,
`code`, `normal`, `curv`, `inst_id`, `adj_pairs`, `ignore_mask` (if present), `low_xyz`, `scroll`,
`num_sheets`, `sample_weight`, `source_tag`, `synth_kind`) and respects `<= 8` CPU cores with
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Allow running both as `python -m work.v2_synth.materialize_bank` and directly on GH200
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from surface_model.targets import MARGIN, SIDE, rasterize_all_targets
except ImportError:
    from work.surface_model.targets import MARGIN, SIDE, rasterize_all_targets

try:
    from .deformations import SynthDeformConfig, apply_v2_ct_appearance, apply_v2_synth_deform
except ImportError:
    try:
        from v2_synth.deformations import SynthDeformConfig, apply_v2_ct_appearance, apply_v2_synth_deform
    except ImportError:
        from work.v2_synth.deformations import SynthDeformConfig, apply_v2_ct_appearance, apply_v2_synth_deform


def _get_profile(name: str) -> SynthDeformConfig:
    if name == "default":
        return SynthDeformConfig.default()
    if name == "pherc0211_hard":
        return SynthDeformConfig.pherc0211_hard()
    if name == "mild_refit":
        return SynthDeformConfig.mild_refit()
    raise ValueError(f"Unknown profile {name!r}; expected default|pherc0211_hard|mild_refit")


def _worker_generate_one(task: Tuple[str, str, int, str, bool, float]) -> Dict[str, object]:
    src_path_s, out_path_s, seed, profile_name, apply_appearance, sample_weight = task
    t0 = time.perf_counter()
    cfg = _get_profile(profile_name)
    # Force geometric deformation trigger when materializing a synthetic bank
    cfg.p_geom_or_compact = 1.0
    rng = np.random.default_rng(seed)

    src_path = Path(src_path_s)
    out_path = Path(out_path_s)

    with np.load(src_path, allow_pickle=False) as item:
        if "ct_src" not in item or "pts_zyx_f16" not in item:
            return {"ok": False, "reason": "missing_src_keys", "src": src_path.name}
        ct_src = item["ct_src"]
        pts_src = item["pts_zyx_f16"].astype(np.float32)
        nrm_src = item["pts_nrm_i8"].astype(np.float32) / 127.0
        sid_src = item["pts_sid_u8"]
        ign_src = item["ignore_mask_src"] if "ignore_mask_src" in item else None
        scroll = str(item["scroll"])
        low_xyz = item["low_xyz"].astype(np.int32)

    # Retry up to 3 times if a random recipe clips outside min_inside_frac
    res = None
    for _ in range(3):
        res = apply_v2_synth_deform(
            ct_src,
            pts_src,
            nrm_src,
            sid_src,
            rng,
            ignore_mask_src=ign_src,
            out_side=SIDE,
            margin=MARGIN,
            config=cfg,
            apply_appearance=False,
        )
        if res is not None:
            break

    if res is None:
        return {"ok": False, "reason": "deform_rejected", "src": src_path.name}

    ct_clean = res["ct"]
    inside = res["inside"]
    pts_w = res["pts_zyx"]
    nrm_w = res["nrm_xyz"]
    sid_w = res["sid"]
    ign_w = res["ignore_mask"]

    targs = rasterize_all_targets(ct_clean, pts_w, nrm_w, sid_w, inside_mask=inside, side=SIDE, margin=MARGIN)
    if int((targs["code"] > 0).sum()) < 512:
        return {"ok": False, "reason": "too_few_supervised", "src": src_path.name}

    ct_final = ct_clean
    app_meta: Dict[str, object] = {}
    if apply_appearance:
        ct_final, app_meta = apply_v2_ct_appearance(
            ct_clean, rng, sheet_normal_zyx=res["sheet_normal_zyx"], config=cfg
        )

    payload: Dict[str, object] = {
        "ct": np.ascontiguousarray(ct_final, dtype=np.uint8),
        "target": targs["target"],
        "surface": targs["surface"],
        "code": targs["code"],
        "normal": targs["normal"],
        "curv": targs["curv"],
        "inst_id": targs["inst_id"],
        "adj_pairs": targs["adj_pairs"],
        "low_xyz": low_xyz,
        "scroll": np.array(scroll),
        "num_sheets": np.int32(len(np.unique(targs["inst_id"][(targs["inst_id"] > 0) & (targs["inst_id"] < 255)]))),
        "sample_weight": np.float32(sample_weight),
        "source_tag": np.array(f"v2_synth:{profile_name}"),
        "synth_kind": np.array(str(res["kind"])),
    }
    if ign_w is not None:
        payload["ignore_mask"] = np.ascontiguousarray(ign_w, dtype=np.uint8)

    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, out_path)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "out": out_path.name,
        "kind": str(res["kind"]),
        "det_j_min": float(res["det_j_min"]),
        "inside_frac": float(inside.mean()),
        "n_adj": int(len(targs["adj_pairs"])),
        "has_app": bool(app_meta),
        "ms": round(dt_ms, 1),
    }


def materialize_bank(
    src_dirs: Sequence[Path],
    out_dir: Path,
    *,
    num_samples: int = 500,
    profile: str = "pherc0211_hard",
    workers: int = 6,
    seed: int = 42,
    apply_appearance: bool = True,
    sample_weight: float = 1.0,
    scroll_filter: Optional[str] = None,
) -> Dict[str, object]:
    """Generate `num_samples` pre-materialized synthetic deformed `.npz` windows."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_paths: List[Path] = []
    for d in src_dirs:
        for p in sorted(d.glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            if scroll_filter and not p.name.startswith(scroll_filter):
                continue
            src_paths.append(p)
    if not src_paths:
        raise RuntimeError(f"No source .npz windows found under {[str(d) for d in src_dirs]}")

    rng = np.random.default_rng(seed)
    chosen = [src_paths[int(i)] for i in rng.integers(0, len(src_paths), size=num_samples)]
    tasks = [
        (
            str(p),
            str(out_dir / f"synth_{i:05d}_{p.stem}.npz"),
            int(rng.integers(1, 2**31 - 1)),
            profile,
            bool(apply_appearance),
            float(sample_weight),
        )
        for i, p in enumerate(chosen)
    ]

    workers = max(1, min(int(workers), 8))  # strict <=8 core discipline
    t0 = time.perf_counter()
    results: List[Dict[str, object]] = []
    if workers == 1:
        for t in tasks:
            results.append(_worker_generate_one(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_generate_one, t) for t in tasks]
            for f in as_completed(futs):
                results.append(f.result())

    elapsed = time.perf_counter() - t0
    ok_res = [r for r in results if r.get("ok")]
    kinds: Dict[str, int] = {}
    for r in ok_res:
        k = str(r["kind"])
        kinds[k] = kinds.get(k, 0) + 1

    summary = {
        "profile": profile,
        "requested": num_samples,
        "generated": len(ok_res),
        "rejected": len(results) - len(ok_res),
        "elapsed_s": round(elapsed, 2),
        "win_per_s": round(len(ok_res) / max(elapsed, 1e-6), 2),
        "mean_ms_per_worker_win": round(float(np.mean([r["ms"] for r in ok_res])), 1) if ok_res else 0.0,
        "min_det_j": round(float(min(r["det_j_min"] for r in ok_res)), 4) if ok_res else 0.0,
        "kind_counts": kinds,
    }
    (out_dir / "bank_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src-dir", type=Path, action="append", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-samples", type=int, default=500)
    p.add_argument("--profile", default="pherc0211_hard", choices=["default", "pherc0211_hard", "mild_refit"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-appearance", action="store_true")
    p.add_argument("--sample-weight", type=float, default=1.0)
    p.add_argument("--scroll-filter", default=None)
    args = p.parse_args(argv)

    summary = materialize_bank(
        args.src_dir,
        args.out_dir,
        num_samples=args.num_samples,
        profile=args.profile,
        workers=args.workers,
        seed=args.seed,
        apply_appearance=not args.no_appearance,
        sample_weight=args.sample_weight,
        scroll_filter=args.scroll_filter,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
