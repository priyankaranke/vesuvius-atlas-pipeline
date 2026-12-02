#!/usr/bin/env python3
"""Independent Stage 2 Parity Gate (`verify_stage2_1545_parity.py`).

Compares any candidate Stage 2 outputs (`score_seams_embed`, `stitch_pass1`,
`stitch`, `export`, `verify_tifxyz`) against a locked Baseline v2 reference run
(e.g., Host B `/home/ubuntu/qual-reverse-eng/runs/pherc1545_v2` or a locked
PHerc0211 Slab A/B reference run).

Enforces strict `@verifier` tolerances:
  - `--mode strict` (default for C++/systems/binary-IPC optimizations): <= 0.1% diff
  - `--mode max1pct` (hard ceiling for numeric/approximated optimizations): <= 1.0% degradation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _load_seam_scores(path: Path) -> Dict[str, Dict[str, Any]]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw.get("scores", raw)
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=False)
        if "scores_json" in d:
            return json.loads(str(d["scores_json"])).get("scores", {})
        seam_ids = d["seam_id"]
        dists = d["embed_dist"]
        probs = d["embed_prob"] if "embed_prob" in d else np.zeros_like(dists)
        statuses = d["status"] if "status" in d else np.full(len(seam_ids), "ok")
        out: Dict[str, Dict[str, Any]] = {}
        for i in range(len(seam_ids)):
            out[str(seam_ids[i])] = {
                "embed_dist": float(dists[i]),
                "embed_prob": float(probs[i]),
                "status": str(statuses[i]),
            }
        return out
    raise ValueError(f"Unsupported seam scores format: {path}")


def _rel_diff_pct(ref_v: float, opt_v: float) -> float:
    return 100.0 * abs(opt_v - ref_v) / max(abs(ref_v), 1e-9)


def _degradation_pct(ref_v: float, opt_v: float, higher_is_better: bool = True) -> float:
    if higher_is_better:
        return 100.0 * max(0.0, ref_v - opt_v) / max(abs(ref_v), 1e-9)
    return 100.0 * max(0.0, opt_v - ref_v) / max(abs(ref_v), 1e-9)


def compare_seams(ref_path: Path, opt_path: Path, max_pct: float) -> Dict[str, Any]:
    rs = _load_seam_scores(ref_path)
    os_ = _load_seam_scores(opt_path)
    kr, ko = set(rs.keys()), set(os_.keys())
    inter = kr & ko
    key_match_pct = 100.0 * len(inter) / max(len(kr | ko), 1)
    count_diff_pct = _rel_diff_pct(len(kr), len(ko))

    ok_r = np.array([float(v["embed_dist"]) for v in rs.values() if v.get("status") == "ok"], dtype=np.float64)
    ok_o = np.array([float(v["embed_dist"]) for v in os_.values() if v.get("status") == "ok"], dtype=np.float64)
    med_r = float(np.median(ok_r)) if len(ok_r) else 0.0
    med_o = float(np.median(ok_o)) if len(ok_o) else 0.0
    med_diff = abs(med_o - med_r)

    diffs = []
    for k in inter:
        rv, ov = rs[k], os_[k]
        if rv.get("status") == "ok" and ov.get("status") == "ok":
            diffs.append(abs(float(rv["embed_dist"]) - float(ov["embed_dist"])))
    max_d = float(max(diffs)) if diffs else 0.0
    mean_d = float(np.mean(diffs)) if diffs else 0.0
    p99_d = float(np.percentile(diffs, 99)) if diffs else 0.0

    passed = (count_diff_pct <= max_pct) and (med_diff <= max(0.005, max_pct * 0.01))
    return {
        "pass": passed,
        "n_ref": len(kr),
        "n_opt": len(ko),
        "count_diff_pct": round(count_diff_pct, 5),
        "key_match_pct": round(key_match_pct, 4),
        "ref_med_dist": round(med_r, 6),
        "opt_med_dist": round(med_o, 6),
        "med_dist_diff": round(med_diff, 6),
        "shared_mean_diff": round(mean_d, 6),
        "shared_p99_diff": round(p99_d, 6),
        "shared_max_diff": round(max_d, 6),
    }


def _stitch_metrics(manifest_path: Path) -> Dict[str, Any]:
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    feuilles = m.get("feuilles", [])
    areas = sorted((float(f["area_mm2"]) for f in feuilles), reverse=True)
    seams = set()
    for f in feuilles:
        for e in f.get("seams", []):
            seams.add(e["seam_id"])
    return {
        "n_feuilles": len(feuilles),
        "n_seams": len(seams),
        "seams": seams,
        "total_cm2": sum(areas) / 100.0,
        "ge20_cm2": sum(a for a in areas if a >= 20.0) / 100.0,
        "ge50_cm2": sum(a for a in areas if a >= 50.0) / 100.0,
        "top100_cm2": sum(areas[:100]) / 100.0,
        "top1_cm2": (areas[0] / 100.0) if areas else 0.0,
    }


def compare_stitch(ref_dir: Path, opt_dir: Path, max_pct: float, strict: bool) -> Dict[str, Any]:
    r = _stitch_metrics(ref_dir / "feuilles_manifest.json")
    o = _stitch_metrics(opt_dir / "feuilles_manifest.json")
    seam_iou = 100.0 * len(r["seams"] & o["seams"]) / max(len(r["seams"] | o["seams"]), 1)

    deltas = {}
    passed = True
    for k in ("total_cm2", "ge20_cm2", "ge50_cm2", "top100_cm2", "top1_cm2"):
        diff = _rel_diff_pct(r[k], o[k])
        deg = _degradation_pct(r[k], o[k], higher_is_better=True)
        deltas[k] = {"ref": round(r[k], 3), "opt": round(o[k], 3), "abs_diff_pct": round(diff, 5), "deg_pct": round(deg, 5)}
        if strict:
            if diff > max_pct:
                passed = False
        else:
            if deg > max_pct:
                passed = False

    if strict and seam_iou < (100.0 - max_pct):
        passed = False

    return {
        "pass": passed,
        "n_feuilles_ref": r["n_feuilles"],
        "n_feuilles_opt": o["n_feuilles"],
        "n_seams_ref": r["n_seams"],
        "n_seams_opt": o["n_seams"],
        "seam_iou_pct": round(seam_iou, 5),
        "metrics": deltas,
    }


def compare_export(ref_dir: Path, opt_dir: Path, max_pct: float, strict: bool, check_tifxyz_top_n: int = 20) -> Dict[str, Any]:
    import tifffile

    mr = json.loads((ref_dir / "export_manifest.json").read_text(encoding="utf-8"))
    mo = json.loads((opt_dir / "export_manifest.json").read_text(encoding="utf-8"))
    fr = mr.get("feuilles", [])
    fo = mo.get("feuilles", [])

    def _agg(flist: List[Dict[str, Any]]) -> Dict[str, float]:
        ma = sum(float(f["mesh_area_mm2"]) for f in flist)
        fa = sum(float(f["area_mm2"]) for f in flist)
        purs = [float(f["mesh_area_mm2"]) / max(float(f["area_mm2"]), 1e-6) for f in flist]
        return {
            "n_exported": float(len(flist)),
            "mesh_cm2": ma / 100.0,
            "purity_top100_med": float(np.median(purs[:100])) if purs else 0.0,
            "purity_all_med": float(np.median(purs)) if purs else 0.0,
            "purity_top100_lt085": float(sum(1 for p in purs[:100] if p < 0.85)),
        }

    ar, ao = _agg(fr), _agg(fo)
    mesh_diff_pct = _rel_diff_pct(ar["mesh_cm2"], ao["mesh_cm2"])
    mesh_deg_pct = _degradation_pct(ar["mesh_cm2"], ao["mesh_cm2"], higher_is_better=True)
    pur_deg_pct = _degradation_pct(ar["purity_top100_med"], ao["purity_top100_med"], higher_is_better=True)

    # verify_tifxyz
    vf_pass_pct = None
    vf_fold_med = None
    for vp in (opt_dir / "verify_tifxyz.json", opt_dir.parent / "verify_tifxyz.json"):
        if vp.exists():
            vf = json.loads(vp.read_text(encoding="utf-8"))
            res = vf.get("results", [])
            if res:
                vf_pass_pct = round(100.0 * sum(1 for x in res if x.get("ok")) / len(res), 3)
                folds = [float(x["stats"].get("quad_fold_frac", 0.0)) for x in res if "stats" in x]
                if folds:
                    vf_fold_med = round(float(np.median(folds)), 6)
            break

    # Sampled tifxyz coordinate check on shared sheets
    fr_map = {f["name"]: f for f in fr}
    fo_map = {f["name"]: f for f in fo}
    shared = [f["name"] for f in fr if f["name"] in fo_map][:check_tifxyz_top_n]
    max_xyz = 0.0
    min_iou = 1.0
    for nm in shared:
        dr, do = ref_dir / "tifxyz" / f"{nm}.tifxyz", opt_dir / "tifxyz" / f"{nm}.tifxyz"
        if not (dr.exists() and do.exists()):
            continue
        rm = tifffile.imread(str(dr / "mask.tif")) > 0
        om = tifffile.imread(str(do / "mask.tif")) > 0
        if rm.shape != om.shape:
            min_iou = 0.0
            continue
        min_iou = min(min_iou, float(np.count_nonzero(rm & om)) / max(int(np.count_nonzero(rm | om)), 1))
        both = rm & om
        if both.any():
            for ax in ("x.tif", "y.tif", "z.tif"):
                xr = tifffile.imread(str(dr / ax))[both]
                xo = tifffile.imread(str(do / ax))[both]
                max_xyz = max(max_xyz, float(np.max(np.abs(xr - xo))))

    passed = (mesh_diff_pct <= max_pct if strict else mesh_deg_pct <= max_pct) and (pur_deg_pct <= max_pct)
    if vf_pass_pct is not None and vf_pass_pct < 99.95:
        passed = False
    if strict and (min_iou < 0.999 or max_xyz > 1e-2):
        passed = False

    return {
        "pass": passed,
        "ref_exported": int(ar["n_exported"]),
        "opt_exported": int(ao["n_exported"]),
        "ref_mesh_cm2": round(ar["mesh_cm2"], 3),
        "opt_mesh_cm2": round(ao["mesh_cm2"], 3),
        "mesh_abs_diff_pct": round(mesh_diff_pct, 5),
        "mesh_deg_pct": round(mesh_deg_pct, 5),
        "ref_purity_top100": round(ar["purity_top100_med"], 5),
        "opt_purity_top100": round(ao["purity_top100_med"], 5),
        "verify_tifxyz_pass_pct": vf_pass_pct,
        "quad_fold_med": vf_fold_med,
        "sampled_topN_min_mask_iou": round(min_iou, 6),
        "sampled_topN_max_xyz_vx": round(max_xyz, 5),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-dir", type=Path, required=True, help="Baseline reference run directory (e.g. runs/pherc1545_v2)")
    ap.add_argument("--opt-dir", type=Path, required=True, help="Candidate optimized run directory")
    ap.add_argument("--mode", choices=("strict", "max1pct"), default="strict", help="strict=0.1% diff, max1pct=1.0% max degradation")
    ap.add_argument("--seam-ref", type=Path, default=None)
    ap.add_argument("--seam-opt", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    strict = args.mode == "strict"
    max_pct = 0.1 if strict else 1.0
    report: Dict[str, Any] = {"mode": args.mode, "max_pct": max_pct, "checks": {}}
    overall = True

    sr = args.seam_ref or (args.ref_dir / "seam_embed_scores.json")
    so = args.seam_opt
    if so is None:
        for cand in ("seam_embed_scores.json", "seam_embed_scores.npz"):
            if (args.opt_dir / cand).exists():
                so = args.opt_dir / cand
                break
    if sr.exists() and so is not None and so.exists():
        res = compare_seams(sr, so, max_pct=max_pct)
        report["checks"]["score_seams_embed"] = res
        overall &= res["pass"]

    for sub in ("stitch_pass1", "stitch"):
        if (args.ref_dir / sub / "feuilles_manifest.json").exists() and (args.opt_dir / sub / "feuilles_manifest.json").exists():
            res = compare_stitch(args.ref_dir / sub, args.opt_dir / sub, max_pct=max_pct, strict=strict)
            report["checks"][sub] = res
            overall &= res["pass"]

    if (args.ref_dir / "export/export_manifest.json").exists() and (args.opt_dir / "export/export_manifest.json").exists():
        res = compare_export(args.ref_dir / "export", args.opt_dir / "export", max_pct=max_pct, strict=strict)
        report["checks"]["export"] = res
        overall &= res["pass"]

    if not report["checks"]:
        print("[ERROR] No comparable Stage 2 outputs found between ref-dir and opt-dir!", file=sys.stderr)
        return 2

    report["overall_pass"] = overall
    txt = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt, encoding="utf-8")
    print(txt)
    print(f"[verify_stage2_1545_parity] OVERALL: {'PASS' if overall else 'FAIL'} (mode={args.mode})")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
