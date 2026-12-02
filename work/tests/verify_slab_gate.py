#!/usr/bin/env python3
"""Turnkey Locked PHerc0211 Slab A & Slab B Parity Gate (`verify_slab_gate.py`).

Scores any candidate standalone Slab A or Slab B run directory against a locked
reference `benchmark_score.json` (or `locked_verification_baselines.json`) via
`v2_diag/score_benchmark.py` + `verify_tifxyz`, enforcing strict `@verifier` gates:
  - Prefer `< 0.1%` diff for systems/kernel/C++ optimizations (`--mode strict`)
  - Hard ceiling: `<= 1.0%` degradation on ALL metrics (`--mode max1pct`)
  - Mandatory `100.0% verify_tifxyz PASS`
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORE_SCRIPT = REPO_ROOT / "v2_diag" / "score_benchmark.py"
BASELINES_JSON = Path(__file__).resolve().parent / "locked_verification_baselines.json"

HIGHER_IS_BETTER = [
    "coverage_of_band_%",
    "coverage_of_ct_%",
    "ge50mm2_cm2",
    "top100_cm2",
    "purity_med",
    "studio_ink_gt05_mm2",
]


def _score_if_needed(run_dir: Path, slab: str, workers: int, label: str) -> Dict[str, Any]:
    out_json = run_dir / f"verify_score_slab{slab}.json"
    cmd = [
        sys.executable, "-u", str(SCORE_SCRIPT),
        str(run_dir),
        "--slab", slab,
        "--label", label,
        "--workers", str(workers),
        "--json-out", str(out_json),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def compare_slab_scores(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    mode: str = "max1pct",
) -> Dict[str, Any]:
    strict = mode == "strict"
    max_pct = 0.1 if strict else 1.0
    checks: Dict[str, Any] = {}
    passed = True

    for key in HIGHER_IS_BETTER:
        if key not in ref or ref[key] is None or key not in cand or cand[key] is None:
            continue
        rv = float(ref[key])
        cv = float(cand[key])
        if rv <= 0:
            continue
        abs_diff_pct = 100.0 * abs(cv - rv) / rv
        deg_pct = 100.0 * max(0.0, rv - cv) / rv
        ok = (abs_diff_pct <= max_pct) if strict else (deg_pct <= max_pct)
        checks[key] = {
            "ref": rv,
            "cand": cv,
            "delta_pct": round(100.0 * (cv - rv) / rv, 4),
            "deg_pct": round(deg_pct, 4),
            "pass": ok,
        }
        passed &= ok

    vf = cand.get("verify_tifxyz_pass_%")
    vf_ok = (vf is not None and float(vf) >= 100.0)
    checks["verify_tifxyz_pass_%"] = {"ref": 100.0, "cand": vf, "pass": vf_ok}
    passed &= vf_ok

    return {
        "pass": passed,
        "mode": mode,
        "max_pct": max_pct,
        "slab": cand.get("slab"),
        "ref_label": ref.get("label"),
        "cand_label": cand.get("label"),
        "checks": checks,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slab", required=True, choices=("A", "B"))
    ap.add_argument("--cand-dir", type=Path, required=True, help="Candidate slab run directory")
    ap.add_argument("--ref-json", type=Path, default=None, help="Reference benchmark_score.json (or falls back to locked Lock #9 ref)")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Optional reference run directory to score")
    ap.add_argument("--mode", choices=("strict", "max1pct"), default="max1pct")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--label", default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    cand_score = _score_if_needed(args.cand_dir, args.slab, args.workers, args.label or args.cand_dir.name)
    if args.ref_json is not None:
        ref_score = json.loads(args.ref_json.read_text(encoding="utf-8"))
    elif args.ref_dir is not None:
        ref_score = _score_if_needed(args.ref_dir, args.slab, args.workers, args.ref_dir.name)
    else:
        base = json.loads(BASELINES_JSON.read_text(encoding="utf-8"))
        ref_key = "slab_A_v2_h3_v33" if args.slab == "A" else "slab_B_v2_mirx_h3_v33"
        ref_score = dict(base["pherc0211_lock9_standalone_ref"][ref_key])
        ref_score["label"] = f"Lock9_{ref_key}"
        if "studio_top50_ink_gt05_mm2" in ref_score:
            ref_score["studio_ink_gt05_mm2"] = ref_score["studio_top50_ink_gt05_mm2"]

    rep = compare_slab_scores(ref_score, cand_score, mode=args.mode)
    rep["cand_score"] = cand_score
    out_txt = json.dumps(rep, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_txt, encoding="utf-8")
    print(out_txt)
    print(f"[verify_slab_gate] SLAB {args.slab} OVERALL: {'PASS' if rep['pass'] else 'FAIL'} (mode={args.mode})")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
