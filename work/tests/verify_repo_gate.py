#!/usr/bin/env python3
"""Clean-Clone Scroll-Generalization & Git Gate (`verify_repo_gate.py`).

Run by `@verifier` BEFORE every `git commit && git push origin main`:
  1. Verifies zero forbidden binary / large / secret / artifact files are tracked or staged.
  2. Scans modified general-purpose pipeline files for hardcoded scroll constants
     (`PHerc0211`, `PHerc1545`, scroll-specific shapes, S3 URLs, `vc_grow`, `villa`,
     relaxed `--aff-boost`).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FORBIDDEN_EXTS = {
    ".pt", ".pth", ".safetensors", ".bin", ".so", ".dylib", ".o",
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".obj", ".ply",
    ".npz", ".npy", ".zarr", ".log", ".pem", ".key",
}
MAX_TRACKED_BYTES = 2 * 1024 * 1024  # 2 MiB hard guard on tracked files

# General-purpose pipeline dirs that MUST NOT contain hardcoded scroll constants
GENERAL_PIPELINE_PREFIXES = (
    "work/pipeline/",
    "work/stage1_infer/",
    "work/perf_r2/",
    "work/stage1b_embed/",
    "work/stage2_stitch/",
    "work/fast_refit/",
    "work/studio_infer/",
    "work/surface_model/",
    "work/dashboard/",
)

FORBIDDEN_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("hardcoded_scroll_url", re.compile(r"vesuvius-challenge-open-data\.s3\.amazonaws\.com/PHerc\d+")),
    ("hardcoded_pherc0211_shape", re.compile(r"\(19416,\s*7948,\s*7948\)")),
    ("hardcoded_pherc1545_shape", re.compile(r"\(20961,\s*7506,\s*7506\)")),
    ("hardcoded_runs_pherc_path", re.compile(r"/home/ubuntu/qual-reverse-eng/runs/(?:pherc\d+|ct_cache_pherc\d+)")),
    ("legacy_vcgrow_or_villa", re.compile(r"\b(?:vc_grow|vcgrow|villa_)\b", re.IGNORECASE)),
    ("relaxed_aff_boost_default", re.compile(r"aff_boost\s*(?::\s*float)?\s*=\s*(?!2\.0\b)[01]\.\d+")),
]


def _git_lines(cmd: List[str]) -> List[str]:
    out = subprocess.check_output(cmd, cwd=str(REPO_ROOT), text=True)
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def check_files(paths: List[str], strict_general: bool = True) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    for rel in paths:
        p = REPO_ROOT / rel
        if not p.exists() or p.is_dir():
            continue
        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTS:
            errors.append(f"[FORBIDDEN_EXT] {rel}")
        if any(part.endswith(".zarr") for part in p.parts):
            errors.append(f"[FORBIDDEN_ZARR] {rel}")
        sz = p.stat().st_size
        if sz > MAX_TRACKED_BYTES:
            errors.append(f"[TOO_LARGE {sz / (1024*1024):.2f}MB] {rel}")

        if strict_general and p.suffix == ".py" and rel.startswith(GENERAL_PIPELINE_PREFIXES):
            # Ignore test files & legacy PHerc0211-specific helper scripts
            if "/test_" in rel or p.name.startswith("test_") or p.name in ("cache_ct_slab.py", "run_cal_surface_model.py"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(txt.splitlines(), start=1):
                if line.lstrip().startswith("#"):
                    continue
                for tag, pat in FORBIDDEN_PATTERNS:
                    if pat.search(line):
                        errors.append(f"[HARDCODE:{tag}] {rel}:{lineno}: {line.strip()[:120]}")
    return len(errors) == 0, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true", help="Check only git staged files")
    ap.add_argument("--files", nargs="*", default=None, help="Explicit repo-relative files to check")
    args = ap.parse_args()

    if args.files is not None:
        paths = args.files
    elif args.staged:
        paths = _git_lines(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    else:
        paths = _git_lines(["git", "diff", "--name-only", "--diff-filter=ACMR"])
        paths += _git_lines(["git", "ls-files", "--others", "--exclude-standard"])
        paths = sorted(set(paths))

    ok, errs = check_files(paths)
    print(f"[verify_repo_gate] Checked {len(paths)} file(s): {'PASS' if ok else 'FAIL'}")
    for e in errs:
        print(" ", e)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
