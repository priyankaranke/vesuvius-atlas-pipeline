"""Round-2 Turbo Iteration Loop standalone performance modules.

All modules in `work/perf_r2/` are self-contained and designed to integrate
cleanly into the live pipeline after Phase 4+5 complete:
  1. `face_embed_cache.py`          -- Cube-face 2-vx embedding slab cache (eliminates ~95% of score_seams_embed GPU re-inference)
  2. `slab_streamer.py`             -- Overlapped GPU Stage 1+1B + CPU extract_fragments streamer
  3. `run_roi_iter.py`              -- Fast ~2-5 min targeted ROI & incremental dirty-tile runner + safe cube patcher
  4. `hopper_surface_model_analysis.py` -- GH200 Hopper FLOP/VRAM analysis & post-Phase-5 GPU benchmark harness
  5. `test_perf_r2.py`              -- Standalone CPU-only unit & parity regression suite
"""
from __future__ import annotations

__all__ = [
    "face_embed_cache",
    "slab_streamer",
    "run_roi_iter",
    "hopper_surface_model_analysis",
]
