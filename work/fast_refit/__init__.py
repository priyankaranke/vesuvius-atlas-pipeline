"""Workstream B: 10x-100x Faster Targeted Z-Band Refit & Micro-Finetune Engine.

Modules:
  - cache_ct_slab.py  : Local NVMe OME-Zarr CT slab mirror (zero S3 wait across rapid refits)
  - micro_finetune.py : Sub-90s warm-start micro-finetuner (Mode A upper4 & Mode B ViT LoRA + merge)
  - fast_studio.py    : GPU-resident ct17 + larger-batch accelerated Studio Ink runner (<0.1% parity)
  - run_zband_loop.py : End-to-end sub-5m ROI / sub-15m full-Z-band refit orchestrator + profiler
"""

__all__ = [
    "cache_ct_slab",
    "micro_finetune",
    "fast_studio",
    "run_fast_studio_sharded",
    "run_zband_loop",
]
