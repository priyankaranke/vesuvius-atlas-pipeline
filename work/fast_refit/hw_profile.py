#!/usr/bin/env python3
"""Hardware capability & GH200 / H100 / portable fallback auto-profiler for Studio Ink.

Automatically detects Hopper GH200 (SM90, >=90 GiB HBM3, Grace aarch64 / >=350 GiB RAM,
NVLink-C2C), H100 80 GiB, and generic/portable CUDA GPUs, selecting tuned batch sizes,
HBM3 chunk cache capacities, host RAM CT caches, CUDA Graph capture, and Hopper Triton
kernels while preserving clean portable fallbacks for all other machines.
"""
from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


def _total_ram_gb() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return (pages * page_sz) / float(1024 ** 3)
    except Exception:
        pass
    return 64.0


def _gpu_info() -> Tuple[str, Tuple[int, int], float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return str(props.name), (int(props.major), int(props.minor)), props.total_memory / float(1024 ** 3)
    except Exception:
        pass
    return "none", (0, 0), 0.0


@dataclass(frozen=True)
class StudioHWProfile:
    tier: str  # "gh200", "h100_80g", "hopper_generic", "portable_gpu", "cpu"
    arch: str
    gpu_name: str
    sm: Tuple[int, int]
    vram_gb: float
    ram_gb: float
    cpu_cores: int
    batch_size: int
    gpu_cache_chunks: int
    max_cache_gb: float
    fetch_workers: int
    post_workers: int
    use_cudagraph: bool
    use_triton_ct17: bool
    use_hopper_gn_patch: bool
    use_pinned_c2c: bool

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["sm"] = list(self.sm)
        d["vram_gb"] = round(self.vram_gb, 2)
        d["ram_gb"] = round(self.ram_gb, 1)
        return d


def detect_studio_hw_profile(*, num_local_shards: int = 1) -> StudioHWProfile:
    """Detect hardware tier and return per-shard tuned Studio runtime parameters."""
    arch = platform.machine().lower()
    cpu_cores = max(1, os.cpu_count() or 4)
    ram_gb = _total_ram_gb()
    gpu_name, sm, vram_gb = _gpu_info()
    shards = max(1, int(num_local_shards))

    is_sm90 = sm >= (9, 0)
    is_gh200 = is_sm90 and (vram_gb >= 90.0 or "GH200" in gpu_name.upper())
    is_h100 = is_sm90 and (not is_gh200) and (vram_gb >= 70.0)

    if is_gh200:
        # GH200: 97.9 GiB HBM3 + 525 GiB Grace RAM + 64 ARM64 cores + 900 GB/s NVLink-C2C
        # Keep total HBM3 chunk cache <= ~12 GiB across local shards (6144 chunks total)
        # so multi-shard runs never press PyTorch's caching allocator near the 94.5 GiB ceiling!
        gpu_chunks = max(1280, min(6144, int(6144 // shards)))
        ram_cache = max(16.0, min(128.0, (ram_gb * 0.45) / shards))
        return StudioHWProfile(
            tier="gh200",
            arch=arch,
            gpu_name=gpu_name,
            sm=sm,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            cpu_cores=cpu_cores,
            batch_size=64 if shards <= 2 else 32,
            gpu_cache_chunks=gpu_chunks,
            max_cache_gb=round(ram_cache, 1),
            fetch_workers=max(12, min(32, cpu_cores // shards)),
            post_workers=max(4, min(8, cpu_cores // (2 * shards))),
            use_cudagraph=(shards <= 2),
            use_triton_ct17=True,
            use_hopper_gn_patch=False,
            use_pinned_c2c=(arch in ("aarch64", "arm64")),
        )

    if is_h100:
        gpu_chunks = max(1024, min(3072, int(6144 // shards)))
        ram_cache = max(12.0, min(32.0, (ram_gb * 0.35) / shards))
        return StudioHWProfile(
            tier="h100_80g",
            arch=arch,
            gpu_name=gpu_name,
            sm=sm,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            cpu_cores=cpu_cores,
            batch_size=48 if shards <= 2 else 32,
            gpu_cache_chunks=gpu_chunks,
            max_cache_gb=round(ram_cache, 1),
            fetch_workers=max(8, min(24, cpu_cores // shards)),
            post_workers=max(2, min(6, cpu_cores // (2 * shards))),
            use_cudagraph=True,
            use_triton_ct17=True,
            use_hopper_gn_patch=False,
            use_pinned_c2c=False,
        )

    if sm >= (8, 0):
        # Portable Ampere/Ada/Blackwell GPU fallback
        gpu_chunks = max(512, min(2048, int(2048 // shards)))
        ram_cache = max(8.0, min(16.0, (ram_gb * 0.25) / shards))
        return StudioHWProfile(
            tier="portable_gpu",
            arch=arch,
            gpu_name=gpu_name,
            sm=sm,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            cpu_cores=cpu_cores,
            batch_size=32 if vram_gb >= 40.0 else 16,
            gpu_cache_chunks=gpu_chunks,
            max_cache_gb=round(ram_cache, 1),
            fetch_workers=max(4, min(16, cpu_cores // shards)),
            post_workers=max(2, min(4, cpu_cores // (2 * shards))),
            use_cudagraph=False,
            use_triton_ct17=True,
            use_hopper_gn_patch=False,
            use_pinned_c2c=False,
        )

    return StudioHWProfile(
        tier="cpu" if sm == (0, 0) else "portable_gpu",
        arch=arch,
        gpu_name=gpu_name,
        sm=sm,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        cpu_cores=cpu_cores,
        batch_size=16,
        gpu_cache_chunks=512,
        max_cache_gb=8.0,
        fetch_workers=8,
        post_workers=2,
        use_cudagraph=False,
        use_triton_ct17=(sm >= (7, 0)),
        use_hopper_gn_patch=False,
        use_pinned_c2c=False,
    )
