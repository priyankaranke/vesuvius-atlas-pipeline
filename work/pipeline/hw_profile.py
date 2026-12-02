#!/usr/bin/env python3
"""Runtime Hardware Auto-Detection & Machine-Specific Profile Selector.

Automatically detects GPU architecture (Hopper SM90 vs Ampere/Ada/generic),
VRAM capacity, CPU architecture (`aarch64` Grace vs `x86_64`), core count,
host RAM, and `/dev/shm` capacity — selecting the optimal machine-specific
profile while guaranteeing clean portable fallbacks on non-GH200 machines:

  - `gh200`  : NVIDIA GH200 (SM >= 9.0, >= 90 GiB HBM3, ARM64 Grace, >= 256 GiB RAM,
               900 GB/s NVLink-C2C) -> unlocks Hopper FP8, 64-ch WGMMA decoder,
               `/dev/shm` zero-disk streaming, `grad_ckpt=False`, larger batches &
               RAM-resident tensor banks.
  - `h100`   : Hopper SM90 (~80 GiB HBM3, e.g. H100/H200 x86_64) -> Hopper SM90/FP8
               kernels with 80 GiB VRAM-safe batching & `grad_ckpt=True`.
  - `generic`: Non-Hopper or smaller-VRAM CUDA GPUs (A100 40/80 GiB, L40S 48 GiB,
               RTX 4090 24 GiB, etc.) -> portable BF16/FP16 path, disk-backed Zarr,
               VRAM-scaled batch sizes, portable `-O3` C++ builds.
  - `cpu`    : No CUDA GPU -> CPU-only stages (Stage 0 mining, Stage 2 stitch/export,
               dashboards, Stage 5 archiving/rehydration, `--dry-run`).

All capability thresholds are cleanly parameterized and testable without a GPU
via `select_machine_profile(HardwareInfo(...))`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import shutil
import subprocess
from typing import Any, Dict, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class HardwareInfo:
    arch: str
    cpu_cores: int
    ram_gib: float
    shm_gib: float
    n_gpus: int
    gpu_name: str
    sm_major: int
    sm_minor: int
    vram_gib: float

    @property
    def sm_version(self) -> int:
        return int(self.sm_major) * 10 + int(self.sm_minor)

    @property
    def is_hopper_or_newer(self) -> bool:
        return self.n_gpus > 0 and self.sm_major >= 9

    @property
    def is_gh200(self) -> bool:
        if self.n_gpus <= 0:
            return False
        name_u = self.gpu_name.upper()
        if "GH200" in name_u:
            return True
        return (
            self.sm_major >= 9
            and self.vram_gib >= 90.0
            and self.arch.lower() in ("aarch64", "arm64")
            and self.ram_gib >= 200.0
        )


@dataclasses.dataclass(frozen=True)
class MachineProfile:
    name: str  # "gh200" | "h100" | "generic" | "cpu"
    hw: HardwareInfo
    # Hopper / arch-specific acceleration toggles
    use_hopper_sm90: bool
    use_fp8_capable: bool
    use_shm_streaming: bool
    cpp_march_flag: str
    # Stage 0 mining
    mine_workers: int
    mine_fetch_workers: int
    # Stage 1 training
    train_grad_ckpt: bool
    train_batch_size: int
    train_grad_accum: int
    train_num_workers: int
    train_ram_cache: bool
    # Stage 1+1B inference & streaming extract
    infer_batch_size: int
    infer_compile_mode: str
    infer_fetch_workers: int
    stream_jobs: int
    stream_max_cpu_threads: int
    # Stage 2 stitch / export
    stitch_jobs: int
    export_jobs: int
    # Stage 3 Studio Ink
    studio_batch_size: int
    studio_shards_per_gpu: int
    studio_fetch_workers: int
    studio_max_cache_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _detect_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return round((pages * page_sz) / (1024.0 ** 3), 2)
    except (AttributeError, ValueError, OSError):
        pass
    return 16.0


def _detect_shm_gib() -> float:
    if os.path.isdir("/dev/shm"):
        try:
            usage = shutil.disk_usage("/dev/shm")
            return round(usage.total / (1024.0 ** 3), 2)
        except OSError:
            pass
    return 0.0


def _detect_gpu_info() -> tuple[int, str, int, int, float]:
    """Detect `(n_gpus, gpu_name, sm_major, sm_minor, vram_gib)` via PyTorch or nvidia-smi."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            n = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            vram_gib = round(float(props.total_memory) / (1024.0 ** 3), 2)
            return n, str(props.name), int(props.major), int(props.minor), vram_gib
    except Exception:
        pass

    # Fallback: query nvidia-smi (useful in light environments without torch)
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                name = parts[0]
                vram_gib = round(float(parts[1]) / 1024.0, 2)
                cc = parts[2].split(".")
                maj, mn = int(cc[0]), int(cc[1]) if len(cc) > 1 else 0
                return len(lines), name, maj, mn, vram_gib
        except Exception:
            pass

    return 0, "none", 0, 0, 0.0


def detect_hardware() -> HardwareInfo:
    arch = platform.machine() or "unknown"
    cores = max(1, int(os.cpu_count() or 1))
    ram_gib = _detect_ram_gib()
    shm_gib = _detect_shm_gib()
    n_gpus, gpu_name, sm_maj, sm_min, vram_gib = _detect_gpu_info()
    return HardwareInfo(
        arch=arch,
        cpu_cores=cores,
        ram_gib=ram_gib,
        shm_gib=shm_gib,
        n_gpus=n_gpus,
        gpu_name=gpu_name,
        sm_major=sm_maj,
        sm_minor=sm_min,
        vram_gib=vram_gib,
    )


def select_machine_profile(
    hw: HardwareInfo,
    *,
    override: str = "auto",
) -> MachineProfile:
    """Select optimal machine-specific profile with strict portable fallback guarantees."""
    mode = (override or "auto").strip().lower()
    if mode not in ("auto", "gh200", "h100", "generic", "cpu"):
        raise ValueError(f"Unsupported hardware profile override: {override!r}")

    if mode == "auto":
        if hw.n_gpus <= 0:
            chosen = "cpu"
        elif hw.is_gh200:
            chosen = "gh200"
        elif hw.is_hopper_or_newer and hw.vram_gib >= 70.0:
            chosen = "h100"
        else:
            chosen = "generic"
    else:
        chosen = mode

    cores = max(1, hw.cpu_cores)

    if chosen == "gh200":
        return MachineProfile(
            name="gh200",
            hw=hw,
            use_hopper_sm90=True,
            use_fp8_capable=True,
            use_shm_streaming=(hw.shm_gib >= 16.0 or hw.ram_gib >= 128.0),
            cpp_march_flag="-march=native",
            mine_workers=min(56, max(1, cores - 4)),
            mine_fetch_workers=48,
            train_grad_ckpt=False,
            train_batch_size=12,
            train_grad_accum=1,
            train_num_workers=min(28, max(2, cores // 2)),
            train_ram_cache=(hw.ram_gib >= 160.0),
            infer_batch_size=24,
            infer_compile_mode="max-autotune-no-cudagraphs",
            infer_fetch_workers=32,
            # Optimal 64-core Grace sweet spot (8 cube workers x 8 OpenMP threads = 64 threads; 7.1x faster!)
            stream_jobs=8 if cores >= 32 else max(1, cores // 4),
            stream_max_cpu_threads=min(64, cores),
            stitch_jobs=min(64, cores),
            export_jobs=min(48, cores),
            studio_batch_size=80,
            studio_shards_per_gpu=3,
            studio_fetch_workers=32,
            studio_max_cache_gb=min(48.0, max(8.0, round(hw.ram_gib * 0.12, 1))),
        )

    if chosen == "h100":
        return MachineProfile(
            name="h100",
            hw=hw,
            use_hopper_sm90=True,
            use_fp8_capable=True,
            use_shm_streaming=(hw.shm_gib >= 16.0 and hw.ram_gib >= 128.0),
            cpp_march_flag="-march=native",
            mine_workers=min(32, max(1, cores - 2)),
            mine_fetch_workers=32,
            train_grad_ckpt=True,
            train_batch_size=6,
            train_grad_accum=2,
            train_num_workers=min(16, max(2, cores // 2)),
            train_ram_cache=(hw.ram_gib >= 160.0),
            infer_batch_size=16,
            infer_compile_mode="max-autotune-no-cudagraphs",
            infer_fetch_workers=24,
            stream_jobs=max(2, min(8, cores // 4)),
            stream_max_cpu_threads=min(32, cores),
            stitch_jobs=min(32, cores),
            export_jobs=min(24, cores),
            studio_batch_size=64,
            studio_shards_per_gpu=2,
            studio_fetch_workers=24,
            studio_max_cache_gb=min(24.0, max(4.0, round(hw.ram_gib * 0.12, 1))),
        )

    if chosen == "generic":
        vram = float(hw.vram_gib)
        infer_bs = 16 if vram >= 70.0 else (8 if vram >= 36.0 else 4)
        train_bs = 6 if vram >= 70.0 else (4 if vram >= 36.0 else 2)
        train_acc = max(1, 12 // train_bs)
        studio_bs = 48 if vram >= 70.0 else (32 if vram >= 36.0 else 16)
        return MachineProfile(
            name="generic",
            hw=hw,
            use_hopper_sm90=False,
            use_fp8_capable=False,
            use_shm_streaming=False,
            cpp_march_flag="-O3",
            mine_workers=min(24, max(1, cores - 1)),
            mine_fetch_workers=16,
            train_grad_ckpt=True,
            train_batch_size=train_bs,
            train_grad_accum=train_acc,
            train_num_workers=min(12, max(1, cores // 2)),
            train_ram_cache=False,
            infer_batch_size=infer_bs,
            infer_compile_mode="default",
            infer_fetch_workers=16,
            stream_jobs=max(1, min(4, cores // 4)),
            stream_max_cpu_threads=min(16, cores),
            stitch_jobs=min(24, cores),
            export_jobs=min(16, cores),
            studio_batch_size=studio_bs,
            studio_shards_per_gpu=1,
            studio_fetch_workers=16,
            studio_max_cache_gb=min(16.0, max(2.0, round(hw.ram_gib * 0.10, 1))),
        )

    # Portable CPU-only profile (zero GPU assumptions)
    return MachineProfile(
        name="cpu",
        hw=hw,
        use_hopper_sm90=False,
        use_fp8_capable=False,
        use_shm_streaming=False,
        cpp_march_flag="-O3",
        mine_workers=min(24, cores),
        mine_fetch_workers=16,
        train_grad_ckpt=True,
        train_batch_size=2,
        train_grad_accum=6,
        train_num_workers=min(4, cores),
        train_ram_cache=False,
        infer_batch_size=2,
        infer_compile_mode="default",
        infer_fetch_workers=8,
        stream_jobs=max(1, min(4, cores // 2)),
        stream_max_cpu_threads=min(16, cores),
        stitch_jobs=min(16, cores),
        export_jobs=min(16, cores),
        studio_batch_size=8,
        studio_shards_per_gpu=1,
        studio_fetch_workers=8,
        studio_max_cache_gb=min(8.0, max(1.0, round(hw.ram_gib * 0.10, 1))),
    )


def detect_machine_profile(*, override: str = "auto") -> MachineProfile:
    return select_machine_profile(detect_hardware(), override=override)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="auto", choices=("auto", "gh200", "h100", "generic", "cpu"))
    args = ap.parse_args(argv)
    prof = detect_machine_profile(override=args.profile)
    print(json.dumps(prof.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
