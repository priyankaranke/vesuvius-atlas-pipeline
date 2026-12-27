#!/usr/bin/env python3
"""Batched GPU-resident 2-vx Rotation-Invariant 13-Direction Affinity Inference Engine.

Tiles `128^3` L0 blocks (`stride=96` default => `64^3` 2-vx tiles with `stride=48`,
`border_crop_2vx=2`) using `SurfaceEmbed2vx` (BF16, `bs=16`), computes the 13 canonical
half-neighborhood affinities `a_k(p) = exp(-||e(p) - e(p+Δ_k)||^2 / (2*sigma^2))`
(100% invariant to per-tile embedding rotations/translations!), and Hann-blends them
into a resumable Zarr v2 store `affinity: uint8 (13, Z//2, Y//2, X//2)`.

Reuses `stage1_infer/tiling.py` & `stage1_infer/zarr_io.py` so global tile grids,
S3 prefetch, L4 empty-air skipping, and macro-tile seam invariance match Stage 1!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

STAGE1_DIR = Path(__file__).resolve().parent.parent / "stage1_infer"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from constants import AFFINITY_OFFSETS_ZYX, DEFAULT_AFFINITY_SIGMA, DEFAULT_EMBED_DIM
from model_embed import compute_13dir_affinities, load_surface_embed_model
from tiling import dynamic_fetch_bounds, make_3d_blend_weight
from zarr_io import ZarrCTReader

DEFAULT_SCAN_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0"
)
PRESETS = {
    "calibration": (12160, 12800, 3200, 4480, 3200, 4480),
    "demo_slab": (9600, 15360, 1280, 7680, 1664, 7040),
    "full_scroll": (768, 18816, 0, 8192, 0, 8384),
}


class AffinityRollingAccumulator:
    """GPU/CPU ring-buffer accumulator for 13-channel 2-vx Hann-blended affinities."""

    def __init__(
        self,
        core_bbox_l0: Tuple[int, int, int, int, int, int],
        vol_shape_l0: Tuple[int, int, int],
        *,
        tile_size_l0: int = 128,
        stride_l0: int = 96,
        border_crop_l0: int = 4,
        chunk_z_2vx: int = 64,
        ct_threshold: int = 5,
        band_gate: int = 10,
        accum_device: torch.device,
    ) -> None:
        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = [v // 2 for v in core_bbox_l0]
        self.vol_shape_2vx = tuple(v // 2 for v in vol_shape_l0)
        self.tile_2vx = tile_size_l0 // 2
        self.stride_2vx = stride_l0 // 2
        self.border_2vx = max(1, border_crop_l0 // 2)  # >= 1 guarantees in-tile neighbor support
        self.chunk_z_2vx = int(chunk_z_2vx)
        self.ct_threshold = int(ct_threshold)
        self.band_gate = int(band_gate)
        self.dev = accum_device

        self.sy = self.y1 - self.y0
        self.sx = self.x1 - self.x0
        self.z_buf = self.chunk_z_2vx + self.tile_2vx  # 128 -> only 2.9 GB at block_yx=1280!

        self.aff_sum = torch.zeros((13, self.z_buf, self.sy, self.sx), dtype=torch.float32, device=self.dev)
        self.w_sum = torch.zeros((self.z_buf, self.sy, self.sx), dtype=torch.float32, device=self.dev)
        self.slot_z = np.full(self.z_buf, -1, dtype=np.int64)

        self.next_flush_z = self.z0
        self.last_tz2 = -1
        self._w_cache: dict[Tuple[bool, ...], Tuple[torch.Tensor, int, int]] = {}

    def reset(self, core_bbox_l0: Tuple[int, int, int, int, int, int]) -> None:
        """Reuse existing GPU/CPU ring-buffer tensors for a new macro-tile of identical `(sy, sx)`."""
        z0, z1, y0, y1, x0, x1 = [v // 2 for v in core_bbox_l0]
        if (y1 - y0) != self.sy or (x1 - x0) != self.sx:
            raise ValueError(
                f"Cannot reset AffinityRollingAccumulator from ({self.sy}, {self.sx}) "
                f"to ({y1 - y0}, {x1 - x0})"
            )
        dirty = np.flatnonzero(self.slot_z >= 0)
        if dirty.size > 0:
            if dirty.size == self.z_buf:
                self.aff_sum.zero_()
                self.w_sum.zero_()
            else:
                idx_t = torch.from_numpy(dirty).to(self.dev)
                self.aff_sum.index_fill_(1, idx_t, 0.0)
                self.w_sum.index_fill_(0, idx_t, 0.0)
            self.slot_z[:] = -1
        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = z0, z1, y0, y1, x0, x1
        self.next_flush_z = self.z0
        self.last_tz2 = -1

    def _get_weight(self, tz2: int, ty2: int, tx2: int) -> Tuple[torch.Tensor, int, int]:
        flags = (
            tz2 == 0,
            tz2 + self.tile_2vx >= self.vol_shape_2vx[0],
            ty2 == 0,
            ty2 + self.tile_2vx >= self.vol_shape_2vx[1],
            tx2 == 0,
            tx2 + self.tile_2vx >= self.vol_shape_2vx[2],
        )
        cached = self._w_cache.get(flags)
        if cached is None:
            w_np = make_3d_blend_weight(
                self.tile_2vx, self.stride_2vx, self.border_2vx, touch_flags=flags
            )
            nz_rows = np.flatnonzero(w_np.reshape(w_np.shape[0], -1).any(axis=1))
            r0, r1 = int(nz_rows[0]), int(nz_rows[-1]) + 1
            cached = (torch.from_numpy(w_np).to(self.dev, dtype=torch.float32), r0, r1)
            self._w_cache[flags] = cached
        return cached

    @torch.inference_mode()
    def add_tile(self, tz_l0: int, ty_l0: int, tx_l0: int, aff_13: torch.Tensor) -> None:
        tz2, ty2, tx2 = tz_l0 // 2, ty_l0 // 2, tx_l0 // 2
        if tz2 < self.last_tz2:
            raise ValueError("Tiles must arrive in non-decreasing tz order")
        self.last_tz2 = tz2

        w_full, wz_lo, wz_hi = self._get_weight(tz2, ty2, tx2)
        gz0 = max(tz2 + wz_lo, self.z0)
        gz1 = min(tz2 + wz_hi, self.z1)
        gy0 = max(ty2, self.y0)
        gy1 = min(ty2 + self.tile_2vx, self.y1)
        gx0 = max(tx2, self.x0)
        gx1 = min(tx2 + self.tile_2vx, self.x1)
        if gz0 >= gz1 or gy0 >= gy1 or gx0 >= gx1:
            return

        lz0, lz1 = gz0 - tz2, gz1 - tz2
        ly0, ly1 = gy0 - ty2, gy1 - ty2
        lx0, lx1 = gx0 - tx2, gx1 - tx2

        w = w_full[lz0:lz1, ly0:ly1, lx0:lx1]
        a = aff_13[:, lz0:lz1, ly0:ly1, lx0:lx1].to(self.dev, dtype=torch.float32)

        dy0, dy1 = gy0 - self.y0, gy1 - self.y0
        dx0, dx1 = gx0 - self.x0, gx1 - self.x0

        z_indices = np.arange(gz0, gz1, dtype=np.int64)
        slots = z_indices % self.z_buf
        existing = self.slot_z[slots]
        bad = (existing != -1) & (existing != z_indices)
        if bad.any():
            raise RuntimeError(f"Ring overwrite at z2={z_indices[bad][0]}")
        self.slot_z[slots] = z_indices

        s_start = int(slots[0])
        length = len(slots)
        first_len = min(length, self.z_buf - s_start)
        segs = [(slice(s_start, s_start + first_len), slice(0, first_len))]
        if first_len < length:
            segs.append((slice(0, length - first_len), slice(first_len, length)))

        for dst_s, src_s in segs:
            ws = w[src_s]
            self.w_sum[dst_s, dy0:dy1, dx0:dx1].add_(ws)
            self.aff_sum[:, dst_s, dy0:dy1, dx0:dx1].add_(a[:, src_s] * ws[None])

    @torch.inference_mode()
    def flush_ready(
        self,
        next_tz_l0: Optional[int],
        fg_mask_provider,
        write_callback,
        *,
        skip_empty_d2h: bool = False,
        gpu_write_callback=None,
    ) -> int:
        flushed = 0
        next_tz2 = None if next_tz_l0 is None else (next_tz_l0 // 2)
        while self.next_flush_z < self.z1:
            cz0 = self.next_flush_z
            next_b = self.z0 + (((cz0 - self.z0) // self.chunk_z_2vx) + 1) * self.chunk_z_2vx
            cz1 = min(self.z1, next_b)
            if next_tz2 is not None:
                eff_lo = 0 if next_tz2 == 0 else (next_tz2 + self.border_2vx)
                if eff_lo < cz1:
                    break

            dz = cz1 - cz0
            z_indices = np.arange(cz0, cz1, dtype=np.int64)
            slots_np = z_indices % self.z_buf
            s_start = int(slots_np[0])
            if s_start + dz <= self.z_buf:
                sl = slice(s_start, s_start + dz)
                w = self.w_sum[sl]
                asum = self.aff_sum[:, sl]
                clear_slices = [sl]
            else:
                slots_t = torch.from_numpy(slots_np).to(self.dev)
                w = self.w_sum.index_select(0, slots_t)
                asum = self.aff_sum.index_select(1, slots_t)
                first_len = self.z_buf - s_start
                clear_slices = [slice(s_start, self.z_buf), slice(0, dz - first_len)]

            fg_mask_in = fg_mask_provider(cz0, cz1)
            has_any = False
            out_u8 = None
            if fg_mask_in is not None:
                if isinstance(fg_mask_in, torch.Tensor):
                    fg_t = fg_mask_in.to(self.dev, dtype=torch.bool, non_blocking=True)
                else:
                    fg_t = torch.from_numpy(np.ascontiguousarray(fg_mask_in)).to(self.dev, dtype=torch.bool)
                valid = fg_t & (w > 1e-8)
                has_any = bool(valid.any().item())
                if has_any:
                    out_u8 = torch.zeros((13, dz, self.sy, self.sx), dtype=torch.uint8, device=self.dev)
                    inv_w = torch.where(valid, 1.0 / torch.clamp(w, min=1e-8), torch.zeros_like(w))
                    prob = asum * inv_w[None]
                    q = torch.round(prob * 255.0).clamp(0.0, 255.0).to(torch.uint8)
                    out_u8 = torch.where(valid[None], q, out_u8)

            for cs in clear_slices:
                self.w_sum[cs].zero_()
                self.aff_sum[:, cs].zero_()
            self.slot_z[slots_np] = -1

            if not has_any and skip_empty_d2h:
                if gpu_write_callback is not None:
                    gpu_write_callback(cz0, cz1, None)
                elif write_callback is not None:
                    write_callback(cz0, cz1, None)
            else:
                if out_u8 is None:
                    out_u8 = torch.zeros((13, dz, self.sy, self.sx), dtype=torch.uint8, device=self.dev)
                if gpu_write_callback is not None:
                    gpu_write_callback(cz0, cz1, out_u8)
                elif write_callback is not None:
                    write_callback(cz0, cz1, out_u8.cpu().numpy())

            self.next_flush_z = cz1
            flushed += dz
        return flushed


class AffinityZarrWriter:
    """Resumable Zarr v2 writer for `(13, Z//2, Y//2, X//2)` uint8 rotation-invariant affinities."""

    def __init__(
        self,
        out_path: str | Path,
        *,
        bbox_l0: Tuple[int, int, int, int, int, int],
        metadata: Dict,
        chunk_2vx: int = 64,
        resume: bool = True,
        clevel: int = 3,
        write_empty_chunks: bool = True,
        write_workers: int = 1,
    ) -> None:
        import zarr
        from numcodecs import Blosc

        self.root_path = Path(out_path)
        self.bbox_l0 = tuple(int(v) for v in bbox_l0)
        z0, z1, y0, y1, x0, x1 = self.bbox_l0
        self.z0_2, self.y0_2, self.x0_2 = z0 // 2, y0 // 2, x0 // 2
        self.shape_2vx = ((z1 - z0) // 2, (y1 - y0) // 2, (x1 - x0) // 2)
        self.chunk_2vx = int(chunk_2vx)
        self.write_workers = max(1, int(write_workers))
        self._write_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.write_workers)
            if self.write_workers > 1
            else None
        )
        self.state_path = self.root_path / ".completed_macro_tiles.json"

        self.provenance = {
            "schema_version": 1,
            "bbox_zyx": list(self.bbox_l0),
            "z0": z0, "y0": y0, "x0": x0,
            "z1": z1, "y1": y1, "x1": x1,
            "shape_l0_zyx": [z1 - z0, y1 - y0, x1 - x0],
            "shape_2vx_zyx": list(self.shape_2vx),
            "scale": 2,
            "scale_factor": 2,
            "offsets_zyx": [list(o) for o in AFFINITY_OFFSETS_ZYX],
            "chunk_2vx": int(chunk_2vx),
            **metadata,
        }
        self.config_hash = hashlib.sha256(
            json.dumps(self.provenance, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        exists = (self.root_path / ".zgroup").exists()
        self._existed_on_open = exists
        if exists and not resume:
            raise FileExistsError(f"Output exists: {self.root_path} (pass --resume)")

        self.root_path.mkdir(parents=True, exist_ok=True)
        store = zarr.DirectoryStore(str(self.root_path))
        self.group = zarr.open_group(store=store, mode="a")
        if exists:
            if self.group.attrs.get("config_hash") not in (None, self.config_hash):
                raise ValueError("Config mismatch on resume; use a new output path.")
            self.affinity = self.group["affinity"]
        else:
            sz2, sy2, sx2 = self.shape_2vx
            comp = Blosc(cname="zstd", clevel=int(clevel), shuffle=Blosc.BITSHUFFLE)
            self.affinity = self.group.create_dataset(
                "affinity",
                shape=(13, sz2, sy2, sx2),
                chunks=(13, chunk_2vx, chunk_2vx, chunk_2vx),
                dtype="u1",
                fill_value=0,
                compressor=comp,
                dimension_separator="/",
                write_empty_chunks=bool(write_empty_chunks),
            )
            self.group.attrs.update({**self.provenance, "config_hash": self.config_hash})

        self.completed: set[str] = set()
        if self.state_path.exists():
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            if saved.get("config_hash") == self.config_hash:
                self.completed = set(saved.get("completed", []))

    @staticmethod
    def tile_key(bbox) -> str:
        return "_".join(str(v) for v in bbox)

    def is_completed(self, bbox) -> bool:
        return self.tile_key(bbox) in self.completed

    def mark_completed(self, bbox) -> None:
        self.completed.add(self.tile_key(bbox))
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"config_hash": self.config_hash, "completed": sorted(self.completed)}, indent=2))
        os.replace(tmp, self.state_path)

    def _clear_empty_region_2vx(
        self, lz0: int, lz1: int, ly0: int, ly1: int, lx0: int, lx1: int
    ) -> None:
        if not self._existed_on_open:
            return
        ch = self.chunk_2vx
        aligned = (
            lz0 % ch == 0 and ly0 % ch == 0 and lx0 % ch == 0
            and (lz1 % ch == 0 or lz1 == self.shape_2vx[0])
            and (ly1 % ch == 0 or ly1 == self.shape_2vx[1])
            and (lx1 % ch == 0 or lx1 == self.shape_2vx[2])
        )
        if aligned:
            for cz in range(lz0 // ch, (lz1 - 1) // ch + 1):
                for cy in range(ly0 // ch, (ly1 - 1) // ch + 1):
                    for cx in range(lx0 // ch, (lx1 - 1) // ch + 1):
                        p = self.root_path / "affinity" / "0" / str(cz) / str(cy) / str(cx)
                        try:
                            p.unlink()
                        except FileNotFoundError:
                            pass
        else:
            dz, dy, dx = lz1 - lz0, ly1 - ly0, lx1 - lx0
            self.affinity[:, lz0:lz1, ly0:ly1, lx0:lx1] = np.zeros((13, dz, dy, dx), dtype=np.uint8)

    def clear_macro_tile(self, bbox_l0: Tuple[int, int, int, int, int, int]) -> None:
        gz0, gz1, gy0, gy1, gx0, gx1 = [v // 2 for v in bbox_l0]
        self._clear_empty_region_2vx(
            gz0 - self.z0_2, gz1 - self.z0_2,
            gy0 - self.y0_2, gy1 - self.y0_2,
            gx0 - self.x0_2, gx1 - self.x0_2,
        )

    def write_strip_2vx(
        self,
        gz0_2: int, gz1_2: int,
        gy0_2: int, gy1_2: int,
        gx0_2: int, gx1_2: int,
        arr: Optional[np.ndarray],
    ) -> None:
        lz0, lz1 = gz0_2 - self.z0_2, gz1_2 - self.z0_2
        ly0, ly1 = gy0_2 - self.y0_2, gy1_2 - self.y0_2
        lx0, lx1 = gx0_2 - self.x0_2, gx1_2 - self.x0_2
        if arr is None:
            self._clear_empty_region_2vx(lz0, lz1, ly0, ly1, lx0, lx1)
            return

        ch = self.chunk_2vx
        if self._write_pool is not None and (ly0 % ch == 0) and (ly1 - ly0) > ch:
            y_bands = [(y, min(ly1, y + ch)) for y in range(ly0, ly1, ch)]

            def _write_y(yb: Tuple[int, int]) -> None:
                ya, yb_end = yb
                sa, sb = ya - ly0, yb_end - ly0
                self.affinity[:, lz0:lz1, ya:yb_end, lx0:lx1] = arr[:, :, sa:sb, :]

            futs = [self._write_pool.submit(_write_y, yb) for yb in y_bands]
            for f in futs:
                f.result()
        else:
            self.affinity[:, lz0:lz1, ly0:ly1, lx0:lx1] = arr

    def close(self) -> None:
        if self._write_pool is not None:
            self._write_pool.shutdown(wait=True)
            self._write_pool = None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head-checkpoint", required=True, help="Trained embed2vx_best.pt checkpoint")
    p.add_argument("--output", required=True, help="Output Stage 1B affinity Zarr v2 directory")
    p.add_argument("--scan-url", default=DEFAULT_SCAN_URL)
    p.add_argument("--scroll", default="PHerc0257")
    p.add_argument("--voxel-um", type=float, default=9.362)
    p.add_argument("--preset", choices=sorted(PRESETS), default=None)
    p.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p.add_argument("--stage1-zarr", default=None, help="Optional Stage 1 Zarr to gate affinity by band_half >= band_gate")
    p.add_argument("--band-gate", type=int, default=10, help="Gate affinity to 0 where 2x2x2 max(band) < band_gate")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")
    p.add_argument("--sigma", type=float, default=DEFAULT_AFFINITY_SIGMA)
    p.add_argument("--stride", type=int, default=96)
    p.add_argument("--border-crop", type=int, default=4)
    p.add_argument("--slab-z", type=int, default=1920)
    p.add_argument("--block-yx", type=int, default=1920)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--ct-threshold", type=int, default=5)
    p.add_argument("--min-fg-voxels", type=int, default=64)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    bbox = tuple(args.bbox) if args.bbox is not None else PRESETS[args.preset]
    assert all(v % 2 == 0 for v in bbox), f"BBox must be even-aligned for 2-vx grid: {bbox}"

    reader = ZarrCTReader(args.scan_url, ct_threshold=args.ct_threshold, use_l4_mask=True)
    vol_shape = reader.shape

    stage1_band = None
    s1_origin = (0, 0, 0)
    if args.stage1_zarr:
        import zarr
        g1 = zarr.open_group(args.stage1_zarr, mode="r")
        stage1_band = g1["band"]
        s1_origin = (int(g1.attrs["z0"]), int(g1.attrs["y0"]), int(g1.attrs["x0"]))

    z0, z1, y0, y1, x0, x1 = bbox
    macro_tiles = [
        (mz0, min(z1, mz0 + args.slab_z), my0, min(y1, my0 + args.block_yx), mx0, min(x1, mx0 + args.block_yx))
        for mz0 in range(z0, z1, args.slab_z)
        for my0 in range(y0, y1, args.block_yx)
        for mx0 in range(x0, x1, args.block_yx)
    ]

    writer = AffinityZarrWriter(
        args.output,
        bbox_l0=bbox,
        resume=args.resume,
        metadata={
            "scroll": args.scroll,
            "scan_url": args.scan_url,
            "voxel_um": args.voxel_um,
            "sigma": args.sigma,
            "affinity_sigma": args.sigma,
            "embed_dim": DEFAULT_EMBED_DIM,
            "embed_checkpoint": str(args.head_checkpoint),
            "band_gate": args.band_gate if stage1_band is not None else 0,
            "tile_size": 128,
            "stride": args.stride,
            "border_crop": args.border_crop,
        },
    )

    todo = []
    for mt in macro_tiles:
        if writer.is_completed(mt):
            continue
        fb, axes = dynamic_fetch_bounds(mt, vol_shape, 128, args.stride, args.border_crop)
        if not reader.region_might_have_fg(*fb):
            writer.mark_completed(mt)
            continue
        todo.append((mt, fb, axes))

    print(f"[stage1b:aff] Remaining macro-tiles={len(todo)}/{len(macro_tiles)} | output={args.output}", flush=True)
    if not todo:
        return 0

    device = torch.device(args.device)
    model = load_surface_embed_model(
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
    ).eval()

    t_wall0 = time.perf_counter()

    def _fetch(fb):
        ts = time.perf_counter()
        return reader.fetch_block(*fb, workers=args.workers), time.perf_counter() - ts

    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        next_fut = prefetcher.submit(_fetch, todo[0][1])

        for idx, (mt, fb, (zs, ys, xs)) in enumerate(todo):
            ct_block, fetch_s = next_fut.result()
            if idx + 1 < len(todo):
                next_fut = prefetcher.submit(_fetch, todo[idx + 1][1])

            t0 = time.perf_counter()
            mz0, mz1, my0, my1, mx0, mx1 = mt
            fz0, fz1, fy0, fy1, fx0, fx1 = fb
            acc = AffinityRollingAccumulator(
                mt, vol_shape,
                tile_size_l0=128, stride_l0=args.stride, border_crop_l0=args.border_crop,
                chunk_z_2vx=64, ct_threshold=args.ct_threshold, band_gate=args.band_gate,
                accum_device=device,
            )

            zarr_pool = ThreadPoolExecutor(max_workers=1)
            pending = []

            def _fg_provider(cz0_2: int, cz1_2: int) -> np.ndarray:
                lz0, lz1 = cz0_2 * 2 - fz0, cz1_2 * 2 - fz0
                ly0, ly1 = my0 - fy0, my1 - fy0
                lx0, lx1 = mx0 - fx0, mx1 - fx0
                sub = ct_block[lz0:lz1, ly0:ly1, lx0:lx1]
                # 2x2x2 max-pool CT > threshold
                dz2, dy2, dx2 = sub.shape[0] // 2, sub.shape[1] // 2, sub.shape[2] // 2
                ct_max = sub.reshape(dz2, 2, dy2, 2, dx2, 2).max(axis=(1, 3, 5))
                fg = ct_max > args.ct_threshold
                if stage1_band is not None and args.band_gate > 0:
                    bz0, bz1 = cz0_2 * 2 - s1_origin[0], cz1_2 * 2 - s1_origin[0]
                    by0, by1 = my0 - s1_origin[1], my1 - s1_origin[1]
                    bx0, bx1 = mx0 - s1_origin[2], mx1 - s1_origin[2]
                    bsub = np.asarray(stage1_band[bz0:bz1, by0:by1, bx0:bx1])
                    bmax = bsub.reshape(dz2, 2, dy2, 2, dx2, 2).max(axis=(1, 3, 5))
                    fg &= (bmax >= args.band_gate)
                return fg

            def _write_cb(cz0_2: int, cz1_2: int, arr_u8: np.ndarray) -> None:
                while len(pending) >= 2:
                    pending.pop(0).result()
                pending.append(
                    zarr_pool.submit(
                        writer.write_strip_2vx, cz0_2, cz1_2, my0 // 2, my1 // 2, mx0 // 2, mx1 // 2, arr_u8
                    )
                )

            batch_coords: List[Tuple[int, int, int]] = []
            batch_buf = np.empty((args.batch_size, 128, 128, 128), dtype=np.uint8)
            ran = 0

            def _flush_batch():
                nonlocal ran
                b = len(batch_coords)
                if b == 0:
                    return
                t_in = torch.from_numpy(np.ascontiguousarray(batch_buf[:b])).to(device, non_blocking=True)
                with torch.inference_mode():
                    if not args.no_bf16 and device.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            emb = model(t_in)
                    else:
                        emb = model(t_in)
                    aff = compute_13dir_affinities(emb, sigma=args.sigma)
                for i_b, (ctz, cty, ctx) in enumerate(batch_coords):
                    acc.add_tile(ctz, cty, ctx, aff[i_b])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ran += b
                batch_coords.clear()

            try:
                for tz in zs:
                    if batch_coords and batch_coords[-1][0] < tz:
                        _flush_batch()
                    acc.flush_ready(tz, _fg_provider, _write_cb)
                    lz0 = tz - fz0
                    for ty in ys:
                        ly0 = ty - fy0
                        for tx in xs:
                            lx0 = tx - fx0
                            sub = ct_block[lz0 : lz0 + 128, ly0 : ly0 + 128, lx0 : lx0 + 128]
                            if sub.shape != (128, 128, 128):
                                sub = np.pad(sub, [(0, 128 - s) for s in sub.shape], mode="edge")
                            if int(np.count_nonzero(sub > args.ct_threshold)) < args.min_fg_voxels:
                                continue
                            batch_buf[len(batch_coords)] = sub
                            batch_coords.append((tz, ty, tx))
                            if len(batch_coords) == args.batch_size:
                                _flush_batch()
                _flush_batch()
                acc.flush_ready(None, _fg_provider, _write_cb)
                for fut in pending:
                    fut.result()
            finally:
                zarr_pool.shutdown(wait=True)
                del acc
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            writer.mark_completed(mt)
            del ct_block
            dt = time.perf_counter() - t0
            el = time.perf_counter() - t_wall0
            eta = (el / (idx + 1)) * (len(todo) - idx - 1)
            print(
                f"[stage1b:aff] [{idx+1}/{len(todo)}] mt={mt} | fetch={fetch_s:.1f}s proc={dt:.1f}s "
                f"| tiles={ran} ({ran/max(dt,1e-6):.1f} blk/s) | elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                flush=True,
            )

    print(f"[stage1b:aff] DONE in {(time.perf_counter() - t_wall0)/60:.2f} min -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
