"""End-to-end C++ Volume Cartographer (`vc_gen_normalgrids` + `vc_grow_seg_from_seed`)
baseline runner on `atlas-mini-h` Stage 1 probability Zarr volumes.

Produces dashboard-native & Studio-ink-ready outputs under `<out>/export/`:
  - `tifxyz/feuille_XXX.tifxyz/{x.tif, y.tif, z.tif, mask.tif, meta.json}`
    (shifted back to exact global scroll L0 coordinates `+(x0, y0, z0)`!)
  - `meshes/feuille_XXX.obj`
  - `bundled_feuilles.ply` (vertex-colored, ready for `dashboard_server.py` 3D viewer)
  - `renders/view_{frame068,frame066,side}.png`
  - `unwraps/unwrap_feuille_XXX{_seams}.png` (top-N CT L0 textured surface unwraps)
  - `export_manifest.json` (100% schema parity with `stage2_stitch/export_and_render.py`
    so `run_studio_on_feuilles.py` and `http://localhost:8910` auto-discover it!)

Zero-extra-disk OME-Zarr adapter:
  - If `vc_gen_normalgrids` supports `--threshold`, hardlinks (`os.link`) every chunk of
    `<stage1_zarr>/band/` into `<out>/ome_band.zarr/0/` at ZERO extra disk cost.
  - If the installed `vc_gen_normalgrids` binary lacks `--threshold` (legacy `>0` binary
    behavior), creates a compact zstd-compressed zero-suppressed Zarr where voxels
    `< band_thr_u8` are zeroed while preserving smooth probabilities `>= band_thr_u8`
    for `vc_grow_seg_from_seed` trilinear sampling (`>= 128`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree
import tifffile

# Reuse Stage 2's verified VC3D tifxyz, PLY/OBJ, 3D render, and CT unwrap utilities
_STAGE2_DIR = Path(__file__).resolve().parent.parent / "stage2_stitch"
if str(_STAGE2_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE2_DIR))

from export_and_render import (  # noqa: E402
    _feuille_color_rgb,
    render_ct_unwrap,
    render_mesh_view,
    save_vc3d_tifxyz,
    write_bundled_ply,
    write_single_obj,
)
from io_utils import open_ct_source  # noqa: E402


# ---------------------------------------------------------------------------
# Host <-> Container Path Translation & Command Runner
# ---------------------------------------------------------------------------


class ToolRunner:
    """Runs `vc_*` C++ binaries either inside Docker (GH200 ARM64) or natively (tests)."""

    def __init__(
        self,
        docker_image: Optional[str] = "first-letters-grow-optimized:canonical-v2",
        docker_cmd: str = "sudo -n docker",
        host_mount_root: Optional[str | Path] = "/home/ubuntu/qual-reverse-eng",
        container_mount_root: str = "/work",
        bin_dir: Optional[str | Path] = None,
    ) -> None:
        self.docker_image = docker_image
        self.docker_cmd = shlex.split(docker_cmd) if docker_cmd else ["docker"]
        self.host_mount_root = Path(host_mount_root).resolve() if host_mount_root else None
        self.container_mount_root = container_mount_root.rstrip("/")
        self.bin_dir = Path(bin_dir).resolve() if bin_dir else None

    def to_tool_path(self, host_path: str | Path) -> str:
        p = Path(host_path).resolve()
        if not self.docker_image:
            return str(p)
        if self.host_mount_root is None:
            raise ValueError("host_mount_root is required when using docker_image")
        try:
            rel = p.relative_to(self.host_mount_root)
        except ValueError as e:
            raise ValueError(
                f"Path {p} is outside --host-mount-root {self.host_mount_root}"
            ) from e
        return f"{self.container_mount_root}/{rel.as_posix()}"

    def build_cmd(
        self,
        binary: str,
        args: Sequence[str],
        omp_threads: Optional[int] = None,
        container_name: Optional[str] = None,
    ) -> List[str]:
        if not self.docker_image:
            bin_path = str(self.bin_dir / binary) if self.bin_dir else binary
            return [bin_path, *args]
        uid = os.getuid()
        gid = os.getgid()
        cmd = [
            *self.docker_cmd,
            "run",
            "--rm",
        ]
        if container_name:
            cmd.extend(["--name", container_name])
        cmd.extend([
            "-u",
            f"{uid}:{gid}",
            "-v",
            f"{self.host_mount_root}:{self.container_mount_root}",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
        ])
        if omp_threads is not None and omp_threads > 0:
            cmd.extend(["-e", f"OMP_NUM_THREADS={int(omp_threads)}"])
        cmd.append(self.docker_image)
        cmd.append(binary)
        cmd.extend(args)
        return cmd

    def _force_rm_container(self, container_name: str) -> None:
        """Stop and remove a timed-out or interrupted Docker container so it never leaks."""
        if not self.docker_image or not container_name:
            return
        try:
            subprocess.run(
                [*self.docker_cmd, "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
        except Exception:
            pass

    def run(
        self,
        binary: str,
        args: Sequence[str],
        omp_threads: Optional[int] = None,
        timeout: Optional[int] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        cname = f"vcgrow_{os.getpid()}_{uuid.uuid4().hex[:8]}" if self.docker_image else None
        cmd = self.build_cmd(binary, args, omp_threads=omp_threads, container_name=cname)
        env = None
        if not self.docker_image:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
            if omp_threads is not None and omp_threads > 0:
                env["OMP_NUM_THREADS"] = str(int(omp_threads))
        try:
            return subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                check=check,
            )
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if cname:
                self._force_rm_container(cname)
            raise

    def supports_flag(self, binary: str, flag: str, subcmd: Optional[str] = None) -> bool:
        probe_args = ([subcmd] if subcmd else []) + ["--help"]
        try:
            res = self.run(binary, probe_args, timeout=30, check=False)
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            return flag in combined
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Stage 1 Zarr Metadata & Zero-Extra-Disk OME-Zarr Wrapper
# ---------------------------------------------------------------------------


def read_stage1_meta(stage1_zarr: str | Path) -> Dict[str, Any]:
    """Read Stage 1 Zarr v2 root `.zattrs` + `band/.zarray` without requiring `zarr`."""
    zroot = Path(stage1_zarr).resolve()
    attrs_path = zroot / ".zattrs"
    band_zarray_path = zroot / "band" / ".zarray"
    if not band_zarray_path.exists():
        raise FileNotFoundError(f"Expected Stage 1 band/.zarray at {band_zarray_path}")
    attrs = json.loads(attrs_path.read_text(encoding="utf-8")) if attrs_path.exists() else {}
    band_meta = json.loads(band_zarray_path.read_text(encoding="utf-8"))
    shape_zyx = [int(v) for v in band_meta["shape"]]
    chunks_zyx = [int(v) for v in band_meta["chunks"]]

    if "bbox_zyx" in attrs:
        b = attrs["bbox_zyx"]
        origin_zyx = [int(b[0]), int(b[2]), int(b[4])]
    else:
        origin_zyx = [int(attrs.get("z0", 0)), int(attrs.get("y0", 0)), int(attrs.get("x0", 0))]

    voxel_um = float(attrs.get("voxel_um", attrs.get("voxelsize", 9.362)))
    scan_url = attrs.get("scan_url") or attrs.get("ct_url")
    return {
        "zarr_root": str(zroot),
        "shape_zyx": shape_zyx,
        "chunks_zyx": chunks_zyx,
        "origin_zyx": origin_zyx,
        "voxel_um": voxel_um,
        "scan_url": scan_url,
        "band_zarray": band_meta,
        "attrs": attrs,
    }


def _write_ome_root_metadata(ome_dir: Path, shape_zyx: Sequence[int], voxel_um: float, name: str) -> None:
    """Write OME-Zarr v0.4 `.zgroup`, `.zattrs`, and VC3D `meta.json`."""
    (ome_dir / ".zgroup").write_text('{"zarr_format": 2}\n', encoding="utf-8")
    ome_attrs = {
        "multiscales": [
            {
                "version": "0.4",
                "name": name,
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [1.0, 1.0, 1.0]}
                        ],
                    }
                ],
            }
        ]
    }
    (ome_dir / ".zattrs").write_text(json.dumps(ome_attrs, indent=2) + "\n", encoding="utf-8")
    vc_meta = {
        "name": name,
        "type": "vol",
        "format": "zarr",
        "uuid": name,
        "voxelsize": float(voxel_um),
        "slices": int(shape_zyx[0]),
        "height": int(shape_zyx[1]),
        "width": int(shape_zyx[2]),
    }
    (ome_dir / "meta.json").write_text(json.dumps(vc_meta, indent=2) + "\n", encoding="utf-8")


def prepare_ome_zarr_hardlink(stage1_zarr: str | Path, ome_dir: str | Path, verbose: bool = True) -> Path:
    """Wrap `<stage1_zarr>/band/` as `<ome_dir>/0/` using zero-extra-disk `os.link()`."""
    meta = read_stage1_meta(stage1_zarr)
    src_band = Path(stage1_zarr).resolve() / "band"
    ome_p = Path(ome_dir).resolve()
    lvl0 = ome_p / "0"
    ome_p.mkdir(parents=True, exist_ok=True)
    _write_ome_root_metadata(ome_p, meta["shape_zyx"], meta["voxel_um"], ome_p.name)

    marker = ome_p / ".hardlink_complete.json"
    if marker.exists() and (lvl0 / ".zarray").exists():
        if verbose:
            print(f"[vcgrow] reusing existing hardlinked OME-Zarr -> {ome_p}", flush=True)
        return ome_p

    t0 = time.perf_counter()
    n_linked = 0
    for dirpath, dirnames, filenames in os.walk(src_band):
        rel_dir = Path(dirpath).relative_to(src_band)
        dst_dir = lvl0 / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            src_f = Path(dirpath) / fname
            dst_f = dst_dir / fname
            if dst_f.exists():
                continue
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)
            n_linked += 1

    marker.write_text(
        json.dumps({"source": str(src_band), "n_linked": n_linked, "mode": "hardlink"}, indent=2) + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(
            f"[vcgrow] prepared hardlinked OME-Zarr ({n_linked:,} files, 0 extra disk) "
            f"in {time.perf_counter() - t0:.2f}s -> {ome_p}",
            flush=True,
        )
    return ome_p


def prepare_ome_zarr_thresholded(
    stage1_zarr: str | Path,
    ome_dir: str | Path,
    thr_u8: int = 128,
    workers: int = 8,
    verbose: bool = True,
) -> Path:
    """Create a compact zstd-compressed zero-suppressed OME-Zarr (`band >= thr_u8 ? band : 0`).

    Used automatically when `vc_gen_normalgrids` lacks `--threshold` so inter-sheet
    probabilities (`1..thr_u8-1`) are strictly zero while surface ridges keep smooth
    probabilities (`thr_u8..255`) for `vc_grow_seg_from_seed` trilinear sampling.
    """
    import zarr
    import numcodecs

    meta = read_stage1_meta(stage1_zarr)
    ome_p = Path(ome_dir).resolve()
    marker = ome_p / ".thresholded_complete.json"
    if marker.exists():
        m = json.loads(marker.read_text(encoding="utf-8"))
        if int(m.get("thr_u8", -1)) == int(thr_u8) and (ome_p / "0" / ".zarray").exists():
            if verbose:
                print(f"[vcgrow] reusing thresholded OME-Zarr (thr={thr_u8}) -> {ome_p}", flush=True)
            return ome_p

    t0 = time.perf_counter()
    ome_p.mkdir(parents=True, exist_ok=True)
    _write_ome_root_metadata(ome_p, meta["shape_zyx"], meta["voxel_um"], ome_p.name)

    src_root = zarr.open(str(stage1_zarr), mode="r")
    src_band = src_root["band"]
    Z, Y, X = meta["shape_zyx"]
    cz, cy, cx = meta["chunks_zyx"]

    comp = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    dst_store = zarr.NestedDirectoryStore(str(ome_p))
    dst_root = zarr.open_group(store=dst_store, mode="a")
    if "0" in dst_root:
        del dst_root["0"]
    dst_arr = dst_root.create_dataset(
        "0",
        shape=(Z, Y, X),
        chunks=(cz, cy, cx),
        dtype="uint8",
        compressor=comp,
        fill_value=0,
    )

    # Enumerate only existing source chunks on disk (skips empty air instantly!)
    src_band_dir = Path(stage1_zarr).resolve() / "band"
    sep = meta["band_zarray"].get("dimension_separator", ".")
    chunk_coords: List[Tuple[int, int, int]] = []
    if sep == "/":
        for z_dir in sorted(src_band_dir.iterdir()):
            if not z_dir.is_dir() or not z_dir.name.isdigit():
                continue
            iz = int(z_dir.name)
            for y_dir in sorted(z_dir.iterdir()):
                if not y_dir.is_dir() or not y_dir.name.isdigit():
                    continue
                iy = int(y_dir.name)
                for x_file in sorted(y_dir.iterdir()):
                    if x_file.is_file() and x_file.name.isdigit():
                        chunk_coords.append((iz, iy, int(x_file.name)))
    else:
        for f in sorted(src_band_dir.iterdir()):
            if f.is_file() and not f.name.startswith("."):
                parts = f.name.split(".")
                if len(parts) == 3 and all(p.isdigit() for p in parts):
                    chunk_coords.append((int(parts[0]), int(parts[1]), int(parts[2])))

    def _proc_chunk(coord: Tuple[int, int, int]) -> int:
        iz, iy, ix = coord
        z0, z1 = iz * cz, min((iz + 1) * cz, Z)
        y0, y1 = iy * cy, min((iy + 1) * cy, Y)
        x0, x1 = ix * cx, min((ix + 1) * cx, X)
        blk = np.asarray(src_band[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        if int(blk.max()) < thr_u8:
            return 0
        out_blk = np.where(blk >= thr_u8, blk, np.uint8(0))
        dst_arr[z0:z1, y0:y1, x0:x1] = out_blk
        return 1

    n_written = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_proc_chunk, chunk_coords):
            n_written += res

    marker.write_text(
        json.dumps(
            {
                "source": str(stage1_zarr),
                "thr_u8": int(thr_u8),
                "n_src_chunks": len(chunk_coords),
                "n_written_chunks": n_written,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if verbose:
        print(
            f"[vcgrow] built zero-suppressed OME-Zarr (thr={thr_u8}, {n_written}/{len(chunk_coords)} chunks) "
            f"in {time.perf_counter() - t0:.2f}s -> {ome_p}",
            flush=True,
        )
    return ome_p


# ---------------------------------------------------------------------------
# Smart Stratified Ridge-Peak Seed Sampler (No Wasted Air Attempts!)
# ---------------------------------------------------------------------------


def sample_band_seeds(
    stage1_zarr: str | Path,
    max_seeds: int = 200,
    min_band_u8: int = 160,
    min_dist_vx: float = 120.0,
    border_margin: int = 48,
    xy_stride: int = 2,
    z_step: int = 64,
    verbose: bool = True,
) -> List[Tuple[float, float, float]]:
    """Sample spatially well-distributed local-peak seed points `(x, y, z)` in LOCAL
    Zarr coordinates directly from dense 2D XY slices of `band`.

    Because `atlas-mini-h` `band >= 160` ridges are only 2-4 vx thick, sampling dense
    XY slices (`xy_stride=2`) across spaced Z-planes (`z_step`) guarantees hitting every
    sheet while reading minimal Zarr chunks even on an 18k x 8k x 8k full scroll!
    """
    import zarr

    t0 = time.perf_counter()
    root = zarr.open(str(stage1_zarr), mode="r")
    band = root["band"]
    Z, Y, X = [int(v) for v in band.shape]

    z_lo = min(border_margin, max(0, Z // 6))
    z_hi = max(z_lo + 1, Z - z_lo)
    y_lo = min(border_margin, max(0, Y // 6))
    y_hi = max(y_lo + 1, Y - y_lo)
    x_lo = min(border_margin, max(0, X // 6))
    x_hi = max(x_lo + 1, X - x_lo)

    eff_z_step = max(16, int(z_step))
    n_planes = max(3, min(64, max(1, (z_hi - z_lo) // eff_z_step)))
    z_planes = np.unique(np.rint(np.linspace(z_lo, z_hi - 1, n_planes)).astype(np.int32))
    eff_xy_stride = max(1, int(xy_stride))

    # Extract top peaks per Z-plane (using 2D grid-cell bucketing so every sheet gets seeds!)
    cell_xy = max(16, int(round(min_dist_vx * 0.5)))
    cand_pts: List[Tuple[int, float, float, float]] = []
    for zp in z_planes.tolist():
        sl = np.asarray(band[zp, y_lo:y_hi:eff_xy_stride, x_lo:x_hi:eff_xy_stride], dtype=np.uint8)
        hits = np.argwhere(sl >= min_band_u8)
        if len(hits) == 0:
            continue
        vals = sl[hits[:, 0], hits[:, 1]]
        # Keep the single strongest voxel per `cell_xy x cell_xy` 2D cell on this Z-plane
        gy = (hits[:, 0] * eff_xy_stride) // cell_xy
        gx = (hits[:, 1] * eff_xy_stride) // cell_xy
        n_gx = int(gx.max()) + 1
        cell_keys = gy.astype(np.int64) * np.int64(n_gx) + gx.astype(np.int64)
        # Sort by (cell_key asc, val desc) and take first entry per cell
        order = np.lexsort((-vals, cell_keys))
        ck_s = cell_keys[order]
        first = np.empty(len(ck_s), dtype=bool)
        first[0] = True
        first[1:] = ck_s[1:] != ck_s[:-1]
        best_idx = order[first]
        for idx_b in best_idx.tolist():
            iy, ix = int(hits[idx_b, 0]), int(hits[idx_b, 1])
            cand_pts.append(
                (
                    int(vals[idx_b]),
                    float(x_lo + ix * eff_xy_stride),
                    float(y_lo + iy * eff_xy_stride),
                    float(zp),
                )
            )

    if not cand_pts:
        return []

    # Sort descending by band value with deterministic spatial tie-break, then greedy Poisson-disk spacing
    cand_pts.sort(key=lambda t: (-t[0], t[3], t[2], t[1]))
    chosen: List[Tuple[float, float, float]] = []
    min_d2 = float(min_dist_vx) ** 2
    chosen_arr = np.empty((0, 3), dtype=np.float32)

    for _, x, y, z in cand_pts:
        if len(chosen) >= max_seeds:
            break
        p = np.array([x, y, z], dtype=np.float32)
        if len(chosen_arr) > 0:
            d2 = np.sum((chosen_arr - p[None, :]) ** 2, axis=1)
            if float(d2.min()) < min_d2:
                continue
        # Refine onto exact peak voxel in a tiny 5x5x5 local neighborhood
        iz, iy, ix = int(round(z)), int(round(y)), int(round(x))
        p_z0, p_z1 = max(0, iz - 2), min(Z, iz + 3)
        p_y0, p_y1 = max(0, iy - 2), min(Y, iy + 3)
        p_x0, p_x1 = max(0, ix - 2), min(X, ix + 3)
        patch = np.asarray(band[p_z0:p_z1, p_y0:p_y1, p_x0:p_x1], dtype=np.uint8)
        flat_max = int(np.argmax(patch))
        dz, dy, dx = np.unravel_index(flat_max, patch.shape)
        rx, ry, rz = float(p_x0 + dx), float(p_y0 + dy), float(p_z0 + dz)
        chosen.append((rx, ry, rz))
        chosen_arr = np.vstack([chosen_arr, np.array([[rx, ry, rz]], dtype=np.float32)])

    if verbose:
        print(
            f"[vcgrow] sampled {len(chosen)} stratified band-peak seeds across {len(z_planes)} XY planes "
            f"(min_band={min_band_u8}, min_dist={min_dist_vx:.0f} vx, xy_stride={eff_xy_stride}) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    return chosen


# ---------------------------------------------------------------------------
# Segment Loading, Overlap Deduplication & Dashboard-Native Export
# ---------------------------------------------------------------------------


def _load_raw_tifxyz(seg_dir: Path) -> Optional[Dict[str, Any]]:
    """Load x.tif, y.tif, z.tif (+ optional mask.tif & meta.json) from a C++ `vc_grow` output dir."""
    xp, yp, zp = seg_dir / "x.tif", seg_dir / "y.tif", seg_dir / "z.tif"
    if not (xp.exists() and yp.exists() and zp.exists()):
        return None
    try:
        x = tifffile.imread(str(xp)).astype(np.float32)
        y = tifffile.imread(str(yp)).astype(np.float32)
        z = tifffile.imread(str(zp)).astype(np.float32)
    except Exception:
        return None
    if x.ndim != 2 or x.shape != y.shape or x.shape != z.shape:
        return None
    xyz = np.stack([x, y, z], axis=-1)
    valid = np.isfinite(xyz).all(axis=-1) & (x >= 0.0) & (y >= 0.0) & (z >= 0.0)
    mp = seg_dir / "mask.tif"
    if mp.exists():
        try:
            m = tifffile.imread(str(mp))
            if m.shape == x.shape:
                valid &= m > 0
        except Exception:
            pass
    if int(valid.sum()) < 4:
        return None

    meta_p = seg_dir / "meta.json"
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    except Exception:
        meta = {}
    scale = meta.get("scale", [0.05, 0.05])
    inv_step = float(scale[0]) if isinstance(scale, list) and len(scale) >= 1 and float(scale[0]) > 0 else 0.05
    grid_step = 1.0 / inv_step
    return {
        "seg_dir": seg_dir,
        "xyz_local": xyz,
        "valid_mask": valid,
        "grid_step": grid_step,
        "meta": meta,
    }


def _densify_quad_surface_points(
    xyz_grid: np.ndarray,
    valid_quad: np.ndarray,
    grid_step: float = 20.0,
    target_spacing: float = 5.0,
) -> np.ndarray:
    """Bilinearly sample valid quads at `<= target_spacing` vx so phase-shifted 20-vx
    grids have 100% dense surface coverage for phase-invariant dedup & seed skipping."""
    qr, qc = np.nonzero(valid_quad)
    if len(qr) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    p00 = xyz_grid[qr, qc]
    p10 = xyz_grid[qr + 1, qc]
    p01 = xyz_grid[qr, qc + 1]
    p11 = xyz_grid[qr + 1, qc + 1]
    sub = max(2, min(5, int(math.ceil(float(grid_step) / max(float(target_spacing), 1.0)))))
    ts = np.linspace(0.0, 1.0, sub, endpoint=False, dtype=np.float32) + (0.5 / sub)
    pts_chunks = []
    for dr in ts:
        om_r = 1.0 - dr
        for dc in ts:
            om_c = 1.0 - dc
            pts_chunks.append(
                p00 * (om_r * om_c)
                + p10 * (dr * om_c)
                + p01 * (om_r * dc)
                + p11 * (dr * dc)
            )
    return np.concatenate(pts_chunks, axis=0).astype(np.float32, copy=False)


class _BandNormalSampler:
    """Fast chunk-grouped 3x3x3 sampler over Stage 1 `band` (uint8 Z,Y,X) and
    optional `normal` (int8 3,Z,Y,X) with bounded LRU chunk caching.

    Supports both Zarr v2 stores on disk and in-memory NumPy arrays (for tests).
    Air chunks (`blk.max() < band_min_u8`) skip reading `normal` completely!
    """

    def __init__(
        self,
        band_arr: Any,
        normal_arr: Optional[Any] = None,
        normal_axis_order: str = "xyz",
        max_band_chunks: int = 128,
        max_norm_chunks: int = 64,
    ) -> None:
        self.band_arr = band_arr
        self.normal_arr = normal_arr
        self.normal_axis_order = str(normal_axis_order or "xyz").lower()
        self.shape_zyx = tuple(int(v) for v in band_arr.shape)
        b_chunks = getattr(band_arr, "chunks", None)
        if b_chunks is not None and len(b_chunks) == 3:
            self.b_chunks = tuple(int(v) for v in b_chunks)
        else:
            self.b_chunks = tuple(min(128, s) for s in self.shape_zyx)
        if normal_arr is not None:
            n_chunks = getattr(normal_arr, "chunks", None)
            if n_chunks is not None and len(n_chunks) == 4:
                self.n_chunks = tuple(int(v) for v in n_chunks[1:])
            else:
                self.n_chunks = self.b_chunks
        else:
            self.n_chunks = self.b_chunks
        self.max_band_chunks = int(max_band_chunks)
        self.max_norm_chunks = int(max_norm_chunks)
        self._band_cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()
        self._norm_cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()

    @classmethod
    def open_zarr(cls, stage1_zarr: str | Path) -> Optional["_BandNormalSampler"]:
        try:
            import zarr
        except ImportError:
            return None
        zroot = Path(stage1_zarr)
        if not (zroot / "band" / ".zarray").exists():
            return None
        root = zarr.open(str(zroot), mode="r")
        band_arr = root["band"]
        normal_arr = root["normal"] if "normal" in root else None
        norm_order = str(root.attrs.get("normal_axis_order", "xyz")).lower()
        return cls(band_arr=band_arr, normal_arr=normal_arr, normal_axis_order=norm_order)

    def _get_band_chunk(self, iz: int, iy: int, ix: int) -> np.ndarray:
        key = (iz, iy, ix)
        blk = self._band_cache.get(key)
        if blk is not None:
            self._band_cache.move_to_end(key)
            return blk
        cz, cy, cx = self.b_chunks
        Z, Y, X = self.shape_zyx
        blk = np.asarray(
            self.band_arr[iz * cz : min((iz + 1) * cz, Z), iy * cy : min((iy + 1) * cy, Y), ix * cx : min((ix + 1) * cx, X)],
            dtype=np.uint8,
        )
        self._band_cache[key] = blk
        if len(self._band_cache) > self.max_band_chunks:
            self._band_cache.popitem(last=False)
        return blk

    def _get_norm_chunk(self, iz: int, iy: int, ix: int) -> np.ndarray:
        key = (iz, iy, ix)
        blk = self._norm_cache.get(key)
        if blk is not None:
            self._norm_cache.move_to_end(key)
            return blk
        cz, cy, cx = self.n_chunks
        Z, Y, X = self.shape_zyx
        blk = np.asarray(
            self.normal_arr[:, iz * cz : min((iz + 1) * cz, Z), iy * cy : min((iy + 1) * cy, Y), ix * cx : min((ix + 1) * cx, X)],
            dtype=np.int8,
        )
        self._norm_cache[key] = blk
        if len(self._norm_cache) > self.max_norm_chunks:
            self._norm_cache.popitem(last=False)
        return blk

    def query_3x3x3(
        self,
        xyz_local: np.ndarray,
        v_nrm: np.ndarray,
        band_min_u8: int = 80,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """For N vertices in local Zarr `(x, y, z)` coords, return:
          - `band_max`: uint8 max of `band` in a 3x3x3 box around each vertex (0 if out-of-bounds)
          - `norm_abs_cos`: float32 `|n_mesh · n_atlas|` at the band-peak voxel
            (`1.0` when `normal` dataset is absent; `0.0` where band < band_min_u8 or normal is zero).
        """
        n_pts = len(xyz_local)
        band_max = np.zeros(n_pts, dtype=np.uint8)
        norm_cos = np.zeros(n_pts, dtype=np.float32)
        if n_pts == 0:
            return band_max, norm_cos

        Z, Y, X = self.shape_zyx
        x = xyz_local[:, 0]
        y = xyz_local[:, 1]
        z = xyz_local[:, 2]
        in_b = (
            np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            & (x >= 0.0) & (x <= float(X - 1))
            & (y >= 0.0) & (y <= float(Y - 1))
            & (z >= 0.0) & (z <= float(Z - 1))
        )
        valid_idx = np.flatnonzero(in_b)
        if len(valid_idx) == 0:
            return band_max, norm_cos

        ix = np.clip(np.rint(x[valid_idx]).astype(np.int32), 0, X - 1)
        iy = np.clip(np.rint(y[valid_idx]).astype(np.int32), 0, Y - 1)
        iz = np.clip(np.rint(z[valid_idx]).astype(np.int32), 0, Z - 1)

        cz, cy, cx = self.b_chunks
        ciz = iz // cz
        ciy = iy // cy
        cix = ix // cx
        ny_c = (Y + cy - 1) // cy
        nx_c = (X + cx - 1) // cx
        ckeys = (ciz.astype(np.int64) * ny_c + ciy.astype(np.int64)) * nx_c + cix.astype(np.int64)
        order = np.argsort(ckeys, kind="mergesort")
        ck_s = ckeys[order]
        split_pts = np.flatnonzero(ck_s[1:] != ck_s[:-1]) + 1
        starts = np.concatenate([[0], split_pts])
        ends = np.concatenate([split_pts, [len(order)]])

        same_norm_chunks = (self.normal_arr is not None) and (self.n_chunks == self.b_chunks)
        deferred_norm_pts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        # 27-pt 3x3x3 box + 6 axial +/-2 vx offsets (covers +/-18.7 um elastic smoothing ripples
        # without crossing the ~8-15 vx inter-wrap gap!)
        stencil = [
            (dz, dy, dx)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ] + [(-2, 0, 0), (2, 0, 0), (0, -2, 0), (0, 2, 0), (0, 0, -2), (0, 0, 2)]

        for s, e in zip(starts.tolist(), ends.tolist()):
            grp = order[s:e]
            gi = valid_idx[grp]
            k_z = int(ciz[grp[0]])
            k_y = int(ciy[grp[0]])
            k_x = int(cix[grp[0]])
            blk = self._get_band_chunk(k_z, k_y, k_x)
            if int(blk.max()) < band_min_u8:
                continue
            bz, by, bx = blk.shape
            lz = iz[grp] - k_z * cz
            ly = iy[grp] - k_y * cy
            lx = ix[grp] - k_x * cx

            best_v = np.zeros(len(grp), dtype=np.uint8)
            best_z = lz.copy()
            best_y = ly.copy()
            best_x = lx.copy()
            for dz, dy, dx in stencil:
                zz = np.clip(lz + dz, 0, bz - 1)
                yy = np.clip(ly + dy, 0, by - 1)
                xx = np.clip(lx + dx, 0, bx - 1)
                v = blk[zz, yy, xx]
                better = v > best_v
                if np.any(better):
                    best_v[better] = v[better]
                    best_z[better] = zz[better]
                    best_y[better] = yy[better]
                    best_x[better] = xx[better]

            band_max[gi] = best_v
            hit = best_v >= band_min_u8
            if not np.any(hit):
                continue
            hit_gi = gi[hit]
            if self.normal_arr is None:
                norm_cos[hit_gi] = 1.0
            elif same_norm_chunks:
                nblk = self._get_norm_chunk(k_z, k_y, k_x)
                n_i8 = nblk[:, best_z[hit], best_y[hit], best_x[hit]].T.astype(np.float32)
                if self.normal_axis_order == "zyx":
                    n_i8 = n_i8[:, [2, 1, 0]]
                n_len = np.linalg.norm(n_i8, axis=1)
                ok_n = n_len >= 10.0
                if np.any(ok_n):
                    n_u = n_i8[ok_n] / n_len[ok_n, None]
                    norm_cos[hit_gi[ok_n]] = np.abs(np.sum(n_u * v_nrm[hit_gi[ok_n]], axis=1))
            else:
                deferred_norm_pts.append(
                    (
                        best_z[hit] + k_z * cz,
                        best_y[hit] + k_y * cy,
                        best_x[hit] + k_x * cx,
                        hit_gi,
                    )
                )

        if deferred_norm_pts and self.normal_arr is not None:
            pz = np.concatenate([t[0] for t in deferred_norm_pts])
            py = np.concatenate([t[1] for t in deferred_norm_pts])
            px = np.concatenate([t[2] for t in deferred_norm_pts])
            pgi = np.concatenate([t[3] for t in deferred_norm_pts])
            ncz, ncy, ncx = self.n_chunks
            niz, niy, nix = pz // ncz, py // ncy, px // ncx
            nny_c = (Y + ncy - 1) // ncy
            nnx_c = (X + ncx - 1) // ncx
            nkeys = (niz.astype(np.int64) * nny_c + niy.astype(np.int64)) * nnx_c + nix.astype(np.int64)
            norder = np.argsort(nkeys, kind="mergesort")
            nk_s = nkeys[norder]
            nsplit = np.flatnonzero(nk_s[1:] != nk_s[:-1]) + 1
            for s, e in zip(np.concatenate([[0], nsplit]).tolist(), np.concatenate([nsplit, [len(norder)]]).tolist()):
                g = norder[s:e]
                kz, ky, kx = int(niz[g[0]]), int(niy[g[0]]), int(nix[g[0]])
                nblk = self._get_norm_chunk(kz, ky, kx)
                n_i8 = nblk[:, pz[g] - kz * ncz, py[g] - ky * ncy, px[g] - kx * ncx].T.astype(np.float32)
                if self.normal_axis_order == "zyx":
                    n_i8 = n_i8[:, [2, 1, 0]]
                n_len = np.linalg.norm(n_i8, axis=1)
                ok_n = n_len >= 10.0
                if np.any(ok_n):
                    n_u = n_i8[ok_n] / n_len[ok_n, None]
                    norm_cos[pgi[g[ok_n]]] = np.abs(np.sum(n_u * v_nrm[pgi[g[ok_n]]], axis=1))

        return band_max, norm_cos


def _compute_grid_vertex_normals(
    xyz_grid: np.ndarray,
    valid_mask: np.ndarray,
    max_edge: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smooth unit vertex normals `(H, W, 3)` directly on a tifxyz grid."""
    H, W, _ = xyz_grid.shape
    v_nrm = np.zeros((H, W, 3), dtype=np.float32)
    if H < 2 or W < 2:
        return v_nrm, np.zeros((H, W), dtype=bool)
    vq = (
        valid_mask[:-1, :-1]
        & valid_mask[1:, :-1]
        & valid_mask[:-1, 1:]
        & valid_mask[1:, 1:]
    )
    if not np.any(vq):
        return v_nrm, np.zeros((H, W), dtype=bool)
    p00 = xyz_grid[:-1, :-1]
    p10 = xyz_grid[1:, :-1]
    p01 = xyz_grid[:-1, 1:]
    p11 = xyz_grid[1:, 1:]
    e1 = np.linalg.norm(p10 - p00, axis=-1)
    e2 = np.linalg.norm(p01 - p00, axis=-1)
    e3 = np.linalg.norm(p11 - p10, axis=-1)
    e4 = np.linalg.norm(p11 - p01, axis=-1)
    vq &= (e1 <= max_edge) & (e2 <= max_edge) & (e3 <= max_edge) & (e4 <= max_edge)
    qn = np.cross(p10 - p00 + p11 - p01, p01 - p00 + p11 - p10)
    qnorm = np.linalg.norm(qn, axis=-1)
    vq &= qnorm >= 1e-2
    qn_u = np.where(vq[..., None], qn / np.maximum(qnorm[..., None], 1e-6), 0.0)
    v_nrm[:-1, :-1] += qn_u
    v_nrm[1:, :-1] += qn_u
    v_nrm[:-1, 1:] += qn_u
    v_nrm[1:, 1:] += qn_u
    vlen = np.linalg.norm(v_nrm, axis=-1)
    has_nrm = valid_mask & (vlen >= 1e-4)
    v_nrm[has_nrm] /= vlen[has_nrm, None]
    return v_nrm, has_nrm


def _build_component_mesh(
    xyz_global: np.ndarray,
    comp_vm: np.ndarray,
    comp_vq: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Crop a single 4-connected component `(comp_vm, comp_vq)` to its tight bbox and build mesh."""
    rr, cc = np.nonzero(comp_vm)
    if len(rr) < 4:
        return None
    r0, r1 = int(rr.min()), int(rr.max()) + 1
    c0, c1 = int(cc.min()), int(cc.max()) + 1

    xyz = np.ascontiguousarray(xyz_global[r0:r1, c0:c1], dtype=np.float32)
    vm = np.ascontiguousarray(comp_vm[r0:r1, c0:c1])
    vq = np.ascontiguousarray(comp_vq[r0:r1 - 1, c0:c1 - 1])
    xyz[~vm] = -1.0

    H2, W2 = vm.shape
    v_idx_map = np.full((H2, W2), -1, dtype=np.int32)
    vr, vc = np.nonzero(vm)
    n_verts = len(vr)
    v_idx_map[vr, vc] = np.arange(n_verts, dtype=np.int32)
    verts = xyz[vr, vc]

    qr, qc = np.nonzero(vq)
    if len(qr) < 2:
        return None
    tl = v_idx_map[qr, qc]
    tr = v_idx_map[qr, qc + 1]
    bl = v_idx_map[qr + 1, qc]
    br = v_idx_map[qr + 1, qc + 1]
    f1 = np.stack([bl, tl, tr], axis=1)
    f2 = np.stack([bl, tr, br], axis=1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.int32)

    tri_cross = np.cross(
        verts[faces[:, 1]] - verts[faces[:, 0]],
        verts[faces[:, 2]] - verts[faces[:, 0]],
    )
    tri_norms = np.linalg.norm(tri_cross, axis=1)
    mesh_area_vx2 = float(0.5 * tri_norms.sum())

    # Area-weighted smooth vertex normals
    v_nrms = np.zeros_like(verts, dtype=np.float32)
    np.add.at(v_nrms, faces[:, 0], tri_cross)
    np.add.at(v_nrms, faces[:, 1], tri_cross)
    np.add.at(v_nrms, faces[:, 2], tri_cross)
    v_nrms /= np.maximum(np.linalg.norm(v_nrms, axis=1, keepdims=True), 1e-6)

    return {
        "xyz_grid": xyz,
        "valid_mask": vm,
        "valid_quad": vq,
        "verts": verts,
        "v_nrms": v_nrms,
        "faces": faces,
        "mesh_area_vx2": mesh_area_vx2,
        "n_verts": int(n_verts),
        "n_faces": int(len(faces)),
    }


def _clean_and_split_grid(
    xyz_global: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float = 20.0,
    max_edge_ratio: float = 1.6,
    keep_largest_cc: bool = False,
) -> List[Dict[str, Any]]:
    """Iteratively remove stretched/folded quads DIRECTLY from `valid_mask` (so
    `verify_tifxyz.py` never resurrects pruned quads!), then split into clean
    4-connected quad components."""
    H, W, _ = xyz_global.shape
    if H < 2 or W < 2:
        return []

    vm = valid_mask.copy()
    max_edge = float(max_edge_ratio) * float(grid_step)
    min_edge = 0.05 * float(grid_step)

    for _ in range(4):
        vq = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
        if int(vq.sum()) < 2:
            return []

        p00 = xyz_global[:-1, :-1]
        p10 = xyz_global[1:, :-1]
        p01 = xyz_global[:-1, 1:]
        p11 = xyz_global[1:, 1:]
        e1 = np.linalg.norm(p10 - p00, axis=-1)  # vertical left edge
        e2 = np.linalg.norm(p01 - p00, axis=-1)  # horizontal top edge
        e3 = np.linalg.norm(p11 - p10, axis=-1)  # horizontal bottom edge
        e4 = np.linalg.norm(p11 - p01, axis=-1)  # vertical right edge
        qn = np.cross(p10 - p00 + p11 - p01, p01 - p00 + p11 - p10)
        qnorm = np.linalg.norm(qn, axis=-1)

        bad_e1 = vq & ((e1 > max_edge) | (e1 < min_edge))
        bad_e2 = vq & ((e2 > max_edge) | (e2 < min_edge))
        bad_e3 = vq & ((e3 > max_edge) | (e3 < min_edge))
        bad_e4 = vq & ((e4 > max_edge) | (e4 < min_edge))
        bad_degen = vq & (qnorm < 1e-2)
        bad_stretch = bad_e1 | bad_e2 | bad_e3 | bad_e4 | bad_degen
        good_geom = vq & ~bad_stretch
        if int(good_geom.sum()) < 2:
            return []

        qn_u = np.zeros_like(qn)
        qn_u[good_geom] = qn[good_geom] / qnorm[good_geom, None]

        # 3x3 local neighborhood normal agreement (allows >180 deg wraps, flags local inversions)
        pad_n = np.pad(qn_u, ((1, 1), (1, 1), (0, 0)), mode="constant")
        n_loc = (
            pad_n[:-2, :-2] + pad_n[:-2, 1:-1] + pad_n[:-2, 2:]
            + pad_n[1:-1, :-2] + pad_n[1:-1, 1:-1] + pad_n[1:-1, 2:]
            + pad_n[2:, :-2] + pad_n[2:, 1:-1] + pad_n[2:, 2:]
        )
        n_loc /= np.maximum(np.linalg.norm(n_loc, axis=-1, keepdims=True), 1e-6)
        qdot = np.sum(qn_u * n_loc, axis=-1)
        bad_local_fold = good_geom & (qdot < 0.15)
        good_q = good_geom & ~bad_local_fold
        if int(good_q.sum()) < 2:
            return []

        # Direct adjacent-quad normal flip check (strictly stricter than verify_tifxyz's < -0.2!)
        flip_u = good_q[:-1, :] & good_q[1:, :] & (np.sum(qn_u[:-1, :] * qn_u[1:, :], axis=-1) < 0.0)
        flip_v = good_q[:, :-1] & good_q[:, 1:] & (np.sum(qn_u[:, :-1] * qn_u[:, 1:], axis=-1) < 0.0)

        # Keep only vertices participating in at least one good quad
        vm_next = np.zeros((H, W), dtype=bool)
        vm_next[:-1, :-1] |= good_q
        vm_next[1:, :-1] |= good_q
        vm_next[:-1, 1:] |= good_q
        vm_next[1:, 1:] |= good_q

        # Cut shared crease-edge vertices along any adjacent quad normal flip so
        # verify_tifxyz never sees an inverted pair and folded flaps disconnect cleanly!
        if np.any(flip_u):
            fr, fc = np.nonzero(flip_u)
            vm_next[fr + 1, fc] = False
            vm_next[fr + 1, fc + 1] = False
        if np.any(flip_v):
            fr, fc = np.nonzero(flip_v)
            vm_next[fr, fc + 1] = False
            vm_next[fr + 1, fc + 1] = False

        # Ensure NO bad_stretch or bad_local_fold quad still has all 4 corners alive in vm_next!
        resurrect = (
            (bad_stretch | bad_local_fold)
            & vm_next[:-1, :-1]
            & vm_next[1:, :-1]
            & vm_next[:-1, 1:]
            & vm_next[1:, 1:]
        )
        if np.any(resurrect):
            # Invalidate the exact stretched edge endpoints (or all 4 corners for degenerate/local folds)
            r_e1 = resurrect & bad_e1
            if np.any(r_e1):
                rr, cc = np.nonzero(r_e1)
                vm_next[rr, cc] = False
                vm_next[rr + 1, cc] = False
            r_e2 = resurrect & bad_e2
            if np.any(r_e2):
                rr, cc = np.nonzero(r_e2)
                vm_next[rr, cc] = False
                vm_next[rr, cc + 1] = False
            r_e3 = resurrect & bad_e3
            if np.any(r_e3):
                rr, cc = np.nonzero(r_e3)
                vm_next[rr + 1, cc] = False
                vm_next[rr + 1, cc + 1] = False
            r_e4 = resurrect & bad_e4
            if np.any(r_e4):
                rr, cc = np.nonzero(r_e4)
                vm_next[rr, cc + 1] = False
                vm_next[rr + 1, cc + 1] = False
            r_other = resurrect & (bad_degen | bad_local_fold)
            if np.any(r_other):
                rr, cc = np.nonzero(r_other)
                vm_next[rr, cc] = False
                vm_next[rr + 1, cc] = False
                vm_next[rr, cc + 1] = False
                vm_next[rr + 1, cc + 1] = False

        if np.array_equal(vm_next, vm):
            break
        vm = vm_next

    # Final 100%-consistent quad mask & 4-connected component split
    vq_final = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
    if int(vq_final.sum()) < 2:
        return []

    labels, n_comp = nd_label(vq_final)  # default structure = 4-connectivity on quads!
    if n_comp == 0:
        return []

    counts = np.bincount(labels.ravel())
    counts[0] = 0
    if keep_largest_cc:
        best_cid = int(np.argmax(counts))
        cids = [best_cid] if counts[best_cid] >= 2 else []
    else:
        cids = [int(c) for c in np.argsort(-counts) if c > 0 and counts[c] >= 2]

    out_meshes: List[Dict[str, Any]] = []
    for cid in cids:
        comp_vq = labels == cid
        comp_vm = np.zeros((H, W), dtype=bool)
        comp_vm[:-1, :-1] |= comp_vq
        comp_vm[1:, :-1] |= comp_vq
        comp_vm[:-1, 1:] |= comp_vq
        comp_vm[1:, 1:] |= comp_vq
        m = _build_component_mesh(xyz_global, comp_vm, comp_vq)
        if m is not None:
            out_meshes.append(m)
    return out_meshes


def _restore_interior_pinholes(
    vm: np.ndarray,
    raw_vm: np.ndarray,
    max_hole_verts: int = 16,
) -> np.ndarray:
    """Heal strictly-enclosed small interior Swiss-cheese pinholes (`<= max_hole_verts`
    vertices surrounded 360 deg by band+normal-supported papyrus) using vc_grow's
    already-smooth elastic grid vertices. Exterior air touching the grid border and
    large cracks (`> max_hole_verts`) are NEVER restored!"""
    if max_hole_verts <= 0:
        return vm
    bg = ~vm
    if not np.any(bg):
        return vm
    labels, n_comp = nd_label(bg)  # 4-connected background regions
    if n_comp == 0:
        return vm
    # Exclude every background component touching the outer grid border (= exterior air!)
    border_ids = set(np.unique(labels[0, :]).tolist())
    border_ids.update(np.unique(labels[-1, :]).tolist())
    border_ids.update(np.unique(labels[:, 0]).tolist())
    border_ids.update(np.unique(labels[:, -1]).tolist())
    border_ids.discard(0)

    counts = np.bincount(labels.ravel())
    out = vm.copy()
    restore_ids = [
        cid for cid in range(1, n_comp + 1)
        if cid not in border_ids and 1 <= int(counts[cid]) <= int(max_hole_verts)
    ]
    if restore_ids:
        heal_mask = np.isin(labels, restore_ids) & raw_vm
        out |= heal_mask
    return out


def _grid_to_mesh_and_area(
    xyz_global: np.ndarray,
    valid_mask: np.ndarray,
    grid_step: float = 20.0,
    max_edge_ratio: float = 1.6,
) -> Optional[Dict[str, Any]]:
    """Backward-compatible wrapper returning the largest clean fold-free component."""
    comps = _clean_and_split_grid(
        xyz_global, valid_mask, grid_step=grid_step, max_edge_ratio=max_edge_ratio, keep_largest_cc=True
    )
    return comps[0] if comps else None


def export_vcgrow_segments_to_dashboard(
    raw_seg_dirs: Sequence[Path],
    out_export_dir: str | Path,
    origin_zyx: Tuple[int, int, int],
    voxel_um: float = 9.362,
    min_area_mm2: float = 10.0,
    dedup_overlap_frac: float = 0.35,
    dedup_radius_vx: float = 6.0,
    trim_band_u8: int = 80,
    trim_normal_cos: float = 0.72,
    max_edge_ratio: float = 1.6,
    heal_hole_verts: int = 16,
    keep_largest_cc: bool = False,
    band_normal_sampler: Optional[_BandNormalSampler] = None,
    ct_source: Optional[str | Path] = None,
    pred_path: Optional[str | Path] = None,
    n_unwraps: int = 10,
    unwrap_step: float = 2.0,
    cube_size: int = 640,
    render_width: int = 1600,
    render_height: int = 1080,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Trim air-wings & oblique cross-wrap drift via Stage 1 `band + normal`, enforce
    zero-fold stretch-bounded 4-connected components, shift into global L0 coordinates
    `+(x0, y0, z0)`, deduplicate phase-invariantly, and write 100% dashboard + Studio-ink-native
    `tifxyz/`, `meshes/`, `bundled_feuilles.ply`, `renders/`, `unwraps/`, and `export_manifest.json`."""
    t0 = time.perf_counter()
    out_p = Path(out_export_dir)
    tifxyz_dir = out_p / "tifxyz"
    meshes_dir = out_p / "meshes"
    renders_dir = out_p / "renders"
    unwraps_dir = out_p / "unwraps"
    for d in (tifxyz_dir, meshes_dir, renders_dir, unwraps_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clean stale feuille artifacts so re-exports never leave ghost segments on disk!
    for old_seg in tifxyz_dir.glob("feuille_*.tifxyz"):
        if old_seg.is_dir():
            shutil.rmtree(old_seg, ignore_errors=True)
    for old_obj in meshes_dir.glob("feuille_*.obj"):
        try:
            old_obj.unlink()
        except OSError:
            pass

    sampler = band_normal_sampler
    if sampler is None and pred_path is not None and (trim_band_u8 > 0 or trim_normal_cos > 0.0):
        sampler = _BandNormalSampler.open_zarr(pred_path)
        if sampler is not None and verbose:
            has_n = sampler.normal_arr is not None
            print(
                f"[vcgrow-export] enabled Stage 1 surgical trim (band>={trim_band_u8}, "
                f"|n·n|>={trim_normal_cos:.2f} [{'ON' if has_n else 'no normal dataset'}], "
                f"max_edge<={max_edge_ratio:.2f}x)",
                flush=True,
            )

    z0, y0, x0 = int(origin_zyx[0]), int(origin_zyx[1]), int(origin_zyx[2])
    shift_xyz = np.array([float(x0), float(y0), float(z0)], dtype=np.float32)
    vx_to_mm2 = (float(voxel_um) * 1e-3) ** 2

    loaded: List[Dict[str, Any]] = []
    n_verts_before_trim = 0
    n_verts_after_trim = 0
    for sdir in raw_seg_dirs:
        raw = _load_raw_tifxyz(Path(sdir))
        if raw is None:
            continue
        xyz_loc = raw["xyz_local"]
        vm = raw["valid_mask"].copy()
        n_verts_before_trim += int(vm.sum())

        # Surgical Stage 1 band + normal trim in LOCAL Zarr coordinates (before global shift!)
        if sampler is not None and (trim_band_u8 > 0 or trim_normal_cos > 0.0):
            v_nrm, has_nrm = _compute_grid_vertex_normals(
                xyz_loc, vm, max_edge=2.5 * float(raw["grid_step"])
            )
            vr, vc = np.nonzero(vm)
            if len(vr) == 0:
                continue
            b_max, n_cos = sampler.query_3x3x3(
                xyz_loc[vr, vc], v_nrm[vr, vc], band_min_u8=max(1, int(trim_band_u8))
            )
            keep_v = np.ones(len(vr), dtype=bool)
            if trim_band_u8 > 0:
                keep_v &= b_max >= int(trim_band_u8)
            if trim_normal_cos > 0.0 and sampler.normal_arr is not None:
                # Require normal alignment where mesh normal is well-defined
                keep_v &= has_nrm[vr, vc] & (n_cos >= float(trim_normal_cos))
            vm[vr[~keep_v], vc[~keep_v]] = False
            if heal_hole_verts > 0:
                vm = _restore_interior_pinholes(vm, raw["valid_mask"], max_hole_verts=heal_hole_verts)
        n_verts_after_trim += int(vm.sum())
        if int(vm.sum()) < 4:
            continue

        xyz_g = xyz_loc.copy()
        xyz_g[vm] += shift_xyz[None, :]
        # Enforce VC3D Z > 0 strictly
        vm = vm & (xyz_g[..., 2] > 0.0)
        xyz_g[~vm] = -1.0

        comps = _clean_and_split_grid(
            xyz_g,
            vm,
            grid_step=raw["grid_step"],
            max_edge_ratio=max_edge_ratio,
            keep_largest_cc=keep_largest_cc,
        )
        for ci, mesh in enumerate(comps):
            area_mm2 = mesh["mesh_area_vx2"] * vx_to_mm2
            if area_mm2 < min_area_mm2:
                continue
            mesh["area_mm2"] = float(area_mm2)
            mesh["grid_step"] = float(raw["grid_step"])
            mesh["raw_name"] = Path(sdir).name if ci == 0 else f"{Path(sdir).name}_cc{ci}"
            loaded.append(mesh)

    # Sort descending by surface area & phase-invariant KDTree dedup against densified quads
    loaded.sort(key=lambda m: (-m["area_mm2"], -m["n_verts"]))
    kept: List[Dict[str, Any]] = []
    kept_trees: List[Tuple[np.ndarray, np.ndarray, cKDTree]] = []  # (bmin, bmax, dense_tree)
    dedup_radius_vx = float(dedup_radius_vx)
    n_deduped = 0

    for m in loaded:
        verts = m["verts"]
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        if kept_trees and len(verts) > 0 and dedup_overlap_frac < 1.0:
            covered = np.zeros(len(verts), dtype=bool)
            for kmin, kmax, ktree in kept_trees:
                if (
                    bmax[0] + dedup_radius_vx < kmin[0]
                    or bmin[0] - dedup_radius_vx > kmax[0]
                    or bmax[1] + dedup_radius_vx < kmin[1]
                    or bmin[1] - dedup_radius_vx > kmax[1]
                    or bmax[2] + dedup_radius_vx < kmin[2]
                    or bmin[2] - dedup_radius_vx > kmax[2]
                ):
                    continue
                rem_idx = np.flatnonzero(~covered)
                if len(rem_idx) == 0:
                    break
                dists, _ = ktree.query(verts[rem_idx], distance_upper_bound=dedup_radius_vx)
                covered[rem_idx[dists <= dedup_radius_vx]] = True
                if float(covered.mean()) >= dedup_overlap_frac:
                    break
            if float(covered.mean()) >= dedup_overlap_frac:
                n_deduped += 1
                continue

        dense_pts = _densify_quad_surface_points(
            m["xyz_grid"], m["valid_quad"], grid_step=m["grid_step"], target_spacing=5.0
        )
        if len(dense_pts) == 0:
            dense_pts = verts
        kept_trees.append((bmin, bmax, cKDTree(dense_pts)))
        kept.append(m)

    ct_sampler = None
    if ct_source is not None and n_unwraps > 0:
        try:
            ct_sampler = open_ct_source(ct_source)
            for old_unw in unwraps_dir.glob("unwrap_feuille_*.png"):
                try:
                    old_unw.unlink()
                except OSError:
                    pass
        except Exception as e:
            if verbose:
                print(f"[vcgrow-export] warning: could not open CT source {ct_source!r}: {e}", flush=True)

    exported_records: List[Dict[str, Any]] = []
    bundle_verts: List[np.ndarray] = []
    bundle_nrms: List[np.ndarray] = []
    bundle_colors: List[np.ndarray] = []
    bundle_faces: List[np.ndarray] = []
    v_offset = 0

    for idx, m in enumerate(kept):
        name = f"feuille_{idx + 1:03d}"
        color_rgb = _feuille_color_rgb(idx)
        seg_out = save_vc3d_tifxyz(
            xyz_grid=m["xyz_grid"],
            valid_mask=m["valid_mask"],
            out_dir=tifxyz_dir,
            name=name,
            grid_step=m["grid_step"],
            voxel_um=voxel_um,
            area_vx2=m["mesh_area_vx2"],
            source="vc_grow_seg_from_seed/atlas-mini-h",
        )
        write_single_obj(
            meshes_dir / f"{name}.obj",
            m["verts"],
            m["v_nrms"],
            m["faces"],
            color_rgb=color_rgb,
        )

        # Estimate distinct 640^3 cubes occupied for dashboard mm^2/cube metric
        v = m["verts"]
        cz_v = np.floor((v[:, 2] - z0) / float(cube_size)).astype(np.int32)
        cy_v = np.floor((v[:, 1] - y0) / float(cube_size)).astype(np.int32)
        cx_v = np.floor((v[:, 0] - x0) / float(cube_size)).astype(np.int32)
        n_cubes = int(len(np.unique(np.stack([cz_v, cy_v, cx_v], axis=1), axis=0)))

        unwrap_rec = None
        if ct_sampler is not None and idx < n_unwraps:
            unwrap_rec = render_ct_unwrap(
                xyz_grid=m["xyz_grid"],
                valid_mask=m["valid_mask"],
                valid_quad=m["valid_quad"],
                ct_sampler=ct_sampler,
                out_path=unwraps_dir / f"unwrap_{name}.png",
                grid_step=m["grid_step"],
                unwrap_step=unwrap_step,
                cube_size=cube_size,
                origin_zyx=(z0, y0, x0),
            )

        area_mm2 = m["area_mm2"]
        v_per_mm2 = m["n_verts"] / max(area_mm2, 1e-6)
        exported_records.append(
            {
                "name": name,
                "raw_name": m["raw_name"],
                "n_cubes": n_cubes,
                "n_fragments": 1,
                "area_mm2": round(area_mm2, 4),
                "mesh_area_mm2": round(area_mm2, 4),
                "grid_shape_hw": list(m["valid_mask"].shape),
                "n_verts": m["n_verts"],
                "n_faces": m["n_faces"],
                "verts_per_mm2": round(v_per_mm2, 2),
                "tifxyz_dir": str(seg_out),
                "color_rgb": list(color_rgb),
                "unwrap": unwrap_rec,
            }
        )

        nv = m["n_verts"]
        bundle_verts.append(m["verts"])
        bundle_nrms.append(m["v_nrms"])
        bundle_colors.append(np.tile(np.array(color_rgb, dtype=np.uint8), (nv, 1)))
        bundle_faces.append(m["faces"] + v_offset)
        v_offset += nv

    render_files: Dict[str, str] = {}
    if bundle_verts:
        all_v = np.concatenate(bundle_verts, axis=0)
        all_n = np.concatenate(bundle_nrms, axis=0)
        all_c = np.concatenate(bundle_colors, axis=0)
        all_f = np.concatenate(bundle_faces, axis=0)
        write_bundled_ply(out_p / "bundled_feuilles.ply", all_v, all_n, all_c, all_f)

        views = [
            ("view_frame068.png", (0.18, -0.15, -0.97), (0.0, -1.0, 0.0), -20.0, all_c),
            ("view_frame066.png", (-0.12, 0.35, -0.93), (0.0, -1.0, 0.0), 15.0, all_c),
            ("view_side.png", (0.88, -0.30, -0.36), (0.0, 0.0, 1.0), 0.0, all_c),
        ]
        for fname, cdir, upv, roll, col in views:
            rp = renders_dir / fname
            render_mesh_view(
                all_v, all_f, col, rp,
                cam_dir=cdir, up_vec=upv, roll_deg=roll,
                width=render_width, height=render_height,
            )
            render_files[fname] = str(rp)

    total_cm2 = round(sum(r["mesh_area_mm2"] for r in exported_records) / 100.0, 4)
    summary = {
        "stitch_dir": None,
        "out_dir": str(out_p),
        "pred_path": str(pred_path) if pred_path else None,
        "scan_url": str(ct_source) if ct_source else None,
        "origin_zyx": [z0, y0, x0],
        "grid_step": float(kept[0]["grid_step"]) if kept else 20.0,
        "voxel_um": float(voxel_um),
        "trim_band_u8": int(trim_band_u8) if sampler is not None else 0,
        "trim_normal_cos": float(trim_normal_cos) if (sampler is not None and sampler.normal_arr is not None) else 0.0,
        "max_edge_ratio": float(max_edge_ratio),
        "n_verts_before_trim": int(n_verts_before_trim),
        "n_verts_after_trim": int(n_verts_after_trim),
        "n_raw_candidates": len(raw_seg_dirs),
        "n_clean_components": len(loaded),
        "n_deduped": n_deduped,
        "n_exported": len(exported_records),
        "total_area_cm2": total_cm2,
        "total_verts": int(v_offset),
        "total_faces": int(sum(len(f) for f in bundle_faces)),
        "renders": render_files,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "feuilles": exported_records,
    }
    with open(out_p / "export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print(
            f"[vcgrow-export] exported {len(exported_records)} smooth feuilles "
            f"(deduped {n_deduped}, total={total_cm2:.2f} cm^2, {v_offset:,} verts) "
            f"in {summary['elapsed_s']:.2f}s -> {out_p}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Full End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _find_best_seed_tifxyz(seg_dir: Path) -> Optional[Path]:
    """Return the single best tifxyz directory inside a seed output folder.

    Prefers direct `seg_dir/x.tif` (final completed surface); otherwise picks the
    largest valid `x.tif` among subdirectories (e.g., latest saved snapshot when
    `snapshot-interval > 0`), preventing snapshot-vs-final duplication!
    """
    if (seg_dir / "x.tif").exists() and (seg_dir / "y.tif").exists() and (seg_dir / "z.tif").exists():
        return seg_dir
    if not seg_dir.exists() or not seg_dir.is_dir():
        return None
    cands: List[Tuple[int, str, Path]] = []
    for xp in seg_dir.rglob("x.tif"):
        p = xp.parent
        if (p / "y.tif").exists() and (p / "z.tif").exists():
            try:
                sz = int(xp.stat().st_size)
            except OSError:
                sz = 0
            cands.append((sz, p.name, p))
    if not cands:
        return None
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return cands[0][2]


def _collect_raw_segment_dirs(raw_dir: Path) -> List[Path]:
    """Collect at most one best tifxyz directory per top-level seed folder under `raw_dir`."""
    if not raw_dir.exists():
        return []
    out: List[Path] = []
    for child in sorted(raw_dir.iterdir()):
        if not child.is_dir():
            continue
        best = _find_best_seed_tifxyz(child)
        if best is not None:
            out.append(best)
    return out


def run_vcgrow_pipeline(
    stage1_zarr: str | Path,
    out_dir: str | Path,
    runner: ToolRunner,
    band_thr_u8: int = 128,
    step_size: int = 20,
    generations: int = 60,
    spiral_step: float = 20.0,
    grid_step: int = 64,
    sparse_volume: int = 2,
    normalgrid_threads: int = 16,
    max_seeds: int = 120,
    min_seed_band_u8: int = 160,
    min_seed_dist_vx: float = 120.0,
    grow_workers: int = 8,
    thread_limit: int = 2,
    min_area_cm: float = 0.05,
    min_export_area_mm2: float = 10.0,
    dedup_overlap_frac: float = 0.35,
    dedup_radius_vx: float = 6.0,
    trim_band_u8: int = 80,
    trim_normal_cos: float = 0.72,
    max_edge_ratio: float = 1.6,
    heal_hole_verts: int = 16,
    keep_largest_cc: bool = False,
    snapshot_interval: int = 25,
    inpaint: bool = False,
    ct_url: Optional[str] = None,
    n_unwraps: int = 10,
    seed_timeout_s: int = 2400,
    force_thresholded_ome: bool = False,
    export_only: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run OME-Zarr adapter -> `vc_gen_normalgrids` -> parallel wave `vc_grow_seg_from_seed`
    -> dashboard-native export (or `--export-only` straight from existing `raw_segments/`)."""
    t_all = time.perf_counter()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    meta = read_stage1_meta(stage1_zarr)
    Z, Y, X = meta["shape_zyx"]
    origin_zyx = tuple(meta["origin_zyx"])
    voxel_um = float(meta["voxel_um"])
    raw_dir = out_p / "raw_segments"

    if export_only:
        all_raw_dirs = _collect_raw_segment_dirs(raw_dir)
        if verbose:
            print(f"[vcgrow] --export-only: found {len(all_raw_dirs)} completed/snapshot seed dirs in {raw_dir}", flush=True)
        export_summary = export_vcgrow_segments_to_dashboard(
            raw_seg_dirs=all_raw_dirs,
            out_export_dir=out_p / "export",
            origin_zyx=origin_zyx,
            voxel_um=voxel_um,
            min_area_mm2=min_export_area_mm2,
            dedup_overlap_frac=dedup_overlap_frac,
            dedup_radius_vx=dedup_radius_vx,
            trim_band_u8=trim_band_u8,
            trim_normal_cos=trim_normal_cos,
            max_edge_ratio=max_edge_ratio,
            heal_hole_verts=heal_hole_verts,
            keep_largest_cc=keep_largest_cc,
            ct_source=ct_url or meta.get("scan_url"),
            pred_path=str(Path(stage1_zarr).resolve()),
            n_unwraps=n_unwraps,
            verbose=verbose,
        )
        export_summary["total_pipeline_elapsed_s"] = round(time.perf_counter() - t_all, 2)
        export_summary["export_only"] = True
        return export_summary

    # 1. Prepare OME-Zarr wrapper (0 extra disk via hardlinks when --threshold supported)
    has_ng_thr = (not force_thresholded_ome) and runner.supports_flag("vc_gen_normalgrids", "--threshold")
    if has_ng_thr:
        ome_zarr = prepare_ome_zarr_hardlink(stage1_zarr, out_p / "ome_band.zarr", verbose=verbose)
    else:
        ome_zarr = prepare_ome_zarr_thresholded(
            stage1_zarr, out_p / "ome_band_thr.zarr", thr_u8=band_thr_u8, workers=max(4, grow_workers), verbose=verbose
        )

    # 2. Run `vc_gen_normalgrids` (resume-safe if already populated)
    grids_dir = out_p / "normal_grids"
    grids_done = grids_dir / ".normalgrids_done.json"
    if not grids_done.exists():
        grids_dir.mkdir(parents=True, exist_ok=True)
        t_ng = time.perf_counter()
        ng_args = [
            "-i", runner.to_tool_path(ome_zarr),
            "-o", runner.to_tool_path(grids_dir),
            "--level", "0",
            "--spiral-step", str(float(spiral_step)),
            "--grid-step", str(int(grid_step)),
            "--sparse-volume", str(int(sparse_volume)),
            "--preview-every", "0",
        ]
        if has_ng_thr:
            ng_args.extend(["--threshold", str(int(band_thr_u8))])
        if verbose:
            print(f"[vcgrow] running vc_gen_normalgrids (sparse={sparse_volume}, thr={band_thr_u8}, threads={normalgrid_threads})...", flush=True)
        res_ng = runner.run("vc_gen_normalgrids", ng_args, omp_threads=normalgrid_threads, check=False)
        if res_ng.returncode != 0:
            raise RuntimeError(
                f"vc_gen_normalgrids failed (rc={res_ng.returncode}):\n"
                f"STDOUT:\n{res_ng.stdout[-2000:]}\nSTDERR:\n{res_ng.stderr[-2000:]}"
            )
        grids_done.write_text(
            json.dumps(
                {
                    "elapsed_s": round(time.perf_counter() - t_ng, 2),
                    "sparse_volume": sparse_volume,
                    "band_thr_u8": band_thr_u8,
                    "used_cli_threshold": has_ng_thr,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if verbose:
            print(f"[vcgrow] vc_gen_normalgrids DONE in {time.perf_counter() - t_ng:.1f}s", flush=True)
    elif verbose:
        print(f"[vcgrow] reusing existing normal_grids -> {grids_dir}", flush=True)

    # 3. Write battle-tested `params.json`
    params = {
        "mode": "seed",
        "use_cuda": False,
        "voxelsize": voxel_um,
        "cache_size": 3_000_000_000,
        "normal_grid_path": runner.to_tool_path(grids_dir),
        "step_size": int(step_size),
        "thread_limit": int(thread_limit),
        "generations": int(generations),
        "min_area_cm": float(min_area_cm),
        "snapshot-interval": int(snapshot_interval),
        "x_min": 0,
        "x_max": X - 1,
        "y_min": 0,
        "y_max": Y - 1,
        "z_min": 0,
        "z_max": Z - 1,
    }
    params_path = out_p / "vcgrow_params.json"
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")

    # 4. Sample stratified ridge-peak seeds & grow in parallel collision-aware waves
    raw_dir = out_p / "raw_segments"
    raw_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = out_p / "seeds.json"
    if seeds_path.exists():
        seeds = [tuple(float(v) for v in s) for s in json.loads(seeds_path.read_text(encoding="utf-8"))]
    else:
        seeds = []
    if len(seeds) < max_seeds:
        # Preserve existing seed indices 0..len(seeds)-1 (protecting raw_segments/seed_XXXX/)
        # and append additional stratified seeds up to max_seeds for Wave 2+ expansion!
        new_cands = sample_band_seeds(
            stage1_zarr,
            max_seeds=max_seeds + len(seeds),
            min_band_u8=min_seed_band_u8,
            min_dist_vx=min_seed_dist_vx,
            verbose=verbose,
        )
        if seeds:
            exist_arr = np.asarray(seeds, dtype=np.float32)
            min_d2 = float(min_seed_dist_vx) ** 2
            n_added = 0
            for cand in new_cands:
                if len(seeds) >= max_seeds:
                    break
                p = np.asarray(cand, dtype=np.float32)
                if float(np.sum((exist_arr - p[None, :]) ** 2, axis=1).min()) < min_d2:
                    continue
                seeds.append(tuple(float(v) for v in cand))
                exist_arr = np.vstack([exist_arr, p[None, :]])
                n_added += 1
            if verbose and n_added > 0:
                print(
                    f"[vcgrow] extended seeds.json: kept {len(seeds) - n_added} existing + added {n_added} new -> {len(seeds)} total",
                    flush=True,
                )
        else:
            seeds = [tuple(float(v) for v in s) for s in new_cands]
        seeds_path.write_text(json.dumps(seeds, indent=2) + "\n", encoding="utf-8")

    has_skip_ov = runner.supports_flag("vc_grow_seg_from_seed", "--skip-overlap-check")
    has_inpaint = inpaint and runner.supports_flag("vc_grow_seg_from_seed", "--inpaint")

    # Maintain coarse 8-vx occupancy set over DENSIFIED quads so subsequent waves never re-seed
    # in the 20-vx gaps of an already-traced sheet!
    occ_bin = 8.0
    traced_occ: set = set()
    shift_local_xyz = np.array([float(origin_zyx[2]), float(origin_zyx[1]), float(origin_zyx[0])], dtype=np.float32)

    def _add_pts_to_occ(xyz_local: np.ndarray, vm: np.ndarray, g_step: float) -> None:
        vq = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
        pts = _densify_quad_surface_points(xyz_local, vq, grid_step=g_step, target_spacing=6.0)
        if len(pts) == 0:
            pts = xyz_local[vm]
        if len(pts) > 0:
            b = np.unique(np.floor(pts / occ_bin).astype(np.int64), axis=0)
            traced_occ.update(tuple(r) for r in b.tolist())

    wave_sampler = (
        _BandNormalSampler.open_zarr(stage1_zarr)
        if (trim_band_u8 > 0 or trim_normal_cos > 0.0)
        else None
    )

    def _add_raw_to_occ(raw: Dict[str, Any]) -> None:
        xyz_loc = raw["xyz_local"]
        vm = raw["valid_mask"].copy()
        if wave_sampler is not None and trim_band_u8 > 0:
            vr, vc = np.nonzero(vm)
            if len(vr) > 0:
                v_nrm, _ = _compute_grid_vertex_normals(xyz_loc, vm, max_edge=2.5 * float(raw["grid_step"]))
                b_max, _ = wave_sampler.query_3x3x3(xyz_loc[vr, vc], v_nrm[vr, vc], band_min_u8=int(trim_band_u8))
                vm[vr[b_max < int(trim_band_u8)], vc[b_max < int(trim_band_u8)]] = False
        _add_pts_to_occ(xyz_loc, vm, raw["grid_step"])

    # Prefer preloading `traced_occ` from trimmed `export/tifxyz/` when resuming Wave 2+
    # so Wave 1 air-wings / oblique slices NEVER block Wave 2 seeds on uncovered papyrus!
    trimmed_tifxyz_dir = out_p / "export" / "tifxyz"
    trimmed_segs = sorted(p for p in trimmed_tifxyz_dir.glob("feuille_*.tifxyz") if p.is_dir()) if trimmed_tifxyz_dir.exists() else []
    if trimmed_segs:
        n_preloaded = 0
        for td in trimmed_segs:
            raw = _load_raw_tifxyz(td)
            if raw is None:
                continue
            xyz_loc = raw["xyz_local"].copy()
            vm = raw["valid_mask"]
            xyz_loc[vm] -= shift_local_xyz[None, :]
            _add_pts_to_occ(xyz_loc, vm, raw["grid_step"])
            n_preloaded += 1
        if verbose:
            print(
                f"[vcgrow] Wave resume: preloaded {n_preloaded} trimmed sheets from {trimmed_tifxyz_dir} "
                f"into traced_occ ({len(traced_occ):,} 8-vx bins; air-wings excluded!)",
                flush=True,
            )
    else:
        existing_dirs = _collect_raw_segment_dirs(raw_dir)
        for ed in existing_dirs:
            raw = _load_raw_tifxyz(ed)
            if raw is not None:
                _add_raw_to_occ(raw)
        if verbose and existing_dirs:
            print(
                f"[vcgrow] Wave resume: preloaded {len(existing_dirs)} existing raw segments into traced_occ ({len(traced_occ):,} 8-vx bins)",
                flush=True,
            )

    def _seed_is_covered(sx: float, sy: float, sz: float) -> bool:
        bx, by, bz = int(math.floor(sx / occ_bin)), int(math.floor(sy / occ_bin)), int(math.floor(sz / occ_bin))
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (bx + dx, by + dy, bz + dz) in traced_occ:
                        return True
        return False

    def _grow_one_seed(seed_idx: int, sx: float, sy: float, sz: float) -> Optional[Path]:
        seg_name = f"seed_{seed_idx:04d}"
        seg_dir = raw_dir / seg_name
        found_existing = _find_best_seed_tifxyz(seg_dir)
        if found_existing is not None:
            return found_existing
        seg_dir.mkdir(parents=True, exist_ok=True)
        args = [
            "-v", runner.to_tool_path(ome_zarr),
            "-t", runner.to_tool_path(seg_dir),
            "-p", runner.to_tool_path(params_path),
            "-s", f"{sx:.2f}", f"{sy:.2f}", f"{sz:.2f}",
            "--segment-name", seg_name,
        ]
        if has_skip_ov:
            args.append("--skip-overlap-check")
        if has_inpaint:
            args.append("--inpaint")
        try:
            res = runner.run(
                "vc_grow_seg_from_seed",
                args,
                omp_threads=thread_limit,
                timeout=seed_timeout_s,
                check=False,
            )
            if res.returncode == 0:
                return _find_best_seed_tifxyz(seg_dir)
            return _find_best_seed_tifxyz(seg_dir)
        except subprocess.TimeoutExpired:
            # Container already force-removed by ToolRunner.run; keep latest saved snapshot if any!
            return _find_best_seed_tifxyz(seg_dir)

    t_grow = time.perf_counter()
    n_launched = 0
    n_skipped_cov = 0
    n_succeeded = 0
    wave_size = max(1, grow_workers * 2)

    seed_limit = min(len(seeds), int(max_seeds)) if max_seeds > 0 else len(seeds)
    idx_cursor = 0
    while idx_cursor < seed_limit:
        wave: List[Tuple[int, float, float, float]] = []
        while idx_cursor < seed_limit and len(wave) < wave_size:
            sx, sy, sz = seeds[idx_cursor]
            s_idx = idx_cursor
            idx_cursor += 1
            if _find_best_seed_tifxyz(raw_dir / f"seed_{s_idx:04d}") is not None:
                n_succeeded += 1
                continue
            if _seed_is_covered(sx, sy, sz):
                n_skipped_cov += 1
                continue
            wave.append((s_idx, sx, sy, sz))

        if not wave:
            continue
        n_launched += len(wave)
        with ThreadPoolExecutor(max_workers=max(1, grow_workers)) as ex:
            futs = [ex.submit(_grow_one_seed, si, sx, sy, sz) for si, sx, sy, sz in wave]
            for fut in as_completed(futs):
                seg_p = fut.result()
                if seg_p is not None:
                    n_succeeded += 1
                    raw = _load_raw_tifxyz(seg_p)
                    if raw is not None:
                        _add_raw_to_occ(raw)
        if verbose:
            print(
                f"[vcgrow] wave progress [{idx_cursor}/{seed_limit}]: "
                f"launched={n_launched}, skipped_covered={n_skipped_cov}, "
                f"grown={n_succeeded} ({time.perf_counter() - t_grow:.1f}s)",
                flush=True,
            )

    # Collect strictly one best tifxyz directory per seed folder (avoids snapshot duplication!)
    all_raw_dirs = _collect_raw_segment_dirs(raw_dir)

    # 5. Export shifted global-L0 tifxyz + PLY + renders + CT unwraps + export_manifest.json
    export_summary = export_vcgrow_segments_to_dashboard(
        raw_seg_dirs=all_raw_dirs,
        out_export_dir=out_p / "export",
        origin_zyx=origin_zyx,
        voxel_um=voxel_um,
        min_area_mm2=min_export_area_mm2,
        dedup_overlap_frac=dedup_overlap_frac,
        dedup_radius_vx=dedup_radius_vx,
        trim_band_u8=trim_band_u8,
        trim_normal_cos=trim_normal_cos,
        max_edge_ratio=max_edge_ratio,
        heal_hole_verts=heal_hole_verts,
        keep_largest_cc=keep_largest_cc,
        ct_source=ct_url or meta.get("scan_url"),
        pred_path=str(Path(stage1_zarr).resolve()),
        n_unwraps=n_unwraps,
        verbose=verbose,
    )
    export_summary["total_pipeline_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    export_summary["seeds_total"] = len(seeds)
    export_summary["seeds_launched"] = n_launched
    export_summary["seeds_skipped_covered"] = n_skipped_cov
    return export_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run C++ vc_gen_normalgrids + vc_grow_seg_from_seed on Stage 1 Zarr.")
    ap.add_argument("--stage1-zarr", required=True, help="Stage 1 Zarr v2 store (band + .zattrs)")
    ap.add_argument("--out", required=True, help="Output directory (creates ome_band.zarr, normal_grids, raw_segments, export)")
    ap.add_argument("--docker-image", type=str, default="first-letters-grow-optimized:canonical-v2", help="Docker image (pass empty '' with --no-docker for native)")
    ap.add_argument("--no-docker", action="store_true", help="Run native vc_* binaries without Docker")
    ap.add_argument("--bin-dir", type=str, default=None, help="Directory with native vc_* binaries (when --no-docker)")
    ap.add_argument("--docker-cmd", type=str, default="sudo -n docker", help="Docker CLI prefix (default: 'sudo -n docker')")
    ap.add_argument("--host-mount-root", type=str, default="/home/ubuntu/qual-reverse-eng", help="Host root mounted at --container-mount-root")
    ap.add_argument("--container-mount-root", type=str, default="/work", help="Container mount point (default: /work)")
    ap.add_argument("--band-thr-u8", type=int, default=128, help="uint8 probability threshold for normal grids (default: 128 = 0.50)")
    ap.add_argument("--force-thresholded-ome", action="store_true", help="Always write zero-suppressed OME-Zarr instead of hardlinking")
    ap.add_argument("--step-size", type=int, default=20, help="vc_grow_seg_from_seed step_size in vx (default: 20)")
    ap.add_argument("--generations", type=int, default=60, help="vc_grow_seg_from_seed generations (default: 60)")
    ap.add_argument("--spiral-step", type=float, default=20.0, help="vc_gen_normalgrids spiral-step (default: 20.0)")
    ap.add_argument("--grid-step", type=int, default=64, help="vc_gen_normalgrids grid-step (default: 64)")
    ap.add_argument("--sparse-volume", type=int, default=2, help="vc_gen_normalgrids sparse-volume slice stride (default: 2)")
    ap.add_argument("--normalgrid-threads", type=int, default=16, help="OpenMP threads for vc_gen_normalgrids (default: 16)")
    ap.add_argument("--max-seeds", "--n-seeds", dest="max_seeds", type=int, default=120, help="Max stratified ridge-peak seeds to sample (default: 120)")
    ap.add_argument("--min-seed-band-u8", type=int, default=160, help="Min uint8 band for seed candidates (default: 160)")
    ap.add_argument("--min-seed-dist-vx", type=float, default=120.0, help="Min 3D distance between seeds in vx (default: 120.0)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent vc_grow_seg_from_seed containers (default: 8)")
    ap.add_argument("--thread-limit", type=int, default=2, help="OpenMP thread_limit per vc_grow container (default: 2)")
    ap.add_argument("--min-area-cm", type=float, default=0.05, help="vc_grow min_area_cm (default: 0.05)")
    ap.add_argument("--min-export-area-mm2", type=float, default=10.0, help="Min exported feuille area in mm^2 (default: 10.0)")
    ap.add_argument("--dedup-overlap-frac", type=float, default=0.35, help="Drop overlapping duplicate segment if >= this fraction of its vertices fall within --dedup-radius-vx of a larger segment (default: 0.35)")
    ap.add_argument("--dedup-radius-vx", type=float, default=6.0, help="KDTree distance threshold in vx for phase-invariant dedup (default: 6.0)")
    ap.add_argument("--trim-band-u8", type=int, default=80, help="Stage 1 band 3x3x3 max threshold for trimming air-wings (default: 80; 0 disables)")
    ap.add_argument("--trim-normal-cos", type=float, default=0.72, help="Min |n_mesh · n_atlas| to prune oblique cross-wrap drift (default: 0.72; 0 disables)")
    ap.add_argument("--max-edge-ratio", type=float, default=1.6, help="Max quad edge length / grid_step before pruning stretched tears (default: 1.6)")
    ap.add_argument("--heal-hole-verts", type=int, default=16, help="Heal strictly-enclosed interior pinholes up to this many vertices (default: 16; 0 disables)")
    ap.add_argument("--keep-largest-cc", action="store_true", help="Keep only the single largest 4-connected component per seed (default: keep all clean components >= --min-export-area-mm2)")
    ap.add_argument("--snapshot-interval", type=int, default=25, help="vc_grow snapshot-interval in generations (default: 25; 0 disables)")
    ap.add_argument("--inpaint", action="store_true", help="Pass --inpaint to vc_grow_seg_from_seed if supported")
    ap.add_argument("--ct-url", "--ct-zarr", dest="ct_url", type=str, default=None, help="Optional CT L0 Zarr path/URL for top-N surface unwraps")
    ap.add_argument("--n-unwraps", type=int, default=10, help="Number of top sheets to unwrap CT texture (default: 10)")
    ap.add_argument("--seed-timeout-s", type=int, default=2400, help="Timeout per seed grow in seconds (default: 2400; cleans up Docker container on timeout)")
    ap.add_argument("--export-only", action="store_true", help="Skip normalgrids & growing; export existing raw_segments/ directly to export/")
    args = ap.parse_args()

    runner = ToolRunner(
        docker_image=None if args.no_docker else args.docker_image,
        docker_cmd=args.docker_cmd,
        host_mount_root=args.host_mount_root,
        container_mount_root=args.container_mount_root,
        bin_dir=args.bin_dir,
    )
    summary = run_vcgrow_pipeline(
        stage1_zarr=args.stage1_zarr,
        out_dir=args.out,
        runner=runner,
        band_thr_u8=args.band_thr_u8,
        step_size=args.step_size,
        generations=args.generations,
        spiral_step=args.spiral_step,
        grid_step=args.grid_step,
        sparse_volume=args.sparse_volume,
        normalgrid_threads=args.normalgrid_threads,
        max_seeds=args.max_seeds,
        min_seed_band_u8=args.min_seed_band_u8,
        min_seed_dist_vx=args.min_seed_dist_vx,
        grow_workers=args.workers,
        thread_limit=args.thread_limit,
        min_area_cm=args.min_area_cm,
        min_export_area_mm2=args.min_export_area_mm2,
        dedup_overlap_frac=args.dedup_overlap_frac,
        dedup_radius_vx=args.dedup_radius_vx,
        trim_band_u8=args.trim_band_u8,
        trim_normal_cos=args.trim_normal_cos,
        max_edge_ratio=args.max_edge_ratio,
        heal_hole_verts=args.heal_hole_verts,
        keep_largest_cc=args.keep_largest_cc,
        snapshot_interval=args.snapshot_interval,
        inpaint=args.inpaint,
        ct_url=args.ct_url,
        n_unwraps=args.n_unwraps,
        seed_timeout_s=args.seed_timeout_s,
        force_thresholded_ome=args.force_thresholded_ome,
        export_only=args.export_only,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "feuilles"}, indent=2))


if __name__ == "__main__":
    main()
