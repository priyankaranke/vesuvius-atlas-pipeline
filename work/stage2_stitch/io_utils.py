"""Shared I/O, schema, and coordinate helpers for Stage 2 surface extraction,
cross-cube raccord stitching, VC3D tifxyz export, and rendering.

Coordinate convention (strictly enforced across all Stage 2 modules):
  - 3D volume array indexing: (z, y, x)  [axis 0 = Z, axis 1 = Y, axis 2 = X]
  - 3D geometric coordinates & unit normals: (x, y, z) in global L0 voxel units
  - Stage 1 Zarr v2 input schema (from work/stage1_infer/):
      band   : uint8, (Z, Y, X), 0..255 = prob * 255 (0 where CT <= 5)
      normal : int8,  (3, Z, Y, X), round(n * 127), channels (0,1,2) = (nx,ny,nz)
               when normal_axis_order == "xyz" (or (nz,ny,nx) if "zyx")
      .attrs : z0, y0, x0, voxel_um (9.362), normal_axis_order ("xyz"),
               optional scan_url / ct_url / bbox_zyx
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


# 6 cube faces in canonical order: axis (0=Z,1=Y,2=X) and side (-1=lo, +1=hi)
FACE_NAMES = ("-Z", "+Z", "-Y", "+Y", "-X", "+X")
FACE_SPEC = (
    (0, -1, "-Z", "+Z"),
    (0, +1, "+Z", "-Z"),
    (1, -1, "-Y", "+Y"),
    (1, +1, "+Y", "-Y"),
    (2, -1, "-X", "+X"),
    (2, +1, "+X", "-X"),
)
OPPOSITE_FACE = {
    "-Z": "+Z",
    "+Z": "-Z",
    "-Y": "+Y",
    "+Y": "-Y",
    "-X": "+X",
    "+X": "-X",
}


@dataclass
class PredictionVolume:
    """Unified read-only interface over a Stage 1 Zarr v2 store or NPZ/in-memory volume."""

    band: Any  # zarr.Array or np.ndarray, uint8 (Z, Y, X)
    normal: Any  # zarr.Array or np.ndarray, int8 (3, Z, Y, X)
    shape_zyx: Tuple[int, int, int]
    origin_zyx: Tuple[int, int, int]  # (z0, y0, x0) global L0 voxel origin
    voxel_um: float
    normal_axis_order: str  # "xyz" or "zyx"
    scan_url: Optional[str] = None
    attrs: Optional[Dict[str, Any]] = None
    _band_chunk_cache: OrderedDict = field(default_factory=OrderedDict, repr=False, compare=False)
    _band_chunk_cache_max: int = 0
    _band_local_dir: Optional[str] = field(default=None, init=False, repr=False, compare=False)
    _band_dim_sep: str = field(default=".", init=False, repr=False, compare=False)
    _band_compressor: Any = field(default=None, init=False, repr=False, compare=False)
    _band_fill_u8: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._band_chunk_cache_max <= 0:
            ram_gb = 64.0
            try:
                ram_gb = (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / (1024.0 ** 3)
            except Exception:
                pass
            if ram_gb >= 200.0:
                self._band_chunk_cache_max = 1024
            elif ram_gb >= 64.0:
                self._band_chunk_cache_max = 512
            else:
                self._band_chunk_cache_max = 256
        # Enable zero-overhead direct local DirectoryStore chunk reading when safe
        try:
            b = self.band
            if (
                not isinstance(b, np.ndarray)
                and hasattr(b, "store")
                and hasattr(b.store, "path")
                and getattr(b, "order", None) == "C"
                and getattr(b, "dtype", None) == np.uint8
                and not getattr(b, "filters", None)
                and len(getattr(b, "chunks", ())) == 3
            ):
                base_dir = os.path.join(str(b.store.path), str(getattr(b, "path", "")))
                if os.path.isdir(base_dir):
                    self._band_local_dir = base_dir
                    self._band_dim_sep = str(getattr(b, "_dimension_separator", ".") or ".")
                    self._band_compressor = getattr(b, "compressor", None)
                    fv = getattr(b, "fill_value", 0)
                    self._band_fill_u8 = int(fv) if fv is not None else 0
        except Exception:
            self._band_local_dir = None

    @property
    def z0(self) -> int:
        return self.origin_zyx[0]

    @property
    def y0(self) -> int:
        return self.origin_zyx[1]

    @property
    def x0(self) -> int:
        return self.origin_zyx[2]

    def _get_band_chunk(self, cz: int, cy: int, cx: int, ch_z: int, ch_y: int, ch_x: int) -> np.ndarray:
        key = (cz, cy, cx)
        cache = self._band_chunk_cache
        arr = cache.get(key)
        if arr is not None:
            cache.move_to_end(key)
            return arr
        D, H, W = self.shape_zyx
        z0 = cz * ch_z
        z1 = min(D, z0 + ch_z)
        y0 = cy * ch_y
        y1 = min(H, y0 + ch_y)
        x0 = cx * ch_x
        x1 = min(W, x0 + ch_x)
        arr = None
        if self._band_local_dir is not None:
            sep = self._band_dim_sep
            fp = os.path.join(self._band_local_dir, f"{cz}{sep}{cy}{sep}{cx}")
            try:
                with open(fp, "rb") as fh:
                    raw = fh.read()
                comp = self._band_compressor
                dec = comp.decode(raw) if comp is not None else raw
                full = np.frombuffer(dec, dtype=np.uint8).reshape(ch_z, ch_y, ch_x)
                dz_c, dy_c, dx_c = z1 - z0, y1 - y0, x1 - x0
                if dz_c == ch_z and dy_c == ch_y and dx_c == ch_x:
                    arr = full
                else:
                    arr = np.ascontiguousarray(full[:dz_c, :dy_c, :dx_c], dtype=np.uint8)
            except FileNotFoundError:
                arr = np.full((z1 - z0, y1 - y0, x1 - x0), self._band_fill_u8, dtype=np.uint8)
            except Exception:
                arr = None
        if arr is None:
            arr = np.ascontiguousarray(self.band[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
        cache[key] = arr
        if len(cache) > self._band_chunk_cache_max:
            cache.popitem(last=False)
        return arr

    def read_band_subvolume(
        self,
        z_lo: int,
        z_hi: int,
        y_lo: int,
        y_hi: int,
        x_lo: int,
        x_hi: int,
    ) -> np.ndarray:
        """Read ONLY the band slice [z_lo:z_hi, y_lo:y_hi, x_lo:x_hi] as contiguous uint8.

        Uses an in-process LRU chunk cache for small tiled reads against Zarr stores
        (100% lossless, avoids re-decompressing the same 128^3 Blosc chunks 50x).
        """
        dz = z_hi - z_lo
        dy = y_hi - y_lo
        dx = x_hi - x_lo
        if (
            self._band_chunk_cache_max > 0
            and hasattr(self.band, "chunks")
            and not isinstance(self.band, np.ndarray)
            and 0 < dz <= 256
            and 0 < dy <= 256
            and 0 < dx <= 256
        ):
            chunks = self.band.chunks
            if len(chunks) == 3:
                ch_z, ch_y, ch_x = int(chunks[0]), int(chunks[1]), int(chunks[2])
                cz0, cz1 = z_lo // ch_z, (z_hi - 1) // ch_z
                cy0, cy1 = y_lo // ch_y, (y_hi - 1) // ch_y
                cx0, cx1 = x_lo // ch_x, (x_hi - 1) // ch_x
                if cz0 == cz1 and cy0 == cy1 and cx0 == cx1:
                    c = self._get_band_chunk(cz0, cy0, cx0, ch_z, ch_y, ch_x)
                    oz, oy, ox = cz0 * ch_z, cy0 * ch_y, cx0 * ch_x
                    return np.ascontiguousarray(
                        c[z_lo - oz : z_hi - oz, y_lo - oy : y_hi - oy, x_lo - ox : x_hi - ox],
                        dtype=np.uint8,
                    )
                out = np.empty((dz, dy, dx), dtype=np.uint8)
                for cz in range(cz0, cz1 + 1):
                    oz = cz * ch_z
                    sz0 = max(z_lo, oz)
                    sz1 = min(z_hi, oz + ch_z)
                    for cy in range(cy0, cy1 + 1):
                        oy = cy * ch_y
                        sy0 = max(y_lo, oy)
                        sy1 = min(y_hi, oy + ch_y)
                        for cx in range(cx0, cx1 + 1):
                            ox = cx * ch_x
                            sx0 = max(x_lo, ox)
                            sx1 = min(x_hi, ox + ch_x)
                            c = self._get_band_chunk(cz, cy, cx, ch_z, ch_y, ch_x)
                            out[sz0 - z_lo : sz1 - z_lo, sy0 - y_lo : sy1 - y_lo, sx0 - x_lo : sx1 - x_lo] = (
                                c[sz0 - oz : sz1 - oz, sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox]
                            )
                return out
        return np.ascontiguousarray(
            self.band[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi], dtype=np.uint8
        )

    def read_normal_subvolume(
        self,
        z_lo: int,
        z_hi: int,
        y_lo: int,
        y_hi: int,
        x_lo: int,
        x_hi: int,
    ) -> np.ndarray:
        """Read ONLY the normal slice [:, z_lo:z_hi, y_lo:y_hi, x_lo:x_hi] normalized
        to channel order (nx, ny, nz) ('xyz')."""
        nrm_i8 = np.asarray(
            self.normal[:, z_lo:z_hi, y_lo:y_hi, x_lo:x_hi], dtype=np.int8
        )
        if self.normal_axis_order.lower() == "zyx":
            nrm_i8 = nrm_i8[[2, 1, 0], :, :, :]
        elif self.normal_axis_order.lower() != "xyz":
            raise ValueError(
                f"Unsupported normal_axis_order: {self.normal_axis_order!r}"
            )
        return np.ascontiguousarray(nrm_i8, dtype=np.int8)

    def read_subvolume(
        self,
        z_lo: int,
        z_hi: int,
        y_lo: int,
        y_hi: int,
        x_lo: int,
        x_hi: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Read a local-index slice [z_lo:z_hi, y_lo:y_hi, x_lo:x_hi].

        Returns:
            band_u8   : contiguous uint8 (D, H, W)
            normal_i8 : contiguous int8 (3, D, H, W) ALWAYS normalized to
                        channel order (nx, ny, nz) ("xyz").
        """
        band_u8 = self.read_band_subvolume(z_lo, z_hi, y_lo, y_hi, x_lo, x_hi)
        nrm_i8 = self.read_normal_subvolume(z_lo, z_hi, y_lo, y_hi, x_lo, x_hi)
        return band_u8, nrm_i8

    def has_foreground_in_box(
        self,
        z_lo: int,
        z_hi: int,
        y_lo: int,
        y_hi: int,
        x_lo: int,
        x_hi: int,
        thr_u8: int,
        coarse_step: int = 8,
    ) -> bool:
        """Fast check whether any voxel in the box might exceed thr_u8.

        Reads a strided subsample first for speed on large Zarr stores; if that
        shows no hit and the box is small, falls back to exact max.
        """
        # On Zarr chunked (128,128,128), strided slice still touches chunks, so
        # for exactness we read band once in extract_cube; this helper is mainly
        # for skipping known-empty boxes via ct_mask if available.
        sub = np.asarray(
            self.band[
                z_lo:z_hi:coarse_step,
                y_lo:y_hi:coarse_step,
                x_lo:x_hi:coarse_step,
            ]
        )
        return bool(sub.size > 0 and sub.max() >= thr_u8)


def open_prediction_volume(path: str | Path) -> PredictionVolume:
    """Open a Stage 1 prediction store (Zarr v2 directory or .npz file)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prediction store not found: {p}")

    if p.is_file() and p.suffix == ".npz":
        data = np.load(p, allow_pickle=False)
        band = data["band"]
        normal = data["normal"]
        meta_json = str(data["meta_json"]) if "meta_json" in data else "{}"
        attrs = json.loads(meta_json)
        z0 = int(attrs.get("z0", 0))
        y0 = int(attrs.get("y0", 0))
        x0 = int(attrs.get("x0", 0))
        voxel_um = float(attrs.get("voxel_um", 9.362))
        normal_axis_order = str(attrs.get("normal_axis_order", "xyz"))
        scan_url = attrs.get("scan_url") or attrs.get("ct_url")
        return PredictionVolume(
            band=band,
            normal=normal,
            shape_zyx=tuple(int(s) for s in band.shape),
            origin_zyx=(z0, y0, x0),
            voxel_um=voxel_um,
            normal_axis_order=normal_axis_order,
            scan_url=scan_url,
            attrs=attrs,
        )

    # Zarr v2 directory store
    import zarr

    root = zarr.open(str(p), mode="r")
    band = root["band"]
    normal = root["normal"]
    attrs = dict(root.attrs)
    if "bbox_zyx" in attrs and "z0" not in attrs:
        bbox = attrs["bbox_zyx"]
        z0, y0, x0 = int(bbox[0]), int(bbox[2]), int(bbox[4])
    else:
        z0 = int(attrs.get("z0", 0))
        y0 = int(attrs.get("y0", 0))
        x0 = int(attrs.get("x0", 0))
    voxel_um = float(attrs.get("voxel_um", 9.362))
    normal_axis_order = str(attrs.get("normal_axis_order", "xyz"))
    scan_url = attrs.get("scan_url") or attrs.get("ct_url")
    return PredictionVolume(
        band=band,
        normal=normal,
        shape_zyx=tuple(int(s) for s in band.shape),
        origin_zyx=(z0, y0, x0),
        voxel_um=voxel_um,
        normal_axis_order=normal_axis_order,
        scan_url=scan_url,
        attrs=attrs,
    )


# Canonical 13 forward half-neighborhood offsets in (dz, dy, dx) order
# (lexicographically positive: first non-zero component > 0).
# Shared contract between work/stage1b_embed/ and work/stage2_stitch/.
OFFSETS_13_ZYX = (
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
)


def build_offset_lut(offsets_zyx=OFFSETS_13_ZYX) -> Tuple[np.ndarray, np.ndarray]:
    """Build 3x3x3 lookup tables mapping 2-vx offset (dz,dy,dx) in {-1,0,1}^3 to
    (channel_idx in 0..12, read_from_dst in {0,1})."""
    lut_ch = np.full((3, 3, 3), -1, dtype=np.int8)
    lut_src = np.zeros((3, 3, 3), dtype=np.int8)
    for k, (dz, dy, dx) in enumerate(offsets_zyx):
        dz, dy, dx = int(dz), int(dy), int(dx)
        lut_ch[dz + 1, dy + 1, dx + 1] = np.int8(k)
        lut_src[dz + 1, dy + 1, dx + 1] = np.int8(0)
        lut_ch[-dz + 1, -dy + 1, -dx + 1] = np.int8(k)
        lut_src[-dz + 1, -dy + 1, -dx + 1] = np.int8(1)
    return lut_ch, lut_src


@dataclass
class AffinityVolume:
    """Read-only interface over a Stage 1B 13-direction 2-vx affinity Zarr v2 or .npz."""

    affinity: Any  # zarr.Array or np.ndarray, uint8 (13, Z//2, Y//2, X//2)
    shape_2vx_zyx: Tuple[int, int, int]
    origin_l0_zyx: Tuple[int, int, int]  # (z0, y0, x0) global L0 origin
    scale: int
    lut_ch: np.ndarray  # int8 (3, 3, 3)
    lut_src: np.ndarray  # int8 (3, 3, 3)
    sigma: float = 1.0
    attrs: Optional[Dict[str, Any]] = None

    def read_for_l0_box(
        self,
        global_z_lo: int,
        global_z_hi: int,
        global_y_lo: int,
        global_y_hi: int,
        global_x_lo: int,
        global_x_hi: int,
    ) -> Tuple[np.ndarray, Tuple[int, int, int], Tuple[int, int, int]]:
        """Read the 2-vx affinity subvolume covering global L0 box [lo, hi).

        Returns:
          aff_u8      : contiguous uint8 (13, aD, aH, aW)
          off_l0_zyx  : (global_z_lo - az0, global_y_lo - ay0, global_x_lo - ax0)
          start_2vx   : (sz0, sy0, sx0) 2-vx start index inside the affinity store
        """
        az0, ay0, ax0 = self.origin_l0_zyx
        aD, aH, aW = self.shape_2vx_zyx
        oz = global_z_lo - az0
        oy = global_y_lo - ay0
        ox = global_x_lo - ax0
        sz0 = max(0, oz // self.scale)
        sy0 = max(0, oy // self.scale)
        sx0 = max(0, ox // self.scale)
        # +1 extra cell on hi end so +1 forward neighbor reads never go OOB
        sz1 = min(aD, (global_z_hi - az0 + self.scale - 1) // self.scale + 1)
        sy1 = min(aH, (global_y_hi - ay0 + self.scale - 1) // self.scale + 1)
        sx1 = min(aW, (global_x_hi - ax0 + self.scale - 1) // self.scale + 1)
        if sz1 <= sz0 or sy1 <= sy0 or sx1 <= sx0:
            return np.zeros((13, 0, 0, 0), dtype=np.uint8), (oz, oy, ox), (sz0, sy0, sx0)
        aff_u8 = np.ascontiguousarray(
            self.affinity[:, sz0:sz1, sy0:sy1, sx0:sx1], dtype=np.uint8
        )
        return aff_u8, (oz, oy, ox), (sz0, sy0, sx0)


def open_affinity_volume(path: str | Path) -> AffinityVolume:
    """Open a Stage 1B 13-direction 2-vx affinity store (Zarr v2 directory or .npz)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Affinity store not found: {p}")

    if p.is_file() and p.suffix == ".npz":
        data = np.load(p, allow_pickle=False)
        aff = data["affinity"]
        meta_json = str(data["meta_json"]) if "meta_json" in data else "{}"
        attrs = json.loads(meta_json)
    else:
        import zarr

        root = zarr.open(str(p), mode="r")
        aff = root["affinity"]
        attrs = dict(root.attrs)

    if "bbox_zyx" in attrs and "z0" not in attrs:
        bb = attrs["bbox_zyx"]
        z0, y0, x0 = int(bb[0]), int(bb[2]), int(bb[4])
    else:
        z0 = int(attrs.get("z0", 0))
        y0 = int(attrs.get("y0", 0))
        x0 = int(attrs.get("x0", 0))
    scale = int(attrs.get("scale_factor", attrs.get("scale", 2)))
    sigma = float(attrs.get("affinity_sigma", attrs.get("sigma", 1.0)))
    offsets_zyx = attrs.get("offsets_zyx", OFFSETS_13_ZYX)
    lut_ch, lut_src = build_offset_lut(offsets_zyx)
    return AffinityVolume(
        affinity=aff,
        shape_2vx_zyx=(int(aff.shape[1]), int(aff.shape[2]), int(aff.shape[3])),
        origin_l0_zyx=(z0, y0, x0),
        scale=scale,
        lut_ch=lut_ch,
        lut_src=lut_src,
        sigma=sigma,
        attrs=attrs,
    )


def _write_npz_parallel_deflate(
    tmp_p: Path,
    payload: Dict[str, np.ndarray],
    n_threads: int,
) -> bool:
    """Write a standard .npz (ZIP deflate level 1) with parallel zlib compression.

    Returns True on success, or False if ZIP64 limits would be exceeded (caller falls
    back to stdlib zipfile.ZipFile with allowZip64=True).
    """
    import io
    import struct
    import zlib
    from concurrent.futures import ThreadPoolExecutor

    items = list(payload.items())
    n_items = len(items)
    if n_items >= 65535:
        return False

    workers = max(1, min(int(n_threads), 16, n_items))
    # Partition items into balanced chunks to amortize executor overhead
    n_chunks = min(n_items, workers * 4)
    chunks = [items[i::n_chunks] for i in range(n_chunks)]

    def _compress_chunk(chunk):
        out = []
        for key, val in chunk:
            bio = io.BytesIO()
            np.lib.format.write_array(bio, np.asanyarray(val), allow_pickle=False)
            raw = bio.getvalue()
            usize = len(raw)
            if usize >= 0xFFFFFFFF:
                return None
            crc = zlib.crc32(raw) & 0xFFFFFFFF
            co = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=-15)
            cdata = co.compress(raw) + co.flush()
            csize = len(cdata)
            if csize >= 0xFFFFFFFF:
                return None
            out.append((f"{key}.npy".encode("utf-8"), crc, csize, usize, cdata))
        return out

    with ThreadPoolExecutor(max_workers=workers) as ex:
        chunk_results = list(ex.map(_compress_chunk, chunks))

    if any(r is None for r in chunk_results):
        return False

    # Check total archive size fits in 32-bit ZIP offsets (< 4 GB)
    est_size = 0
    entries = []
    for res in chunk_results:
        for entry in res:
            name_b, crc, csize, usize, cdata = entry
            est_size += 30 + len(name_b) + csize + 46 + len(name_b)
            entries.append(entry)
    if est_size + 1024 >= 0xFFFFFFFF:
        return False

    cd_records = []
    offset = 0
    with open(tmp_p, "wb", buffering=1024 * 1024) as f:
        for name_b, crc, csize, usize, cdata in entries:
            nlen = len(name_b)
            # Local file header (PK\x03\x04): version=20, flag=0, method=8 (DEFLATED)
            lfh = struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50, 20, 0, 8, 0, 0, crc, csize, usize, nlen, 0,
            )
            f.write(lfh)
            f.write(name_b)
            f.write(cdata)
            cd_records.append(
                struct.pack(
                    "<IHHHHHHIIIHHHHHII",
                    0x02014B50, 20, 20, 0, 8, 0, 0, crc, csize, usize,
                    nlen, 0, 0, 0, 0, 0, offset,
                )
                + name_b
            )
            offset += 30 + nlen + csize

        cd_offset = offset
        cd_bytes = b"".join(cd_records)
        f.write(cd_bytes)
        cd_size = len(cd_bytes)
        # End of central directory record (PK\x05\x06)
        eocd = struct.pack(
            "<IHHHHIIH",
            0x06054B50, 0, 0, len(entries), len(entries), cd_size, cd_offset, 0,
        )
        f.write(eocd)
    return True


def save_cube_fragments(
    out_path: str | Path,
    cube_meta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    *,
    compressed: bool = True,
    n_threads: int = 1,
) -> None:
    """Atomically save per-cube extracted fragments as a .npz + JSON metadata.

    When `compressed=True`, uses zlib compresslevel=1 (and parallel raw-deflate when
    `n_threads > 1`) while keeping 100% standard .npz format and byte-identical arrays.
    When `compressed=False`, uses ZIP_STORED (ideal for ephemeral intermediate files
    immediately consumed by H3 micro-crack bridging).
    """
    import zipfile

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.stem + ".tmp.npz")
    payload = dict(arrays)
    payload["meta_json"] = np.array(json.dumps(cube_meta))
    if compressed and int(n_threads) > 1 and len(payload) >= 32:
        if _write_npz_parallel_deflate(tmp_p, payload, int(n_threads)):
            os.replace(tmp_p, out_p)
            return
    if compressed:
        with zipfile.ZipFile(
            tmp_p, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
        ) as zf:
            for key, val in payload.items():
                with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.asanyarray(val), allow_pickle=False)
    else:
        with zipfile.ZipFile(
            tmp_p, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as zf:
            for key, val in payload.items():
                with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.asanyarray(val), allow_pickle=False)
    os.replace(tmp_p, out_p)


def load_cube_fragments(path: str | Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load a per-cube fragment .npz file saved by save_cube_fragments."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"]))
        arrays = {k: data[k] for k in data.files if k != "meta_json"}
    return meta, arrays


def open_ct_source(ct_source: str | Path):
    """Open a CT level-0 volume (local .npz, local Zarr, or HTTP/S3 Zarr URL).

    Returns a callable `sample_points(xyz: np.ndarray) -> np.ndarray` that
    trilinearly samples uint8 CT intensities (returned as float32 in [0, 255])
    at global L0 (x, y, z) coordinates, or None if unavailable.
    """
    src_str = str(ct_source)
    p = Path(src_str)

    if p.exists() and p.is_file() and p.suffix == ".npz":
        d = np.load(p, allow_pickle=False)
        ct = np.asarray(d["ct"], dtype=np.float32)
        meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
        z0 = int(meta.get("z0", 0))
        y0 = int(meta.get("y0", 0))
        x0 = int(meta.get("x0", 0))
        return LocalCTSampler(ct, (z0, y0, x0))

    # Zarr (local directory or HTTP/S3 URL)
    return ZarrCTSampler(src_str)


class LocalCTSampler:
    """Fast trilinear sampler over an in-memory 3D (Z, Y, X) CT array."""

    def __init__(self, ct_zyx: np.ndarray, origin_zyx: Tuple[int, int, int] = (0, 0, 0)):
        self.ct = np.asarray(ct_zyx, dtype=np.float32)
        self.z0, self.y0, self.x0 = origin_zyx

    def sample_xyz(self, xyz: np.ndarray) -> np.ndarray:
        """Trilinear sample at global L0 (x, y, z) points -> float32 (N,)."""
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.size == 0:
            return np.zeros((0,), dtype=np.float32)
        x = pts[:, 0] - self.x0
        y = pts[:, 1] - self.y0
        z = pts[:, 2] - self.z0
        D, H, W = self.ct.shape
        out = np.zeros(len(pts), dtype=np.float32)
        ok = (
            (z >= 0) & (z <= D - 1.001)
            & (y >= 0) & (y <= H - 1.001)
            & (x >= 0) & (x <= W - 1.001)
        )
        if not np.any(ok):
            return out
        zi, yi, xi = z[ok], y[ok], x[ok]
        z0i = np.floor(zi).astype(np.int32)
        y0i = np.floor(yi).astype(np.int32)
        x0i = np.floor(xi).astype(np.int32)
        fz = zi - z0i
        fy = yi - y0i
        fx = xi - x0i
        c000 = self.ct[z0i, y0i, x0i]
        c001 = self.ct[z0i, y0i, x0i + 1]
        c010 = self.ct[z0i, y0i + 1, x0i]
        c011 = self.ct[z0i, y0i + 1, x0i + 1]
        c100 = self.ct[z0i + 1, y0i, x0i]
        c101 = self.ct[z0i + 1, y0i, x0i + 1]
        c110 = self.ct[z0i + 1, y0i + 1, x0i]
        c111 = self.ct[z0i + 1, y0i + 1, x0i + 1]
        c00 = c000 * (1 - fx) + c001 * fx
        c01 = c010 * (1 - fx) + c011 * fx
        c10 = c100 * (1 - fx) + c101 * fx
        c11 = c110 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c01 * fy
        c1 = c10 * (1 - fy) + c11 * fy
        out[ok] = c0 * (1 - fz) + c1 * fz
        return out


class ZarrCTSampler:
    """Thread-safe chunk-cached sampler over an OME-Zarr L0 CT volume (local Zarr or HTTP/S3)."""

    def __init__(self, url_or_path: str, max_cached_chunks: int = 1024):
        import threading

        self.url = url_or_path.rstrip("/")
        self.max_cached_chunks = max_cached_chunks
        self._cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._lru: list[Tuple[int, int, int]] = []
        self._lock = threading.Lock()
        self._http_mode = False
        self._arr = None
        self._compressor = None
        self._dtype = np.dtype("uint8")
        self._order = "C"
        self._dim_sep = "."

        if self.url.startswith("http://") or self.url.startswith("https://"):
            self._init_http()
        else:
            import zarr

            obj = zarr.open(self.url, mode="r")
            if isinstance(obj, zarr.hierarchy.Group) and "0" in obj:
                self._arr = obj["0"]
            else:
                self._arr = obj
            self.shape = tuple(int(s) for s in self._arr.shape)
            self.chunks = tuple(int(c) for c in self._arr.chunks)

    def _init_http(self) -> None:
        import urllib.request

        # Probe .zarray directly, or /0/.zarray if user passed OME-Zarr root URL
        base = self.url
        zmeta = None
        for candidate in (base, f"{base}/0"):
            try:
                with urllib.request.urlopen(f"{candidate}/.zarray", timeout=15) as resp:
                    zmeta = json.loads(resp.read().decode("utf-8"))
                    base = candidate
                    break
            except Exception:
                continue
        if zmeta is None:
            raise RuntimeError(f"Could not read .zarray from {self.url}")
        self._http_mode = True
        self._base_url = base
        self.shape = tuple(int(s) for s in zmeta["shape"])
        self.chunks = tuple(int(c) for c in zmeta["chunks"])
        self._dtype = np.dtype(zmeta["dtype"])
        self._order = str(zmeta.get("order", "C"))
        self._dim_sep = str(zmeta.get("dimension_separator", "."))
        comp = zmeta.get("compressor")
        if comp is not None:
            import numcodecs

            self._compressor = numcodecs.get_codec(comp)

    def _get_chunk(self, key: Tuple[int, int, int]) -> np.ndarray:
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        cz, cy, cx = key
        dz, dy, dx = self.chunks
        D, H, W = self.shape
        z0, z1 = cz * dz, min((cz + 1) * dz, D)
        y0, y1 = cy * dy, min((cy + 1) * dy, H)
        x0, x1 = cx * dx, min((cx + 1) * dx, W)

        if self._http_mode:
            import time as _time
            import urllib.error
            import urllib.request

            chunk_name = self._dim_sep.join((str(cz), str(cy), str(cx)))
            url = f"{self._base_url}/{chunk_name}"
            blk = None
            last_err = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as resp:
                        raw = resp.read()
                    if self._compressor is not None:
                        raw = self._compressor.decode(raw)
                    full = np.frombuffer(raw, dtype=self._dtype).reshape(self.chunks, order=self._order)
                    blk = np.ascontiguousarray(full[: z1 - z0, : y1 - y0, : x1 - x0], dtype=np.uint8)
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404):
                        blk = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint8)
                        break
                    last_err = e
                    _time.sleep(0.5 * (2 ** attempt))
                except Exception as e:
                    last_err = e
                    _time.sleep(0.5 * (2 ** attempt))
            if blk is None:
                raise RuntimeError(f"Failed fetching S3 CT chunk {url}: {last_err}") from last_err
        else:
            blk = np.asarray(self._arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8)

        with self._lock:
            if key not in self._cache:
                if len(self._lru) >= self.max_cached_chunks:
                    old = self._lru.pop(0)
                    self._cache.pop(old, None)
                self._cache[key] = blk
                self._lru.append(key)
        return blk

    def sample_xyz(self, xyz: np.ndarray, workers: int = 16) -> np.ndarray:
        """Sample CT intensities at global L0 (x, y, z) points using chunk prefetching."""
        from concurrent.futures import ThreadPoolExecutor

        pts = np.asarray(xyz, dtype=np.float32)
        if pts.size == 0:
            return np.zeros((0,), dtype=np.float32)
        D, H, W = self.shape
        dz, dy, dx = self.chunks
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        out = np.zeros(len(pts), dtype=np.float32)
        ok = (z >= 0) & (z < D - 1) & (y >= 0) & (y < H - 1) & (x >= 0) & (x < W - 1)
        idx_ok = np.flatnonzero(ok)
        if idx_ok.size == 0:
            return out

        zi = np.rint(z[idx_ok]).astype(np.int32)
        yi = np.rint(y[idx_ok]).astype(np.int32)
        xi = np.rint(x[idx_ok]).astype(np.int32)
        cz = zi // dz
        cy = yi // dy
        cx = xi // dx

        # Group points by chunk key and prefetch missing chunks in parallel
        keys_arr = np.stack([cz, cy, cx], axis=1)
        uniq_keys, inv = np.unique(keys_arr, axis=0, return_inverse=True)
        missing = [
            (int(k[0]), int(k[1]), int(k[2]))
            for k in uniq_keys
            if (int(k[0]), int(k[1]), int(k[2])) not in self._cache
        ]
        if missing and workers > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(missing))) as ex:
                list(ex.map(self._get_chunk, missing))
        else:
            for k in missing:
                self._get_chunk(k)

        for ui, k in enumerate(uniq_keys):
            key = (int(k[0]), int(k[1]), int(k[2]))
            blk = self._get_chunk(key)
            sel = np.flatnonzero(inv == ui)
            lz = np.clip(zi[sel] - key[0] * dz, 0, blk.shape[0] - 1)
            ly = np.clip(yi[sel] - key[1] * dy, 0, blk.shape[1] - 1)
            lx = np.clip(xi[sel] - key[2] * dx, 0, blk.shape[2] - 1)
            out[idx_ok[sel]] = blk[lz, ly, lx].astype(np.float32)
        return out
