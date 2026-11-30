"""High-throughput S3/local Zarr v2 CT streaming reader and Stage 1 Zarr v2 writer."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi


def _http_get_bytes(url: str, *, retries: int = 6, timeout: float = 60.0) -> Optional[bytes]:
    """Fetch URL bytes with retry/backoff; returns None on 403/404 (absent Zarr chunk)."""
    try:
        import urllib3
        pool = _get_http_pool()
        for attempt in range(retries):
            try:
                resp = pool.request("GET", url, timeout=timeout, retries=False)
                if resp.status == 200:
                    return resp.data
                if resp.status in (403, 404):
                    return None
            except Exception:
                pass
            time.sleep(min(8.0, 0.5 * (attempt + 1)))
        raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")
    except ImportError:
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except OSError:
                pass
            time.sleep(min(8.0, 0.5 * (attempt + 1)))
        raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


_HTTP_POOL = None


def _get_http_pool():
    global _HTTP_POOL
    if _HTTP_POOL is None:
        import urllib3
        _HTTP_POOL = urllib3.PoolManager(
            num_pools=16,
            maxsize=64,
            headers={"User-Agent": "qual-reverse-eng-stage1/1.0"},
        )
    return _HTTP_POOL


class ZarrCTReader:
    """Fast threaded chunk reader for remote HTTP(S) or local Zarr v2 uint8 CT volumes.

    Optionally loads the L4 pyramid level (`../4`) once to build a conservatively
    dilated foreground mask so empty air chunks (~80% of PHerc0257) are skipped
    without issuing any HTTP requests.
    """

    def __init__(
        self,
        url_or_path: str,
        *,
        ct_threshold: int = 5,
        use_l4_mask: bool = True,
        l4_dilate_voxels: int = 2,
    ) -> None:
        self.source = url_or_path.rstrip("/")
        self.is_remote = self.source.startswith(("http://", "https://"))
        self.ct_threshold = int(ct_threshold)

        zarray_raw = self._read_raw(".zarray")
        if zarray_raw is None:
            raise FileNotFoundError(f"Missing .zarray at {self.source}")
        spec = json.loads(zarray_raw.decode("utf-8"))
        self.shape: Tuple[int, int, int] = tuple(int(v) for v in spec["shape"])
        self.chunks: Tuple[int, int, int] = tuple(int(v) for v in spec["chunks"])
        self.dtype = np.dtype(spec["dtype"])
        self.fill_value = int(spec.get("fill_value") or 0)
        self.sep = spec.get("dimension_separator", ".")
        self.order = spec.get("order", "C")
        self.codec = None
        if spec.get("compressor"):
            from numcodecs import get_codec
            self.codec = get_codec(spec["compressor"])

        if len(self.shape) != 3 or self.dtype != np.uint8:
            raise ValueError(f"Expected 3D uint8 CT Zarr, got shape={self.shape}, dtype={self.dtype}")

        self.l4_mask: Optional[np.ndarray] = None
        self.l4_scale: Tuple[float, float, float] = (16.0, 16.0, 16.0)
        if use_l4_mask:
            self._try_load_l4_mask(dilate_voxels=l4_dilate_voxels)

    def _read_raw(self, relpath: str) -> Optional[bytes]:
        if self.is_remote:
            return _http_get_bytes(f"{self.source}/{relpath}")
        p = Path(self.source) / relpath
        if not p.exists():
            return None
        return p.read_bytes()

    def _try_load_l4_mask(self, *, dilate_voxels: int = 2) -> None:
        # Parent OME-Zarr level 4 sits at sibling "4" when source ends with "/0"
        if not self.source.endswith("/0"):
            return
        l4_root = self.source[:-2] + "/4"
        try:
            l4_reader = ZarrCTReader(l4_root, ct_threshold=self.ct_threshold, use_l4_mask=False)
            l4_vol = l4_reader.fetch_block(
                0, l4_reader.shape[0], 0, l4_reader.shape[1], 0, l4_reader.shape[2], workers=16
            )
            fg = l4_vol > self.ct_threshold
            if dilate_voxels > 0:
                fg = ndi.binary_dilation(fg, iterations=dilate_voxels)
            self.l4_mask = fg
            self.l4_scale = tuple(self.shape[i] / float(l4_reader.shape[i]) for i in range(3))
        except Exception:
            self.l4_mask = None

    def chunk_might_have_fg(self, cz: int, cy: int, cx: int) -> bool:
        if self.l4_mask is None:
            return True
        cz_lo, cz_hi = cz * self.chunks[0], min(self.shape[0], (cz + 1) * self.chunks[0])
        cy_lo, cy_hi = cy * self.chunks[1], min(self.shape[1], (cy + 1) * self.chunks[1])
        cx_lo, cx_hi = cx * self.chunks[2], min(self.shape[2], (cx + 1) * self.chunks[2])
        s = self.l4_scale
        lz0 = max(0, int(np.floor(cz_lo / s[0])) - 1)
        lz1 = min(self.l4_mask.shape[0], int(np.ceil(cz_hi / s[0])) + 1)
        ly0 = max(0, int(np.floor(cy_lo / s[1])) - 1)
        ly1 = min(self.l4_mask.shape[1], int(np.ceil(cy_hi / s[1])) + 1)
        lx0 = max(0, int(np.floor(cx_lo / s[2])) - 1)
        lx1 = min(self.l4_mask.shape[2], int(np.ceil(cx_hi / s[2])) + 1)
        return bool(self.l4_mask[lz0:lz1, ly0:ly1, lx0:lx1].any())

    def region_might_have_fg(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> bool:
        if self.l4_mask is None:
            return True
        s = self.l4_scale
        lz0 = max(0, int(np.floor(z0 / s[0])) - 1)
        lz1 = min(self.l4_mask.shape[0], int(np.ceil(z1 / s[0])) + 1)
        ly0 = max(0, int(np.floor(y0 / s[1])) - 1)
        ly1 = min(self.l4_mask.shape[1], int(np.ceil(y1 / s[1])) + 1)
        lx0 = max(0, int(np.floor(x0 / s[2])) - 1)
        lx1 = min(self.l4_mask.shape[2], int(np.ceil(x1 / s[2])) + 1)
        return bool(self.l4_mask[lz0:lz1, ly0:ly1, lx0:lx1].any())

    def fetch_block(
        self,
        z0: int, z1: int,
        y0: int, y1: int,
        x0: int, x1: int,
        *,
        workers: int = 32,
    ) -> np.ndarray:
        """Fetch uint8 CT array of shape `(z1-z0, y1-y0, x1-x0)` in parallel."""
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill_value, dtype=np.uint8)
        cz_range = range(z0 // self.chunks[0], (z1 - 1) // self.chunks[0] + 1)
        cy_range = range(y0 // self.chunks[1], (y1 - 1) // self.chunks[1] + 1)
        cx_range = range(x0 // self.chunks[2], (x1 - 1) // self.chunks[2] + 1)

        keys = [
            (cz, cy, cx)
            for cz, cy, cx in product(cz_range, cy_range, cx_range)
            if self.chunk_might_have_fg(cz, cy, cx)
        ]
        if not keys:
            return out

        ch_z, ch_y, ch_x = self.chunks

        def _fetch_one(key: Tuple[int, int, int]):
            cz, cy, cx = key
            body = self._read_raw(self.sep.join((str(cz), str(cy), str(cx))))
            if body is None:
                return key, None
            buf = self.codec.decode(body) if self.codec is not None else body
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.chunks, order=self.order)
            return key, arr

        if workers <= 1 or len(keys) == 1:
            results = (_fetch_one(k) for k in keys)
            for (cz, cy, cx), block in results:
                if block is None:
                    continue
                sz, sy, sx = cz * ch_z, cy * ch_y, cx * ch_x
                lz0, lz1 = max(sz, z0), min(sz + ch_z, z1)
                ly0, ly1 = max(sy, y0), min(sy + ch_y, y1)
                lx0, lx1 = max(sx, x0), min(sx + ch_x, x1)
                out[lz0 - z0 : lz1 - z0, ly0 - y0 : ly1 - y0, lx0 - x0 : lx1 - x0] = block[
                    lz0 - sz : lz1 - sz, ly0 - sy : ly1 - sy, lx0 - sx : lx1 - sx
                ]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for (cz, cy, cx), block in pool.map(_fetch_one, keys):
                    if block is None:
                        continue
                    sz, sy, sx = cz * ch_z, cy * ch_y, cx * ch_x
                    lz0, lz1 = max(sz, z0), min(sz + ch_z, z1)
                    ly0, ly1 = max(sy, y0), min(sy + ch_y, y1)
                    lx0, lx1 = max(sx, x0), min(sx + ch_x, x1)
                    out[lz0 - z0 : lz1 - z0, ly0 - y0 : ly1 - y0, lx0 - x0 : lx1 - x0] = block[
                        lz0 - sz : lz1 - sz, ly0 - sy : ly1 - sy, lx0 - sx : lx1 - sx
                    ]
        return out


class Stage1ZarrWriter:
    """Resumable Zarr v2 writer implementing the locked Stage 1 -> Stage 2 schema.

    Schema:
      - band:    uint8, (Z, Y, X),    chunks (128, 128, 128),    fill 0
      - normal:  int8,  (3, Z, Y, X), chunks (3, 128, 128, 128), fill 0  [nx, ny, nz in XYZ order]
      - ct_mask: uint8, (Z, Y, X),    chunks (128, 128, 128),    fill 0
    """

    def __init__(
        self,
        out_path: str | Path,
        *,
        bbox_zyx: Tuple[int, int, int, int, int, int],
        metadata: Dict[str, Any],
        chunk_size: int = 128,
        resume: bool = True,
        clevel: int = 3,
        write_empty_chunks: bool = True,
        write_workers: int = 1,
    ) -> None:
        import zarr
        from numcodecs import Blosc

        self.root_path = Path(out_path)
        self.bbox_zyx = tuple(int(v) for v in bbox_zyx)
        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = self.bbox_zyx
        self.shape_zyx = (self.z1 - self.z0, self.y1 - self.y0, self.x1 - self.x0)
        self.chunk_size = int(chunk_size)
        self.write_workers = max(1, int(write_workers))
        self._write_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.write_workers)
            if self.write_workers > 1
            else None
        )
        self.state_path = self.root_path / ".completed_macro_tiles.json"

        # Canonical provenance dict checked on resume
        self.provenance = {
            "schema_version": 1,
            "bbox_zyx": list(self.bbox_zyx),
            "bbox": list(self.bbox_zyx),
            "z0": self.z0,
            "y0": self.y0,
            "x0": self.x0,
            "z1": self.z1,
            "y1": self.y1,
            "x1": self.x1,
            "shape_zyx": list(self.shape_zyx),
            "spatial_axes": ["z", "y", "x"],
            "normal_axis_order": "xyz",
            "normal_channel_meaning": [
                "nx (axis 2 / X)",
                "ny (axis 1 / Y)",
                "nz (axis 0 / Z)",
            ],
            "normal_encoding": "int8_round_127",
            "normal_sign_invariant": True,
            "band_encoding": "uint8_round_255",
            "chunk_size": self.chunk_size,
            **metadata,
        }
        # Ensure ct_url alias is present alongside scan_url
        if "scan_url" in self.provenance and "ct_url" not in self.provenance:
            self.provenance["ct_url"] = self.provenance["scan_url"]

        self.config_hash = hashlib.sha256(
            json.dumps(self.provenance, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

        compressor = Blosc(cname="zstd", clevel=int(clevel), shuffle=Blosc.BITSHUFFLE)
        exists = (self.root_path / ".zgroup").exists()
        self._existed_on_open = exists
        if exists and not resume:
            raise FileExistsError(
                f"Output Zarr already exists at {self.root_path} (pass --resume to continue)"
            )

        self.root_path.mkdir(parents=True, exist_ok=True)
        store = zarr.DirectoryStore(str(self.root_path))
        self.group = zarr.open_group(store=store, mode="a")

        if exists:
            existing_hash = self.group.attrs.get("config_hash")
            if existing_hash and existing_hash != self.config_hash:
                raise ValueError(
                    f"Existing Zarr at {self.root_path} has incompatible config_hash "
                    f"({existing_hash} != {self.config_hash}); use a new output path."
                )
            self.band = self.group["band"]
            self.normal = self.group["normal"]
            self.ct_mask = self.group["ct_mask"]
        else:
            sz, sy, sx = self.shape_zyx
            ch = self.chunk_size
            self.band = self.group.create_dataset(
                "band",
                shape=(sz, sy, sx),
                chunks=(ch, ch, ch),
                dtype="u1",
                fill_value=0,
                compressor=compressor,
                dimension_separator="/",
                write_empty_chunks=bool(write_empty_chunks),
            )
            self.normal = self.group.create_dataset(
                "normal",
                shape=(3, sz, sy, sx),
                chunks=(3, ch, ch, ch),
                dtype="i1",
                fill_value=0,
                compressor=compressor,
                dimension_separator="/",
                write_empty_chunks=bool(write_empty_chunks),
            )
            self.ct_mask = self.group.create_dataset(
                "ct_mask",
                shape=(sz, sy, sx),
                chunks=(ch, ch, ch),
                dtype="u1",
                fill_value=0,
                compressor=compressor,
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
    def tile_key(bbox: Tuple[int, int, int, int, int, int]) -> str:
        return "_".join(str(v) for v in bbox)

    def is_completed(self, bbox: Tuple[int, int, int, int, int, int]) -> bool:
        return self.tile_key(bbox) in self.completed

    def mark_completed(self, bbox: Tuple[int, int, int, int, int, int]) -> None:
        self.completed.add(self.tile_key(bbox))
        payload = {
            "config_hash": self.config_hash,
            "completed": sorted(self.completed),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _clear_empty_region(
        self, lz0: int, lz1: int, ly0: int, ly1: int, lx0: int, lx1: int
    ) -> None:
        """Ensure an all-zero region reads back as 0 (no-op on fresh Zarr; deletes stale chunks on resume)."""
        if not self._existed_on_open:
            return
        ch = self.chunk_size
        aligned = (
            lz0 % ch == 0 and ly0 % ch == 0 and lx0 % ch == 0
            and (lz1 % ch == 0 or lz1 == self.shape_zyx[0])
            and (ly1 % ch == 0 or ly1 == self.shape_zyx[1])
            and (lx1 % ch == 0 or lx1 == self.shape_zyx[2])
        )
        if aligned:
            for cz in range(lz0 // ch, (lz1 - 1) // ch + 1):
                for cy in range(ly0 // ch, (ly1 - 1) // ch + 1):
                    for cx in range(lx0 // ch, (lx1 - 1) // ch + 1):
                        for p in (
                            self.root_path / "band" / str(cz) / str(cy) / str(cx),
                            self.root_path / "ct_mask" / str(cz) / str(cy) / str(cx),
                            self.root_path / "normal" / "0" / str(cz) / str(cy) / str(cx),
                        ):
                            try:
                                p.unlink()
                            except FileNotFoundError:
                                pass
        else:
            dz, dy, dx = lz1 - lz0, ly1 - ly0, lx1 - lx0
            self.band[lz0:lz1, ly0:ly1, lx0:lx1] = np.zeros((dz, dy, dx), dtype=np.uint8)
            self.normal[:, lz0:lz1, ly0:ly1, lx0:lx1] = np.zeros((3, dz, dy, dx), dtype=np.int8)
            self.ct_mask[lz0:lz1, ly0:ly1, lx0:lx1] = np.zeros((dz, dy, dx), dtype=np.uint8)

    def clear_macro_tile(self, bbox: Tuple[int, int, int, int, int, int]) -> None:
        """Fast all-zero clear for an empty macro-tile (no-op on fresh Zarr)."""
        gz0, gz1, gy0, gy1, gx0, gx1 = bbox
        self._clear_empty_region(
            gz0 - self.z0, gz1 - self.z0,
            gy0 - self.y0, gy1 - self.y0,
            gx0 - self.x0, gx1 - self.x0,
        )

    def write_strip(
        self,
        gz0: int, gz1: int,
        gy0: int, gy1: int,
        gx0: int, gx1: int,
        band_u8: Optional[np.ndarray],
        normal_i8: Optional[np.ndarray],
        mask_u8: Optional[np.ndarray],
    ) -> None:
        """Write a finalized strip at global coordinates into local Zarr coordinates.

        When `band_u8 is None`, treats the entire strip as all-zero (`fill_value=0`).
        When `write_workers > 1` and the strip spans multiple Y-chunks, compresses and
        writes disjoint Y-chunk bands concurrently across threads.
        """
        lz0, lz1 = gz0 - self.z0, gz1 - self.z0
        ly0, ly1 = gy0 - self.y0, gy1 - self.y0
        lx0, lx1 = gx0 - self.x0, gx1 - self.x0

        if band_u8 is None or normal_i8 is None or mask_u8 is None:
            self._clear_empty_region(lz0, lz1, ly0, ly1, lx0, lx1)
            return

        ch = self.chunk_size
        if self._write_pool is not None and (ly0 % ch == 0) and (ly1 - ly0) > ch:
            y_bands = [(y, min(ly1, y + ch)) for y in range(ly0, ly1, ch)]

            def _write_y(yb: Tuple[int, int]) -> None:
                ya, yb_end = yb
                sa, sb = ya - ly0, yb_end - ly0
                self.band[lz0:lz1, ya:yb_end, lx0:lx1] = band_u8[:, sa:sb, :]
                self.normal[:, lz0:lz1, ya:yb_end, lx0:lx1] = normal_i8[:, :, sa:sb, :]
                self.ct_mask[lz0:lz1, ya:yb_end, lx0:lx1] = mask_u8[:, sa:sb, :]

            futs = [self._write_pool.submit(_write_y, yb) for yb in y_bands]
            for f in futs:
                f.result()
        else:
            self.band[lz0:lz1, ly0:ly1, lx0:lx1] = band_u8
            self.normal[:, lz0:lz1, ly0:ly1, lx0:lx1] = normal_i8
            self.ct_mask[lz0:lz1, ly0:ly1, lx0:lx1] = mask_u8

    def close(self) -> None:
        if self._write_pool is not None:
            self._write_pool.shutdown(wait=True)
            self._write_pool = None
