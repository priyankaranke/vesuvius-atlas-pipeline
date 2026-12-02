#!/usr/bin/env python3
"""Train Atlas-Large (Full DINOvol ViT + Wide 3D Decoder + Joint 2-vx Sheet Embedding) on ATLAS-15k.

100% clean Round-1 GT-only training:
- STRICTLY NO pseudo-labeling and NO self-training!
- STRICT zero-leakage verification on startup against `split_audit.json` and exclusion boxes.
- On-the-fly monotone void-first geometric compression (`SheetCompaction`) deforming CT & GT
  surface points + covariant normals + 2-vx sheet instances identically.
- Exact 3D flips + XY 90-deg rotations (with normal equivariance) + intensity jitter.
- Two-phase schedule: Phase A (frozen backbone warmup) -> Phase B (full backbone + decoder LLRD),
  BF16 autocast, backbone gradient checkpointing, cosine LR schedule, EMA weights.
- Evaluates EVERY eval checkpoint on held-out PHerc0211 (`val_pherc0211`) + cross-scroll val
  (`val_pherc0257`, `val_pherc0358`), logging `band_dice`, `band_bce`, `normal_deg`,
  `embed_roc_auc`, and `embed_sep_ratio`.
- Includes `--eval-baseline` mode to score `atlas-mini-h` + `embed2vx_best.pt` on the exact same
  held-out validation sets for apples-to-apples verification.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .compression import SheetCompaction, estimate_sheet_normal_zyx, sample_compression_factors
from .losses import ValidationAccumulator, atlas_large_loss
from .model import AtlasLarge, AtlasLargeConfig, load_atlas_large
from .prepare_dataset import (
    DEFAULT_EXCLUDE_BBOXES,
    DEFAULT_VAL_BBOXES,
    DEFAULT_VAL_SCROLLS,
    SRC_HALO,
    SRC_SIDE,
    ExclusionBox,
    window_overlaps_exclusion,
)
from .targets import MARGIN, SIDE, apply_3d_geometric_augment, rasterize_all_targets


def load_callable(spec: str) -> Callable:
    """Import `module.path:func_name` dynamically (used for `--synth-deform-module`)."""
    if ":" not in spec:
        raise ValueError(f"Expected 'module.path:callable_name', got {spec!r}")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


class AtlasLargeDataset(Dataset):
    """Cached ATLAS-15k / v2 multi-source dataset with ignore_mask, synth-deform hook, & SheetCompaction."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        augment: bool = False,
        p_compress: float = 0.50,
        default_sample_weight: float = 1.0,
        synth_augment_fn: Optional[Callable] = None,
        p_synth: float = 0.0,
        ct_appearance_fn: Optional[Callable] = None,
        p_ct_appear: float = 0.50,
    ) -> None:
        self.paths = list(paths)
        self.augment = augment
        self.p_compress = float(p_compress) if augment else 0.0
        self.default_sample_weight = float(default_sample_weight)
        self.synth_augment_fn = synth_augment_fn if augment else None
        self.p_synth = float(p_synth) if (augment and synth_augment_fn is not None) else 0.0
        self.ct_appearance_fn = ct_appearance_fn if augment else None
        self.p_ct_appear = float(p_ct_appear) if (augment and ct_appearance_fn is not None) else 0.0

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        with np.load(path, allow_pickle=False) as item:
            has_src = "ct_src" in item
            scroll = str(item["scroll"]) if "scroll" in item else path.stem.split("_")[0]
            file_sw = float(item["sample_weight"]) if "sample_weight" in item else 1.0
            sample_weight = float(self.default_sample_weight * file_sw)
            has_ign = "ignore_mask" in item
            has_ign_src = "ignore_mask_src" in item

            used_warped = False
            ignore_mask = None

            if self.augment and has_src and "pts_zyx_f16" in item and len(item["pts_zyx_f16"]) >= 64:
                rng = np.random.default_rng()
                # 1) Optional v2 synthetic 3D deformation suite (`work/v2_synth/`)
                if self.synth_augment_fn is not None and rng.random() < self.p_synth:
                    ct_src = item["ct_src"]
                    pts_src = item["pts_zyx_f16"].astype(np.float32)
                    nrm_src = item["pts_nrm_i8"].astype(np.float32) / 127.0
                    sid_src = item["pts_sid_u8"]
                    ign_src = item["ignore_mask_src"] if has_ign_src else None
                    try:
                        res = self.synth_augment_fn(
                            ct_src, pts_src, nrm_src, sid_src, rng,
                            ignore_mask_src=ign_src, out_side=SIDE, margin=MARGIN,
                        )
                        if res is not None and len(res.get("pts_zyx", ())) >= 64:
                            ct_w = res["ct"]
                            inside = res.get("inside")
                            ign_w = res.get("ignore_mask")
                            targs = rasterize_all_targets(
                                ct_w, res["pts_zyx"], res["nrm_xyz"], res["sid"],
                                inside_mask=inside, ignore_mask=ign_w,
                            )
                            if (targs["code"] > 0).sum() >= 512:
                                ct = ct_w
                                target = targs["target"]
                                surface = targs["surface"]
                                code = targs["code"]
                                normal = targs["normal"]
                                curv = targs["curv"]
                                inst_id = targs["inst_id"]
                                adj_pairs = targs["adj_pairs"]
                                ignore_mask = (
                                    np.asarray(ign_w, dtype=np.uint8)
                                    if ign_w is not None
                                    else np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)
                                )
                                used_warped = True
                    except Exception:
                        used_warped = False

                # 2) Standard Qual-style void-first SheetCompaction fallback
                if not used_warped:
                    material, void, kind = sample_compression_factors(rng, p_compress=self.p_compress)
                    if kind != "native":
                        ct_src = item["ct_src"]
                        pts_src = item["pts_zyx_f16"].astype(np.float32)
                        nrm_src = item["pts_nrm_i8"].astype(np.float32) / 127.0
                        sid_src = item["pts_sid_u8"]
                        try:
                            n_est, _ = estimate_sheet_normal_zyx(
                                ct_src, gt_normals_xyz=nrm_src, gt_pts_zyx=pts_src
                            )
                            warp = SheetCompaction(ct_src, n_est, material, void)
                            ct_w, inside = warp.warp_ct(ct_src, out_side=SIDE, antialias=True)
                            ign_w = None
                            if has_ign_src:
                                ign_raw, _ = warp.warp_ct(
                                    (item["ignore_mask_src"] > 0).astype(np.uint8) * 255,
                                    out_side=SIDE,
                                    antialias=False,
                                )
                                ign_w = (ign_raw > 10).astype(np.uint8)
                            pts_w, nrm_w, kept = warp.warp_points_and_normals(
                                pts_src, nrm_src, out_side=SIDE, margin=MARGIN
                            )
                            if inside.mean() >= 0.75 and len(pts_w) >= 64 and nrm_w is not None:
                                sid_w = sid_src[kept]
                                targs = rasterize_all_targets(
                                    ct_w, pts_w, nrm_w, sid_w, inside_mask=inside, ignore_mask=ign_w
                                )
                                if (targs["code"] > 0).sum() >= 512:
                                    ct = ct_w
                                    target = targs["target"]
                                    surface = targs["surface"]
                                    code = targs["code"]
                                    normal = targs["normal"]
                                    curv = targs["curv"]
                                    inst_id = targs["inst_id"]
                                    adj_pairs = targs["adj_pairs"]
                                    ignore_mask = (
                                        ign_w
                                        if ign_w is not None
                                        else np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)
                                    )
                                    used_warped = True
                        except Exception:
                            used_warped = False

            if not used_warped:
                ct = (
                    item["ct"].copy()
                    if "ct" in item
                    else item["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE].copy()
                )
                target = item["target"].copy()
                surface = item["surface"].copy()
                code = item["code"].copy()
                normal = item["normal"].copy()
                curv = item["curv"].copy()
                inst_id = item["inst_id"].copy()
                adj_pairs = item["adj_pairs"].copy()
                ignore_mask = (
                    item["ignore_mask"].astype(np.uint8, copy=True)
                    if has_ign
                    else np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)
                )

        if self.augment:
            rng = np.random.default_rng()
            flips = (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            rot_k = int(rng.integers(0, 4))
            ct, target, surface, code, normal, curv, inst_id, ignore_mask = apply_3d_geometric_augment(
                ct, target, surface, code, normal, curv, inst_id,
                flip_axes=flips,
                rot_k_xy=rot_k,
                ignore_mask=ignore_mask,
            )
            # Physical CT appearance degradation + optional transverse micro-cracks (applied AFTER
            # rasterization & 3D flip/rot so GT code==3 & sheet identity are never corrupted!)
            if self.ct_appearance_fn is not None and rng.random() < self.p_ct_appear:
                n_sub = normal[:, ::4, ::4, ::4].astype(np.float32) / 127.0
                mag2 = (n_sub ** 2).sum(axis=0)
                valid_n = mag2 > 0.25
                sn_zyx = None
                if valid_n.sum() >= 16:
                    nv = n_sub[:, valid_n].T[:, ::-1]  # (K, 3) ZYX
                    _, vecs = np.linalg.eigh((nv.T @ nv) / float(len(nv)))
                    sn_zyx = vecs[:, -1].astype(np.float32)
                try:
                    res_ct = self.ct_appearance_fn(ct, rng, sheet_normal_zyx=sn_zyx)
                    ct = res_ct[0] if isinstance(res_ct, tuple) else res_ct
                except Exception:
                    pass
            elif rng.random() < 0.5:
                # Standard CT intensity & mild noise augmentation (matches AtlasMiniH + embed2vx)
                ctf = ct.astype(np.float32)
                ctf = 255.0 * np.power(np.clip(ctf / 255.0, 0.0, 1.0), rng.uniform(0.80, 1.25))
                ctf = ctf * rng.uniform(0.85, 1.15) + rng.normal(0.0, rng.uniform(0.0, 6.0), ctf.shape)
                ct = np.clip(np.rint(ctf), 0.0, 255.0).astype(np.uint8)

        return (
            torch.from_numpy(np.ascontiguousarray(ct)),
            torch.from_numpy(np.ascontiguousarray(target)),
            torch.from_numpy(np.ascontiguousarray(surface)),
            torch.from_numpy(np.ascontiguousarray(code)),
            torch.from_numpy(np.ascontiguousarray(normal)),
            torch.from_numpy(np.ascontiguousarray(curv)),
            torch.from_numpy(np.ascontiguousarray(inst_id)),
            adj_pairs,
            scroll,
            torch.from_numpy(np.ascontiguousarray(ignore_mask)),
            float(sample_weight),
        )


class WeightedMultiSourceDataset(Dataset):
    """Samples cleanly across multiple `AtlasLargeDataset` sources with exact mixture probabilities."""

    def __init__(
        self,
        datasets: Sequence[AtlasLargeDataset],
        probs: Sequence[float],
        epoch_length: int = 10000,
    ) -> None:
        assert len(datasets) == len(probs) and len(datasets) > 0
        self.datasets = list(datasets)
        p = np.asarray(probs, dtype=np.float64)
        self.probs = p / p.sum()
        self.epoch_length = int(epoch_length)

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, _idx: int):
        rng = np.random.default_rng()
        ds_i = int(rng.choice(len(self.datasets), p=self.probs))
        ds = self.datasets[ds_i]
        inner_i = int(rng.integers(0, len(ds)))
        return ds[inner_i]


def collate_atlas(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        torch.stack([b[2] for b in batch], dim=0),
        torch.stack([b[3] for b in batch], dim=0),
        torch.stack([b[4] for b in batch], dim=0),
        torch.stack([b[5] for b in batch], dim=0),
        torch.stack([b[6] for b in batch], dim=0),
        [b[7] for b in batch],
        [b[8] for b in batch],
        torch.stack([b[9] for b in batch], dim=0),
        torch.tensor([b[10] for b in batch], dtype=torch.float32),
    )


def parse_window_coords(path: Path) -> Optional[Tuple[str, int, int, int]]:
    """Parse `(scroll, lx, ly, lz)` from `<scroll>_<lx>_<ly>_<lz>.npz`, with `.npz` fallback."""
    parts = path.stem.rsplit("_", 3)
    if len(parts) == 4:
        try:
            return parts[0], int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            pass
    try:
        with np.load(path, allow_pickle=False) as item:
            if "scroll" in item and "low_xyz" in item:
                low = item["low_xyz"]
                return str(item["scroll"]), int(low[0]), int(low[1]), int(low[2])
    except Exception:
        pass
    return None


def build_exclusions_from_val_dirs(
    val_dirs: Sequence[Path],
    *,
    guard: int = 256,
    core_side: int = SIDE,
) -> List[ExclusionBox]:
    """Build exact per-window `ExclusionBox`es (plus any `split_audit.json` boxes) from held-out val dirs."""
    boxes: List[ExclusionBox] = []
    g = int(guard)
    for vd in val_dirs:
        if not vd.is_dir():
            raise FileNotFoundError(f"--exclude-val-dir does not exist or is not a directory: {vd}")
        vpaths = sorted(p for p in vd.glob("*.npz") if not p.name.endswith(".tmp.npz"))
        if not vpaths:
            raise RuntimeError(f"--exclude-val-dir contains no .npz windows: {vd}")
        for vp in vpaths:
            parsed = parse_window_coords(vp)
            if parsed is None:
                raise ValueError(f"Cannot parse scroll/low_xyz for val window {vp}; refusing silent leakage bypass!")
            sc, lx, ly, lz = parsed
            boxes.append(
                ExclusionBox(
                    scroll=sc,
                    z0=lz,
                    z1=lz + core_side,
                    y0=ly,
                    y1=ly + core_side,
                    x0=lx,
                    x1=lx + core_side,
                    guard=g,
                )
            )
        audit_p = vd / "split_audit.json"
        if audit_p.is_file():
            try:
                aud = json.loads(audit_p.read_text(encoding="utf-8"))
                for key in ("val_bboxes", "exclusions"):
                    for entry in aud.get(key, []) or []:
                        if isinstance(entry, str):
                            ex = ExclusionBox.parse(entry)
                            boxes.append(
                                ExclusionBox(
                                    scroll=ex.scroll,
                                    z0=ex.z0,
                                    z1=ex.z1,
                                    y0=ex.y0,
                                    y1=ex.y1,
                                    x0=ex.x0,
                                    x1=ex.x1,
                                    guard=max(ex.guard, g),
                                )
                            )
                        elif isinstance(entry, dict) and {"scroll", "z0", "z1", "y0", "y1", "x0", "x1"} <= set(entry):
                            boxes.append(
                                ExclusionBox(
                                    scroll=str(entry["scroll"]),
                                    z0=int(entry["z0"]),
                                    z1=int(entry["z1"]),
                                    y0=int(entry["y0"]),
                                    y1=int(entry["y1"]),
                                    x0=int(entry["x0"]),
                                    x1=int(entry["x1"]),
                                    guard=max(int(entry.get("guard", g)), g),
                                )
                            )
            except Exception as exc:
                raise RuntimeError(f"Failed parsing {audit_p}: {exc}") from exc
    return boxes


def filter_paths_against_exclusions(
    paths: Sequence[Path],
    exclusions: Sequence[ExclusionBox],
    *,
    src_side: int = SRC_SIDE,
    core_side: int = SIDE,
) -> Tuple[List[Path], List[Path]]:
    """Filter out any window whose full `src_side^3` context overlaps any `ExclusionBox` + guard."""
    if not exclusions:
        return list(paths), []

    halo = (src_side - core_side) // 2
    by_scroll: Dict[str, np.ndarray] = {}
    grouped: Dict[str, List[Tuple[int, int, int, int, int, int]]] = {}
    for ex in exclusions:
        g = int(ex.guard)
        grouped.setdefault(ex.scroll, []).append(
            (ex.x0 - g, ex.x1 + g, ex.y0 - g, ex.y1 + g, ex.z0 - g, ex.z1 + g)
        )
    for sc, rows in grouped.items():
        by_scroll[sc] = np.asarray(rows, dtype=np.int64)  # (M, 6): x0, x1, y0, y1, z0, z1

    kept: List[Path] = []
    excluded: List[Path] = []
    for p in paths:
        parts = p.stem.rsplit("_", 3)
        parsed = None
        if len(parts) == 4:
            if parts[0] not in by_scroll:
                kept.append(p)
                continue
            try:
                parsed = (parts[0], int(parts[1]), int(parts[2]), int(parts[3]))
            except ValueError:
                parsed = None
        if parsed is None:
            # Check if filename prefix might belong to a protected scroll; if so parse from .npz
            if any(p.stem.startswith(sc) for sc in by_scroll):
                parsed = parse_window_coords(p)
                if parsed is None:
                    raise ValueError(
                        f"Protected-scroll file {p} has unparseable coords; refusing silent leakage bypass!"
                    )
            else:
                kept.append(p)
                continue

        sc, lx, ly, lz = parsed
        arr = by_scroll.get(sc)
        if arr is None:
            kept.append(p)
            continue
        wx0, wx1 = lx - halo, lx + core_side + halo
        wy0, wy1 = ly - halo, ly + core_side + halo
        wz0, wz1 = lz - halo, lz + core_side + halo
        hit = (
            (wx0 < arr[:, 1]) & (wx1 > arr[:, 0])
            & (wy0 < arr[:, 3]) & (wy1 > arr[:, 2])
            & (wz0 < arr[:, 5]) & (wz1 > arr[:, 4])
        )
        if bool(hit.any()):
            excluded.append(p)
        else:
            kept.append(p)
    return kept, excluded


def verify_zero_leakage_against_exclusions(
    train_paths: Sequence[Path],
    exclusions: Sequence[ExclusionBox],
    *,
    src_side: int = SRC_SIDE,
    core_side: int = SIDE,
) -> None:
    """Independent hard assertion that ZERO surviving train windows overlap any exclusion + guard."""
    if not exclusions:
        return
    protected_scrolls = {ex.scroll for ex in exclusions}
    for p in train_paths:
        parts = p.stem.rsplit("_", 3)
        parsed = None
        if len(parts) == 4:
            if parts[0] not in protected_scrolls:
                continue
            try:
                parsed = (parts[0], int(parts[1]), int(parts[2]), int(parts[3]))
            except ValueError:
                parsed = None
        if parsed is None:
            if any(p.stem.startswith(sc) for sc in protected_scrolls):
                parsed = parse_window_coords(p)
                if parsed is None:
                    raise AssertionError(f"Unparseable protected-scroll train window: {p}")
            else:
                continue
        sc, lx, ly, lz = parsed
        if window_overlaps_exclusion(sc, (lx, ly, lz), exclusions, src_side=src_side, core_side=core_side):
            raise AssertionError(
                f"SPATIAL LEAKAGE DETECTED against --exclude-val-dir: {p.name} ({sc} low_xyz={(lx, ly, lz)})!"
            )


def verify_train_dir_zero_leakage(
    train_paths: Sequence[Path],
    val_scrolls: Sequence[str],
    exclusions: Sequence[ExclusionBox],
    val_bboxes: Sequence[ExclusionBox],
) -> None:
    """Independently verify EVERY .npz filename in train/ has zero scroll or spatial leakage."""
    val_set = set(val_scrolls)
    all_forbidden = list(exclusions) + list(val_bboxes)
    for p in train_paths:
        # Filename format: <scroll>_<lx:05d>_<ly:05d>_<lz:05d>.npz
        stem = p.stem
        parts = stem.rsplit("_", 3)
        if len(parts) != 4:
            continue
        scroll = parts[0]
        low_xyz = (int(parts[1]), int(parts[2]), int(parts[3]))
        if scroll in val_set:
            raise AssertionError(f"LEAKAGE DETECTED in train/: {p.name} belongs to val scroll {scroll}!")
        if window_overlaps_exclusion(scroll, low_xyz, all_forbidden, src_side=SRC_SIDE):
            raise AssertionError(
                f"SPATIAL LEAKAGE DETECTED in train/: {p.name} overlaps held-out calibration/val box + guard!"
            )


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    val_loaders: Dict[str, DataLoader],
    device: torch.device,
    *,
    use_bf16: bool = True,
    is_legacy_embed_model: bool = False,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results: Dict[str, Dict[str, float]] = {}
    for name, loader in val_loaders.items():
        acc = ValidationAccumulator()
        for batch in loader:
            ct, target, _surface, code, normal, _curv, inst_id, adj_pairs, _scrolls = batch[:9]
            ct_d = ct.to(device, non_blocking=True)
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_legacy_embed_model:
                        emb, band_l, norm_p = model(ct_d, return_base=True)
                    else:
                        band_l, norm_p, emb = model.forward_fused(ct_d)
            else:
                if is_legacy_embed_model:
                    emb, band_l, norm_p = model(ct_d, return_base=True)
                else:
                    band_l, norm_p, emb = model.forward_fused(ct_d)
            acc.update(
                band_l,
                norm_p,
                emb,
                target_u8=target,
                code_u8=code,
                normal_i8=normal,
                inst_id_u8=inst_id,
                adj_pairs_batch=adj_pairs,
            )
        results[name] = acc.summary()
    return results


def eval_legacy_baseline(
    val_loaders: Dict[str, DataLoader],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate unmodified `atlas-mini-h` + `embed2vx_best.pt` on the exact same val splits."""
    s1b_dir = str(Path(__file__).resolve().parent.parent / "stage1b_embed")
    if s1b_dir not in sys.path:
        sys.path.insert(0, s1b_dir)
    from model_embed import load_atlas_embed_model

    legacy = load_atlas_embed_model(
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.mini_weights,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.embed_checkpoint,
        device=device,
    ).eval()
    res = evaluate_model(
        legacy, val_loaders, device, use_bf16=not args.no_bf16, is_legacy_embed_model=True
    )
    del legacy
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def _format_val_line(tag: str, rep: Dict[str, Dict[str, float]]) -> str:
    chunks = []
    for k, m in rep.items():
        chunks.append(
            f"{k}[dice={m['band_dice']:.4f} bce={m['band_bce']:.4f} ctr={m['centre_recall']:.3f} "
            f"nrm={m['normal_deg']:.2f}deg auc={m['embed_roc_auc']:.4f} "
            f"sep={m['embed_sep_ratio']:.2f}x adj10={m['adj_p10']:.2f}]"
        )
    return f"{tag} | " + " | ".join(chunks)


def _infinite_batches(loader: DataLoader):
    while True:
        yield from loader


def parse_source_spec(spec: str) -> Tuple[Path, float, float, str]:
    """Parse `--source-dir path:prob[:sample_weight[:tag]]`."""
    parts = spec.split(":")
    if len(parts) < 2 or len(parts) > 4:
        raise ValueError(f"Expected path:prob[:sample_weight[:tag]], got {spec!r}")
    p = Path(parts[0])
    prob = float(parts[1])
    sw = float(parts[2]) if len(parts) >= 3 and parts[2] else 1.0
    tag = parts[3] if len(parts) == 4 and parts[3] else p.name
    return p, prob, sw, tag


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=None, help="Primary dataset dir containing train/ and val_*/")
    p.add_argument(
        "--source-dir",
        action="append",
        default=[],
        help="Weighted multi-source train dir spec `path:prob[:sample_weight[:tag]]` (repeatable, overrides --data-dir/train)",
    )
    p.add_argument("--val-dir", action="append", default=[], help="Optional explicit validation .npz dir(s) `name=path` or `path`")
    p.add_argument(
        "--primary-val",
        default=None,
        help="Optional validation split name for best-EMA selection & no secondary capping (default: val_pherc0211 if present else first)",
    )
    p.add_argument(
        "--exclude-val-dir",
        action="append",
        default=[],
        help="Filter out any training window whose 224^3 context overlaps any .npz window (+ guard) in this val dir (repeatable)",
    )
    p.add_argument(
        "--exclude-val-guard",
        type=int,
        default=256,
        help="Spatial guard band in L0 voxels around every window in --exclude-val-dir (default: 256)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--base-checkpoint",
        default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt",
    )
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--mini-weights", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--embed-checkpoint", default="/home/ubuntu/qual-reverse-eng/runs/embed2vx_model/embed2vx_best.pt")

    # Holdout / Baseline v2 config
    p.add_argument("--no-holdout", action="store_true", help="Lift PHerc0211/scroll holdout checks (Baseline v2)")
    p.add_argument("--val-scrolls", default=",".join(DEFAULT_VAL_SCROLLS))
    p.add_argument("--exclude-bbox", action="append", default=None)
    p.add_argument("--val-bbox", action="append", default=None)

    # Architecture & acceleration
    p.add_argument("--widths", type=int, nargs=4, default=[256, 160, 96, 48])
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--embed-hidden", type=int, default=128)
    p.add_argument("--backbone-mode", choices=("all", "upper6", "upper4", "frozen"), default="all")
    p.add_argument("--channels-last-3d", action="store_true")
    p.add_argument("--use-dummy-backbone", action="store_true")

    # Synthetic deformation hook (`work/v2_synth/`)
    p.add_argument("--synth-deform-module", default=None, help="Optional callable spec `module.path:fn_name`")
    p.add_argument("--p-synth", type=float, default=0.35, help="Probability of applying v2 synth deform when module set")
    p.add_argument("--ct-appearance-module", default=None, help="Optional post-rasterization CT appearance callable `module:fn`")
    p.add_argument("--p-ct-appear", type=float, default=0.60, help="Probability of applying CT appearance degradation")

    # Training schedule
    p.add_argument("--frozen-steps", type=int, default=1500)
    p.add_argument("--unfrozen-steps", type=int, default=7500)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr-frozen", type=float, default=1.5e-3)
    p.add_argument("--lr-decoder", type=float, default=5.0e-4)
    p.add_argument("--lr-backbone", type=float, default=1.5e-4)
    p.add_argument("--llrd", type=float, default=0.85)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--p-compress", type=float, default=0.50)
    p.add_argument("--separation-weight", type=float, default=10.0)
    p.add_argument("--background-weight", type=float, default=0.05)
    p.add_argument("--bend-boost", type=float, default=1.5)
    p.add_argument("--dice-weight", type=float, default=0.20)
    p.add_argument("--surface-weight", type=float, default=0.25)
    p.add_argument("--normal-weight", type=float, default=0.50)
    p.add_argument("--embed-weight", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-val-secondary", type=int, default=250, help="Cap non-primary val splits for fast evals")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile(model.forward_train) with emulate_precision_casts=True")
    p.add_argument("--eval-step0", action="store_true", help="Log step-0 baseline eval metrics before step 1")
    p.add_argument("--save-step-ckpts", action="store_true", help="Save periodic atlas_large_step_XXXXX.pt EMA checkpoints at each eval")
    p.add_argument("--eval-baseline", action="store_true", help="Score atlas-mini-h + embed2vx_best before training")
    p.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to warm-start/resume from")
    p.add_argument("--checkpoint-name", default="atlas_large_r1_ema.pt", help="Best EMA output filename")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    synth_fn = load_callable(args.synth_deform_module) if args.synth_deform_module else None
    if synth_fn is not None:
        print(f"[train] Loaded v2 synth-deform hook: {args.synth_deform_module} (p_synth={args.p_synth})", flush=True)
    ct_appear_fn = load_callable(args.ct_appearance_module) if args.ct_appearance_module else None
    if ct_appear_fn is not None:
        print(f"[train] Loaded v2 CT-appearance hook: {args.ct_appearance_module} (p_ct_appear={args.p_ct_appear})", flush=True)

    # Optional held-out val-dir spatial exclusion filter (works in BOTH standard and --no-holdout modes!)
    val_dir_exclusions: List[ExclusionBox] = []
    leakage_audit_rows: List[dict] = []
    if args.exclude_val_dir:
        val_dir_paths = [Path(d) for d in args.exclude_val_dir]
        val_dir_exclusions = build_exclusions_from_val_dirs(val_dir_paths, guard=args.exclude_val_guard)
        protected_scrolls = sorted({ex.scroll for ex in val_dir_exclusions})
        print(
            f"[train] Built {len(val_dir_exclusions)} spatial exclusion boxes "
            f"(guard={args.exclude_val_guard} vx, scrolls={protected_scrolls}) from {len(val_dir_paths)} --exclude-val-dir(s).",
            flush=True,
        )

    # Build training dataset (either multi-source weighted mix OR single --data-dir/train)
    all_train_paths: List[Path] = []
    if args.source_dir:
        src_datasets: List[AtlasLargeDataset] = []
        src_probs: List[float] = []
        for spec in args.source_dir:
            sdir, prob, sw, tag = parse_source_spec(spec)
            raw_spaths = sorted(p for p in sdir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
            if not raw_spaths:
                raise RuntimeError(f"No .npz windows found in --source-dir {sdir}")
            if val_dir_exclusions:
                spaths, excluded_p = filter_paths_against_exclusions(raw_spaths, val_dir_exclusions)
                leakage_audit_rows.append(
                    {
                        "tag": tag,
                        "dir": str(sdir),
                        "raw_count": len(raw_spaths),
                        "kept_count": len(spaths),
                        "excluded_count": len(excluded_p),
                        "excluded_sample": [p.name for p in excluded_p[:20]],
                    }
                )
                if excluded_p:
                    print(
                        f"[train] Leakage filter on '{tag}': excluded {len(excluded_p)}/{len(raw_spaths)} "
                        f"windows overlapping --exclude-val-dir (+{args.exclude_val_guard} vx guard).",
                        flush=True,
                    )
                if not spaths:
                    raise RuntimeError(f"All .npz windows in --source-dir {sdir} were excluded by --exclude-val-dir!")
            else:
                spaths = raw_spaths
            all_train_paths.extend(spaths)
            src_datasets.append(
                AtlasLargeDataset(
                    spaths,
                    augment=True,
                    p_compress=args.p_compress,
                    default_sample_weight=sw,
                    synth_augment_fn=synth_fn,
                    p_synth=args.p_synth,
                    ct_appearance_fn=ct_appear_fn,
                    p_ct_appear=args.p_ct_appear,
                )
            )
            src_probs.append(prob)
            print(f"[train] Source '{tag}': {len(spaths)} windows, prob={prob:.3f}, sample_weight={sw:.2f} ({sdir})", flush=True)
        train_ds: Dataset = WeightedMultiSourceDataset(src_datasets, src_probs, epoch_length=max(len(all_train_paths), 8000))
    else:
        if args.data_dir is None:
            raise RuntimeError("Specify either --data-dir or one or more --source-dir specs")
        raw_train_paths = sorted(p for p in (args.data_dir / "train").glob("*.npz") if not p.name.endswith(".tmp.npz"))
        if not raw_train_paths:
            raise RuntimeError(f"No training .npz files found under {args.data_dir / 'train'}")
        if val_dir_exclusions:
            all_train_paths, excluded_p = filter_paths_against_exclusions(raw_train_paths, val_dir_exclusions)
            leakage_audit_rows.append(
                {
                    "tag": "data_dir_train",
                    "dir": str(args.data_dir / "train"),
                    "raw_count": len(raw_train_paths),
                    "kept_count": len(all_train_paths),
                    "excluded_count": len(excluded_p),
                    "excluded_sample": [p.name for p in excluded_p[:20]],
                }
            )
            if excluded_p:
                print(
                    f"[train] Leakage filter on data_dir/train: excluded {len(excluded_p)}/{len(raw_train_paths)} "
                    f"windows overlapping --exclude-val-dir (+{args.exclude_val_guard} vx guard).",
                    flush=True,
                )
            if not all_train_paths:
                raise RuntimeError("All training windows were excluded by --exclude-val-dir!")
        else:
            all_train_paths = raw_train_paths
        train_ds = AtlasLargeDataset(
            all_train_paths,
            augment=True,
            p_compress=args.p_compress,
            synth_augment_fn=synth_fn,
            p_synth=args.p_synth,
            ct_appearance_fn=ct_appear_fn,
            p_ct_appear=args.p_ct_appear,
        )

    if val_dir_exclusions:
        verify_zero_leakage_against_exclusions(all_train_paths, val_dir_exclusions)
        audit_payload = {
            "exclude_val_dirs": [str(Path(d)) for d in args.exclude_val_dir],
            "exclude_val_guard": int(args.exclude_val_guard),
            "num_exclusion_boxes": len(val_dir_exclusions),
            "total_surviving_train_windows": len(all_train_paths),
            "total_excluded_windows": sum(r["excluded_count"] for r in leakage_audit_rows),
            "sources": leakage_audit_rows,
            "zero_leakage_verified": True,
        }
        (args.out / "leakage_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
        print(
            f"[train] ZERO-LEAKAGE VERIFIED against --exclude-val-dir on all {len(all_train_paths)} surviving "
            f"training windows (excluded {audit_payload['total_excluded_windows']} overlapping windows; "
            f"audit -> {args.out / 'leakage_audit.json'}).",
            flush=True,
        )

    if not args.no_holdout:
        val_scrolls = [s.strip() for s in args.val_scrolls.split(",") if s.strip()]
        excl_specs = DEFAULT_EXCLUDE_BBOXES if args.exclude_bbox is None else args.exclude_bbox
        valb_specs = DEFAULT_VAL_BBOXES if args.val_bbox is None else args.val_bbox
        exclusions = [ExclusionBox.parse(s) for s in excl_specs]
        val_bboxes = [ExclusionBox.parse(s) for s in valb_specs]
        verify_train_dir_zero_leakage(all_train_paths, val_scrolls, exclusions, val_bboxes)
        print(f"[train] Zero-leakage verified on {len(all_train_paths)} training windows!", flush=True)
    else:
        print(f"[train] Baseline v2 --no-holdout mode: {len(all_train_paths)} total training windows active.", flush=True)

    # Discover validation directories (explicit --val-dir and/or val_* under --data-dir)
    val_loaders: Dict[str, DataLoader] = {}
    device = torch.device(args.device)
    val_specs: List[Tuple[str, Path]] = []
    seen_val_names = set()
    for vs in args.val_dir:
        if "=" in vs:
            vname, vpath = vs.split("=", 1)
            vname_c, vp = vname.strip(), Path(vpath.strip())
        else:
            vp = Path(vs.strip())
            vname_c = vp.name
        if vname_c not in seen_val_names:
            val_specs.append((vname_c, vp))
            seen_val_names.add(vname_c)
    if args.data_dir is not None:
        for vd in sorted(args.data_dir.glob("val_*")):
            if vd.is_dir() and vd.name not in seen_val_names:
                val_specs.append((vd.name, vd))
                seen_val_names.add(vd.name)

    uncapped_primary = args.primary_val if args.primary_val else "val_pherc0211"
    for vname, vd in val_specs:
        vpaths = sorted(p for p in vd.glob("*.npz") if not p.name.endswith(".tmp.npz"))
        if not vpaths:
            continue
        if vname != uncapped_primary and args.max_val_secondary > 0 and len(vpaths) > args.max_val_secondary:
            idx_sub = np.linspace(0, len(vpaths) - 1, args.max_val_secondary, dtype=int)
            vpaths = [vpaths[int(i)] for i in idx_sub]
        val_loaders[vname] = DataLoader(
            AtlasLargeDataset(vpaths, augment=False),
            batch_size=max(1, args.batch_size * 2),
            shuffle=False,
            num_workers=max(1, min(6, args.workers)),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_atlas,
        )
        print(f"[train] Val split {vname}: {len(vpaths)} windows", flush=True)

    if args.primary_val:
        if args.primary_val not in val_loaders:
            raise RuntimeError(
                f"--primary-val {args.primary_val!r} not found in loaded val splits: {list(val_loaders.keys())}"
            )
        primary_val: Optional[str] = args.primary_val
    else:
        primary_val = (
            "val_pherc0211"
            if "val_pherc0211" in val_loaders
            else (next(iter(val_loaders.keys())) if val_loaders else None)
        )
    print(f"[train] Primary model selection split: {primary_val}", flush=True)

    baseline_report = None
    if args.eval_baseline and val_loaders and not args.use_dummy_backbone:
        print("[train] Evaluating legacy baseline (atlas-mini-h + embed2vx_best.pt) on val splits...", flush=True)
        baseline_report = eval_legacy_baseline(val_loaders, args, device)
        print(_format_val_line("[BASELINE atlas-mini-h+embed2vx]", baseline_report), flush=True)
        (args.out / "baseline_eval.json").write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")

    cfg = AtlasLargeConfig(
        widths=tuple(args.widths),
        embed_dim=args.embed_dim,
        embed_hidden=args.embed_hidden,
        use_dummy_backbone=args.use_dummy_backbone,
    )
    model = AtlasLarge(
        cfg,
        base_checkpoint=None if (args.use_dummy_backbone or (args.resume and args.resume.exists())) else args.base_checkpoint,
        dinovol_path=args.dinovol_path,
        grad_checkpointing=(not args.no_grad_ckpt) and (not args.use_dummy_backbone),
        backbone_mode="frozen",
    ).to(device)

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
        model.load_state_dict(state, strict=False)
        print(f"[train] Warm-started weights from {args.resume}", flush=True)

    if args.channels_last_3d:
        model.enable_channels_last_3d()
        print("[train] Enabled channels_last_3d on 3D decoder.", flush=True)

    total_params = sum(p.numel() for p in model.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    print(
        f"[train] AtlasLarge initialized on {device} | total={total_params/1e6:.2f}M, "
        f"decoder+heads={dec_params/1e6:.2f}M, widths={cfg.widths}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_atlas,
        persistent_workers=(args.workers > 0),
    )
    stream = _infinite_batches(train_loader)

    # Full-model EMA state (kept on GPU for zero-overhead updates; ~360 MB on 98 GB GH200!)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_forward = model.forward_train
    if args.compile and device.type == "cuda":
        try:
            import torch._inductor.config as inductor_cfg

            inductor_cfg.emulate_precision_casts = True
        except Exception:
            pass
        train_forward = torch.compile(model.forward_train, mode="default", dynamic=False)
        print("[train] Enabled torch.compile(model.forward_train, mode='default', dynamic=False) with emulate_precision_casts=True.", flush=True)

    total_steps = args.frozen_steps + args.unfrozen_steps
    phases = []
    if args.frozen_steps > 0:
        phases.append(("frozen", args.frozen_steps, "frozen", args.lr_frozen, 0.0))
    if args.unfrozen_steps > 0:
        phases.append((f"unfrozen_{args.backbone_mode}", args.unfrozen_steps, args.backbone_mode, args.lr_decoder, args.lr_backbone))

    best_score = -1e9
    best_meta: Dict[str, object] = {}
    history: List[dict] = []
    global_step = 0
    t_wall0 = time.perf_counter()

    if args.eval_step0 and val_loaders:
        val_rep0 = evaluate_model(model, val_loaders, device, use_bf16=not args.no_bf16)
        if val_rep0:
            print(_format_val_line("[EVAL step     0]", val_rep0), flush=True)
            rec0 = {
                "step": 0,
                "phase": "step0_init",
                "elapsed_min": (time.perf_counter() - t_wall0) / 60.0,
                "val": val_rep0,
                "baseline": baseline_report,
            }
            history.append(rec0)
            (args.out / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    for phase_name, phase_steps, bb_mode, lr_dec, lr_bb in phases:
        model.set_backbone_trainable(bb_mode)
        param_groups = model.build_param_groups(
            lr_decoder=lr_dec,
            lr_backbone=lr_bb,
            llrd=args.llrd,
            weight_decay=args.weight_decay,
        )
        trainable_params = [p for g in param_groups for p in g["params"]]
        n_train_p = sum(p.numel() for p in trainable_params)
        print(
            f"[train] === Phase '{phase_name}': steps={phase_steps}, bb_mode={bb_mode}, "
            f"trainable={n_train_p/1e6:.2f}M, groups={len(param_groups)}, lr_dec={lr_dec}, lr_bb={lr_bb} ===",
            flush=True,
        )

        if device.type == "cuda":
            try:
                optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), fused=True)
            except Exception:
                optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
        else:
            optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
        warmup = min(300, max(20, phase_steps // 10))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s, ps=phase_steps, wu=warmup: min(1.0, (s + 1) / float(wu))
            * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / float(max(ps, 1)))))),
        )

        t_phase = time.perf_counter()
        log_buf: List[Dict[str, float]] = []

        for local_step in range(1, phase_steps + 1):
            global_step += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)

            accum_stats: Dict[str, float] = {}
            valid_micro = 0
            for _ in range(args.accum):
                ct, target, surface, code, normal, curv, inst_id, adj_pairs, _scrolls, ign_mask, sw = next(stream)
                ct = ct.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                surface = surface.to(device, non_blocking=True)
                code = code.to(device, non_blocking=True)
                normal = normal.to(device, non_blocking=True)
                curv = curv.to(device, non_blocking=True)
                inst_id = inst_id.to(device, non_blocking=True)
                ign_mask = ign_mask.to(device, non_blocking=True)
                sw = sw.to(device, non_blocking=True)

                if not args.no_bf16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outputs = train_forward(ct)
                else:
                    outputs = train_forward(ct)

                loss, stats = atlas_large_loss(
                    outputs,
                    target_u8=target,
                    surface_u8=surface,
                    code_u8=code,
                    normal_i8=normal,
                    curv_u8=curv,
                    inst_id_u8=inst_id,
                    adj_pairs_batch=adj_pairs,
                    ignore_mask_u8=ign_mask,
                    sample_weights=sw,
                    separation_weight=args.separation_weight,
                    background_weight=args.background_weight,
                    bend_boost=args.bend_boost,
                    dice_weight=args.dice_weight,
                    surface_weight=args.surface_weight,
                    normal_weight=args.normal_weight,
                    embed_weight=args.embed_weight,
                )
                if torch.isfinite(loss):
                    (loss / float(args.accum)).backward()
                    valid_micro += 1
                    for k, v in stats.items():
                        accum_stats[k] = accum_stats.get(k, 0.0) + v

            if valid_micro > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()

                # Update EMA smoothly
                decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, kept in ema_state.items():
                        if kept.is_floating_point():
                            kept.lerp_(cur_sd[k], 1.0 - decay)
                        else:
                            kept.copy_(cur_sd[k])

                log_buf.append({k: v / valid_micro for k, v in accum_stats.items()})

            if global_step % args.log_every == 0 or local_step == phase_steps:
                if log_buf:
                    mean_s = {k: float(np.mean([d[k] for d in log_buf])) for k in log_buf[0]}
                    log_buf.clear()
                    dt_p = time.perf_counter() - t_phase
                    s_per_step = dt_p / float(local_step)
                    eta_min = ((total_steps - global_step) * s_per_step) / 60.0
                    vram = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"[{time.strftime('%H:%M:%S')}] step {global_step:5d}/{total_steps} ({phase_name}) "
                        f"loss={mean_s['loss']:.4f} (band={mean_s['l_band']:.3f} surf={mean_s['l_surface']:.3f} "
                        f"nrm={mean_s['l_normal']:.3f} emb={mean_s['l_embed']:.3f}) "
                        f"| {s_per_step:.2f}s/st | vram={vram:.1f}GB | eta={eta_min:.1f}m",
                        flush=True,
                    )

            if global_step % args.eval_every == 0 or local_step == phase_steps or global_step == total_steps:
                raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=True)
                val_rep = evaluate_model(model, val_loaders, device, use_bf16=not args.no_bf16) if val_loaders else {}
                if val_rep:
                    print(_format_val_line(f"[EVAL step {global_step:5d}]", val_rep), flush=True)

                rec = {
                    "step": global_step,
                    "phase": phase_name,
                    "elapsed_min": (time.perf_counter() - t_wall0) / 60.0,
                    "val": val_rep,
                    "baseline": baseline_report,
                }
                history.append(rec)
                (args.out / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

                if primary_val is not None and primary_val in val_rep:
                    score = val_rep[primary_val]["composite"]
                    if score > best_score:
                        best_score = score
                        best_meta = rec
                        model.save_checkpoint(args.out / args.checkpoint_name, ema_state=ema_state, meta=rec)
                        (args.out / "best.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                        print(
                            f"[train] *** NEW BEST ({primary_val} composite={score:.4f}, "
                            f"dice={val_rep[primary_val]['band_dice']:.4f}, "
                            f"nrm={val_rep[primary_val]['normal_deg']:.2f}deg, "
                            f"auc={val_rep[primary_val]['embed_roc_auc']:.4f}) -> saved {args.checkpoint_name} ***",
                            flush=True,
                        )
                else:
                    best_meta = rec
                    model.save_checkpoint(args.out / args.checkpoint_name, ema_state=ema_state, meta=rec)

                if args.save_step_ckpts:
                    model.save_checkpoint(
                        args.out / f"atlas_large_step_{global_step:05d}.pt",
                        ema_state=ema_state,
                        meta=rec,
                    )
                model.save_checkpoint(args.out / "atlas_large_last.pt", ema_state=ema_state, meta=rec)
                model.load_state_dict(raw_state, strict=True)

    print(
        f"[train] DONE in {(time.perf_counter() - t_wall0)/60:.1f} min | best {primary_val}: "
        f"{json.dumps(best_meta.get('val', {}).get(primary_val, {}) if primary_val else {})}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
