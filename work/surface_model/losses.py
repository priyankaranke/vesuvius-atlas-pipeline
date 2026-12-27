"""Joint multi-task losses (band + surface + normal + 2-vx discriminative embedding) and validation metrics."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from .model import IGNORE_INST_ID


def discriminative_loss(
    embeddings: torch.Tensor,
    inst_ids: torch.Tensor,
    adj_pairs_batch: Sequence[np.ndarray | torch.Tensor],
    *,
    delta_v: float = 0.5,
    delta_d: float = 1.5,
    adj_weight: float = 3.0,
    reg_weight: float = 0.001,
    sample_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    return_tensors: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float | torch.Tensor]]:
    """De Brabandere (2017) discriminative sheet-instance loss with 3x hard adjacent-sheet weighting.

    Exact match to `stage1b_embed/model_embed.py` so embeddings remain 100% compatible with
    `compute_13dir_affinities(sigma=1.0)` and Track C `v3.1`. Safely handles `K == 0` and `K == 1`.
    Vectorized GPU `index_add_` implementation avoids per-sheet `.item()` and `.cpu()` syncs.
    """
    embeddings = embeddings.float()
    bsz, dim = embeddings.shape[0], embeddings.shape[1]
    device = embeddings.device

    total_var = embeddings.new_zeros(())
    total_dist = embeddings.new_zeros(())
    total_reg = embeddings.new_zeros(())
    var_w_sum = embeddings.new_zeros(())
    dist_w_sum = embeddings.new_zeros(())

    for b in range(bsz):
        sw = sample_weights[b] if sample_weights is not None else embeddings.new_ones(())
        emb = embeddings[b].reshape(dim, -1)  # (D, N)
        lbl = inst_ids[b].reshape(-1)
        valid_mask = (lbl > 0) & (lbl < IGNORE_INST_ID)
        v_lbl = lbl[valid_mask].long()
        if v_lbl.numel() == 0:
            continue
        uniq, inv = torch.unique(v_lbl, sorted=True, return_inverse=True)
        k_num = int(uniq.shape[0])
        if k_num == 0:
            continue

        v_emb = emb[:, valid_mask].transpose(0, 1)  # (M, D)
        ones = torch.ones((v_emb.shape[0],), device=device, dtype=torch.float32)
        counts = torch.zeros((k_num,), device=device, dtype=torch.float32)
        counts.index_add_(0, inv, ones)
        sums = torch.zeros((k_num, dim), device=device, dtype=torch.float32)
        sums.index_add_(0, inv, v_emb)
        mu_mat = sums / counts[:, None].clamp_min(1.0)  # (K, D)

        diff_v = v_emb - mu_mat[inv]
        d_i = torch.sqrt((diff_v * diff_v).sum(dim=1) + eps)
        hinge_v = F.relu(d_i - delta_v).pow(2)
        var_sums = torch.zeros((k_num,), device=device, dtype=torch.float32)
        var_sums.index_add_(0, inv, hinge_v)
        var_means = var_sums / counts.clamp_min(1.0)

        total_var = total_var + sw * var_means.mean()
        total_reg = total_reg + sw * torch.sqrt((mu_mat * mu_mat).sum(dim=1) + eps).mean()
        var_w_sum = var_w_sum + sw

        if k_num >= 2:
            diff = mu_mat[:, None, :] - mu_mat[None, :, :]
            iu, ju = torch.triu_indices(k_num, k_num, offset=1, device=device)
            pair_dist = torch.sqrt((diff[iu, ju] ** 2).sum(dim=1) + eps)
            hinge = F.relu(2.0 * delta_d - pair_dist).pow(2)

            adj = adj_pairs_batch[b]
            if adj is not None and len(adj) > 0:
                if isinstance(adj, torch.Tensor):
                    adj_t = adj.to(device=device, dtype=torch.long, non_blocking=True)
                else:
                    adj_t = torch.as_tensor(np.asarray(adj, dtype=np.int64), device=device)
                adj_mat = torch.ones((256, 256), device=device, dtype=torch.float32)
                a_ids = adj_t[:, 0].clamp(0, 255)
                b_ids = adj_t[:, 1].clamp(0, 255)
                adj_mat[a_ids, b_ids] = float(adj_weight)
                adj_mat[b_ids, a_ids] = float(adj_weight)
                weights = adj_mat[uniq[iu], uniq[ju]]
            else:
                weights = torch.ones_like(hinge)

            total_dist = total_dist + sw * ((hinge * weights).sum() / weights.sum().clamp_min(1.0))
            dist_w_sum = dist_w_sum + sw

    l_var = total_var / var_w_sum.clamp_min(1e-6)
    l_dist = total_dist / dist_w_sum.clamp_min(1e-6)
    l_reg = total_reg / var_w_sum.clamp_min(1e-6)
    loss = l_var + l_dist + reg_weight * l_reg
    if return_tensors:
        return loss, {
            "l_embed": loss.detach(),
            "l_var": l_var.detach(),
            "l_dist": l_dist.detach(),
        }
    return loss, {
        "l_embed": float(loss.detach().item()),
        "l_var": float(l_var.detach().item()),
        "l_dist": float(l_dist.detach().item()),
    }


def surface_model_loss(
    outputs: Dict[str, torch.Tensor],
    *,
    target_u8: torch.Tensor,
    surface_u8: torch.Tensor,
    code_u8: torch.Tensor,
    normal_i8: torch.Tensor,
    curv_u8: torch.Tensor,
    inst_id_u8: torch.Tensor,
    adj_pairs_batch: Sequence[np.ndarray | torch.Tensor],
    ignore_mask_u8: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    separation_weight: float = 10.0,
    background_weight: float = 0.05,
    bend_boost: float = 1.5,
    dice_weight: float = 0.20,
    surface_weight: float = 0.25,
    normal_weight: float = 0.50,
    embed_weight: float = 0.25,
    return_tensors: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float | torch.Tensor]]:
    """Compute joint band + surface + normal + 2-vx discriminative loss with ignore_mask & hard-bend weighting."""
    device = outputs["band"].device
    band_logits = outputs["band"][:, 0].float()
    normal_pred = outputs["normal"].float()
    embed_2vx = outputs["embed"].float()
    surface_logits = outputs["surface"][:, 0].float()

    target = target_u8.float() / 255.0
    surface = surface_u8.float() / 255.0
    code = code_u8.long()
    curv = curv_u8.float() / 255.0

    # Enforce strict zero-supervision on explicitly ignored voxels (e.g. partial/bootstrapped windows!)
    inst_eff = inst_id_u8
    if ignore_mask_u8 is not None:
        ign = ignore_mask_u8 > 0
        code = torch.where(ign, torch.zeros_like(code), code)
        ign_2vx = F.max_pool3d(ign.float().unsqueeze(1), kernel_size=2, stride=2).squeeze(1) > 0.5
        inst_eff = torch.where(
            ign_2vx,
            torch.where(inst_id_u8 > 0, torch.full_like(inst_id_u8, IGNORE_INST_ID), torch.zeros_like(inst_id_u8)),
            inst_id_u8,
        )

    sw_b = (
        sample_weights.to(device=device, dtype=torch.float32)
        if sample_weights is not None
        else torch.ones((band_logits.shape[0],), device=device, dtype=torch.float32)
    )
    sw_vox = sw_b[:, None, None, None]

    # Base code weights: 0=unsupervised, 1=surface, 2=between two sheets (10x), 3=dark bg (0.05x)
    code_w = torch.tensor([0.0, 1.0, separation_weight, background_weight], device=device, dtype=torch.float32)
    w = code_w[code]

    # Smooth hard-example upweighting on high-curvature bends (strictly on supervised surface voxels)
    bend_mult = 1.0 + bend_boost * curv
    is_surf_zone = (code == 1) | (code == 2)
    w_band = torch.where(is_surf_zone, w * bend_mult, w) * sw_vox

    bce_map = F.binary_cross_entropy_with_logits(band_logits, target, reduction="none")
    l_bce = (bce_map * w_band).sum() / w_band.sum().clamp(min=1.0)

    # Soft Dice on supervised voxels (stabilizes probability sharpness around 0.5 threshold)
    sup = (code > 0).float()
    prob = torch.sigmoid(band_logits) * sup
    tgt_bin = (target >= 0.5).float() * sup
    inter = (prob * tgt_bin).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + tgt_bin.sum(dim=(1, 2, 3))
    dice_per = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    l_dice = (dice_per * sw_b).sum() / sw_b.sum().clamp(min=1e-6)
    l_band = l_bce + dice_weight * l_dice

    # Auxiliary tight 1-vx ridge surface loss
    w_surf = torch.where(is_surf_zone, bend_mult, torch.where(code == 3, background_weight, 0.0)) * sw_vox
    l_surface = (
        F.binary_cross_entropy_with_logits(surface_logits, surface, reduction="none") * w_surf
    ).sum() / w_surf.sum().clamp(min=1.0)

    # Sign-invariant surface normal loss with hard-bend upweighting (branchless, zero GPU->CPU sync!)
    normal_gt = normal_i8.float() / 127.0
    known = (normal_gt ** 2).sum(dim=1) > 0.25
    if ignore_mask_u8 is not None:
        known = known & (~(ignore_mask_u8 > 0))
    cos_abs = (normal_pred * normal_gt).sum(dim=1).abs().clamp(0.0, 1.0)
    n_err = 0.5 * (1.0 - cos_abs)
    nw = bend_mult * sw_vox * known.float()
    l_normal = (n_err * nw).sum() / nw.sum().clamp(min=1.0)

    # Joint 2-vx discriminative sheet-instance embedding loss
    l_embed, emb_stats = discriminative_loss(
        embed_2vx, inst_eff, adj_pairs_batch, sample_weights=sw_b, return_tensors=return_tensors
    )

    total = l_band + surface_weight * l_surface + normal_weight * l_normal + embed_weight * l_embed
    if return_tensors:
        stats: Dict[str, float | torch.Tensor] = {
            "loss": total.detach(),
            "l_band": l_band.detach(),
            "l_bce": l_bce.detach(),
            "l_dice": l_dice.detach(),
            "l_surface": l_surface.detach(),
            "l_normal": l_normal.detach(),
            **emb_stats,
        }
        return total, stats
    stats = {
        "loss": float(total.detach().item()),
        "l_band": float(l_band.detach().item()),
        "l_bce": float(l_bce.detach().item()),
        "l_dice": float(l_dice.detach().item()),
        "l_surface": float(l_surface.detach().item()),
        "l_normal": float(l_normal.detach().item()),
        **emb_stats,
    }
    return total, stats


def compute_roc_auc(pos_dists: np.ndarray, neg_dists: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC where smaller distance = positive (same-sheet)."""
    if pos_dists.size == 0 or neg_dists.size == 0:
        return 0.0
    rng = np.random.default_rng(0)
    max_n = 50_000
    if pos_dists.size > max_n:
        pos_dists = rng.choice(pos_dists, size=max_n, replace=False)
    if neg_dists.size > max_n:
        neg_dists = rng.choice(neg_dists, size=max_n, replace=False)
    scores = np.concatenate([-pos_dists, -neg_dists])
    labels = np.concatenate([np.ones(pos_dists.size, dtype=np.int32), np.zeros(neg_dists.size, dtype=np.int32)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n_pos = float(pos_dists.size)
    n_neg = float(neg_dists.size)
    sum_pos_ranks = ranks[labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))


class ValidationAccumulator:
    """Streaming accumulator for band Dice/BCE, centre recall, normal angular error, and 2-vx embed AUC."""

    def __init__(self) -> None:
        self.inter = 0
        self.pred = 0
        self.true = 0
        self.centre = 0
        self.centres = 0
        self.bce_sum = 0.0
        self.bce_cnt = 0.0
        self.normal_deg_sum = 0.0
        self.normal_cnt = 0
        self.same_dists: List[np.ndarray] = []
        self.adj_dists: List[np.ndarray] = []
        self._rng = np.random.default_rng(123)

    @torch.inference_mode()
    def update(
        self,
        band_logits: torch.Tensor,
        normal_pred: torch.Tensor,
        embed_2vx: torch.Tensor,
        *,
        target_u8: torch.Tensor,
        code_u8: torch.Tensor,
        normal_i8: torch.Tensor,
        inst_id_u8: torch.Tensor,
        adj_pairs_batch: Sequence[np.ndarray],
    ) -> None:
        bl = band_logits[:, 0].float()
        tgt = target_u8.to(bl.device).float() / 255.0
        code = code_u8.to(bl.device)
        sup = code > 0

        if bool(sup.any().item()):
            bce = F.binary_cross_entropy_with_logits(bl[sup], tgt[sup], reduction="sum")
            self.bce_sum += float(bce.item())
            self.bce_cnt += float(sup.sum().item())

        pred_b = (torch.sigmoid(bl) >= 0.5) & sup
        true_b = (tgt >= 0.5) & sup
        self.inter += int((pred_b & true_b).sum().item())
        self.pred += int(pred_b.sum().item())
        self.true += int(true_b.sum().item())

        c_mask = (tgt >= 0.99) & sup
        self.centre += int((pred_b & c_mask).sum().item())
        self.centres += int(c_mask.sum().item())

        # Normal angular error (degrees, sign-invariant)
        ngt = normal_i8.to(bl.device).float() / 127.0
        known = (ngt ** 2).sum(dim=1) > 0.25
        if bool(known.any().item()):
            cos_abs = (normal_pred.float() * ngt).sum(dim=1).abs().clamp(0.0, 1.0)
            deg = torch.rad2deg(torch.acos(cos_abs[known]))
            self.normal_deg_sum += float(deg.sum().item())
            self.normal_cnt += int(deg.numel())

        # 2-vx embedding same-sheet vs adjacent-sheet distances (exact match to train_embed2vx.py)
        emb_np = embed_2vx.float().cpu().numpy()
        inst_np = inst_id_u8.cpu().numpy()
        for b in range(emb_np.shape[0]):
            e = emb_np[b]
            lbl = inst_np[b]
            adj = adj_pairs_batch[b]
            uniq = [int(v) for v in np.unique(lbl) if 0 < v < IGNORE_INST_ID]
            if len(uniq) < 2:
                continue
            sheet_pts: Dict[int, np.ndarray] = {}
            for sid in uniq:
                pts = e[:, lbl == sid].T
                if len(pts) > 256:
                    pts = pts[self._rng.choice(len(pts), size=256, replace=False)]
                sheet_pts[sid] = pts

            for pts in sheet_pts.values():
                if len(pts) >= 4:
                    h = len(pts) // 2
                    self.same_dists.append(np.linalg.norm(pts[:h] - pts[h : 2 * h], axis=1))

            pairs = (
                [(int(a), int(b_id)) for a, b_id in adj]
                if len(adj) > 0
                else [(uniq[i], uniq[j]) for i in range(len(uniq)) for j in range(i + 1, len(uniq))]
            )
            for a_id, b_id in pairs:
                pa, pb = sheet_pts.get(a_id), sheet_pts.get(b_id)
                if pa is not None and pb is not None:
                    m = min(len(pa), len(pb), 128)
                    self.adj_dists.append(np.linalg.norm(pa[:m] - pb[:m], axis=1))

    def summary(self) -> Dict[str, float]:
        dice = float(2.0 * self.inter / max(self.pred + self.true, 1))
        centre = float(self.centre / max(self.centres, 1))
        bce = float(self.bce_sum / max(self.bce_cnt, 1.0))
        normal_deg = float(self.normal_deg_sum / max(self.normal_cnt, 1))

        same_all = np.concatenate(self.same_dists) if self.same_dists else np.empty(0, dtype=np.float32)
        adj_all = np.concatenate(self.adj_dists) if self.adj_dists else np.empty(0, dtype=np.float32)
        if same_all.size and adj_all.size:
            s50 = float(np.percentile(same_all, 50))
            s90 = float(np.percentile(same_all, 90))
            a10 = float(np.percentile(adj_all, 10))
            a50 = float(np.percentile(adj_all, 50))
            sep_ratio = a50 / max(s50, 1e-6)
            roc_auc = compute_roc_auc(same_all, adj_all)
        else:
            s50 = s90 = a10 = a50 = sep_ratio = roc_auc = 0.0

        # Composite selection score balancing surface Dice, 2-vx separation AUC, and normal accuracy
        composite = dice + 0.5 * roc_auc - 0.005 * normal_deg
        return {
            "band_dice": dice,
            "band_bce": bce,
            "centre_recall": centre,
            "normal_deg": normal_deg,
            "embed_roc_auc": roc_auc,
            "embed_sep_ratio": sep_ratio,
            "same_p50": s50,
            "same_p90": s90,
            "adj_p10": a10,
            "adj_p50": a50,
            "composite": composite,
        }
