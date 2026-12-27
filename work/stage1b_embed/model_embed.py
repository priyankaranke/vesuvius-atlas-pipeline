"""2-vx Discriminative Sheet-Instance Embedding Head on top of frozen `AtlasMiniH`.

Architecture:
- Wraps `Qualzz/atlas-mini-h` (`AtlasMiniH`) completely frozen in `.eval()` mode (`torch.no_grad()`),
  so `band` and `normal` outputs remain 100% bit-identical to the released model.
- Hooks `base.decoder.block1` to capture the exact `/2` (2-vx) feature map `(B, 56, 64, 64, 64)`.
- Concatenates sign-invariant `/2` summary features from `band` and `normal`:
    * `band_avg`: `avg_pool3d(sigmoid(band), 2)`          -> (B, 1, 64, 64, 64)
    * `band_max`: `max_pool3d(sigmoid(band), 2)`          -> (B, 1, 64, 64, 64)
    * `normal_s6`: `avg_pool3d([nx^2,nx*ny,nx*nz,ny^2,ny*nz,nz^2], 2)` -> (B, 6, 64, 64, 64)
  Total input channels = 56 + 1 + 1 + 6 = 64.
- `Embed2vxHead` (~230K params): 2 residual 3D conv blocks (dilation 1 + dilation 2 for wide
  multi-sheet separation context) -> `Conv3d(64, 16, 1)` producing unnormalized `e in R^16`
  at exact `(64, 64, 64)` 2-vx resolution.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from constants import AFFINITY_OFFSETS_ZYX, DEFAULT_AFFINITY_SIGMA, DEFAULT_EMBED_DIM, IGNORE_INST_ID


class ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.gn1(self.conv1(x)))
        return F.silu(self.gn2(self.conv2(y)) + self.skip(x))


class Embed2vxHead(nn.Module):
    """Lightweight multi-scale 3D residual embedding head at `/2` (2-vx) resolution."""

    def __init__(self, in_ch: int = 64, hidden_ch: int = 64, embed_dim: int = DEFAULT_EMBED_DIM) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.embed_dim = embed_dim
        self.block1 = ResBlock3d(in_ch, hidden_ch, dilation=1)
        self.block2 = ResBlock3d(hidden_ch, hidden_ch, dilation=2)
        self.proj = nn.Conv3d(hidden_ch, embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.proj(x).float()


def build_sign_invariant_half_features(
    feat_half: torch.Tensor,
    band_logits: torch.Tensor,
    normal_xyz: torch.Tensor,
) -> torch.Tensor:
    """Concatenate `/2` decoder features (56 ch) + band avg/max (2 ch) + sign-invariant normal S6 (6 ch)."""
    bp = band_logits.float().sigmoid()
    b_avg = F.avg_pool3d(bp, kernel_size=2, stride=2)
    b_max = F.max_pool3d(bp, kernel_size=2, stride=2)
    n = normal_xyz.float()
    nx, ny, nz = n[:, 0:1], n[:, 1:2], n[:, 2:3]
    s6 = torch.cat((nx * nx, nx * ny, nx * nz, ny * ny, ny * nz, nz * nz), dim=1)
    s6_half = F.avg_pool3d(s6, kernel_size=2, stride=2)
    return torch.cat((feat_half.float(), b_avg, b_max, s6_half), dim=1)


class SurfaceEmbed2vx(nn.Module):
    """Frozen `AtlasMiniH` + trainable 2-vx discriminative sheet-instance embedding head."""

    def __init__(
        self,
        base_model: nn.Module,
        *,
        embed_dim: int = DEFAULT_EMBED_DIM,
        hidden_ch: int = 64,
        hook_in_ch: int = 56,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.base.requires_grad_(False)
        self.base.eval()
        if hasattr(self.base, "backbone"):
            self.base.backbone.eval()

        self._cached_half: Optional[torch.Tensor] = None
        self._hook_handle = self.base.decoder.block1.register_forward_hook(self._capture_half)
        self.head = Embed2vxHead(in_ch=hook_in_ch + 8, hidden_ch=hidden_ch, embed_dim=embed_dim)

    def _capture_half(self, _module, _inp, out: torch.Tensor) -> None:
        self._cached_half = out.detach()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen AtlasMiniH strictly in .eval() so band & normal never drift!
        self.base.eval()
        if hasattr(self.base, "backbone"):
            self.base.backbone.eval()
        return self

    def forward(
        self,
        ct: torch.Tensor,
        *,
        return_base: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run frozen AtlasMiniH and predict `(B, embed_dim, Z/2, Y/2, X/2)` 2-vx embeddings."""
        self._cached_half = None
        with torch.no_grad():
            band_logits, normal_xyz = self.base(ct)
            feat_half = self._cached_half
            self._cached_half = None
            if feat_half is None:
                raise RuntimeError("Forward hook on base.decoder.block1 did not fire")
            head_in = build_sign_invariant_half_features(feat_half, band_logits, normal_xyz)
        emb = self.head(head_in)
        if return_base:
            return emb, band_logits, normal_xyz
        return emb

    def save_head(self, path: str | Path, extra_meta: Optional[dict] = None) -> None:
        payload = {
            "head_state": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            "in_ch": self.head.in_ch,
            "hidden_ch": self.head.hidden_ch,
            "embed_dim": self.head.embed_dim,
            "meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    def load_head(self, path: str | Path, map_location="cpu") -> dict:
        ckpt = torch.load(str(path), map_location=map_location, weights_only=False)
        self.head.load_state_dict(ckpt["head_state"], strict=True)
        return ckpt.get("meta", {})


def load_surface_embed_model(
    *,
    atlas_repo: Optional[str],
    dinovol_path: Optional[str],
    weights_path: Optional[str],
    base_checkpoint: Optional[str],
    head_checkpoint: Optional[str] = None,
    device: torch.device,
    embed_dim: int = DEFAULT_EMBED_DIM,
    hidden_ch: int = 64,
) -> SurfaceEmbed2vx:
    """Instantiate `SurfaceEmbed2vx` with staged local `AtlasMiniH` weights + optional trained head."""
    if dinovol_path:
        p = str(Path(dinovol_path).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    if atlas_repo:
        p = str(Path(atlas_repo).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    import model as atlas_model_mod

    if base_checkpoint and Path(base_checkpoint).exists():
        ckpt_path = str(Path(base_checkpoint).resolve())
        from dinovol_2.training.checkpoint import backbone_state

        def _local_base_weights():
            weights, _ = backbone_state(torch.load(ckpt_path, map_location="cpu", weights_only=False))
            return weights

        atlas_model_mod.base_backbone_weights = _local_base_weights

    w_path = weights_path if (weights_path and Path(weights_path).exists()) else None
    base = atlas_model_mod.AtlasMiniH.from_pretrained(path=w_path).to(device).eval()

    if head_checkpoint and Path(head_checkpoint).exists():
        ckpt = torch.load(str(head_checkpoint), map_location="cpu", weights_only=False)
        embed_dim = int(ckpt.get("embed_dim", embed_dim))
        hidden_ch = int(ckpt.get("hidden_ch", hidden_ch))
        net = SurfaceEmbed2vx(base, embed_dim=embed_dim, hidden_ch=hidden_ch).to(device)
        net.head.load_state_dict(ckpt["head_state"], strict=True)
    else:
        net = SurfaceEmbed2vx(base, embed_dim=embed_dim, hidden_ch=hidden_ch).to(device)
    return net


# ---------------------------------------------------------------------------
# De Brabandere (2017) Discriminative Loss with 3x Adjacent-Sheet Weighting
# ---------------------------------------------------------------------------


def discriminative_loss(
    embeddings: torch.Tensor,
    inst_ids: torch.Tensor,
    adj_pairs_batch: Sequence[np.ndarray | torch.Tensor],
    *,
    delta_v: float = 0.5,
    delta_d: float = 1.5,
    adj_weight: float = 3.0,
    reg_weight: float = 0.001,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute De Brabandere discriminative instance loss with hard adjacent-sheet weighting.

    Args:
        embeddings: `(B, D, Z2, Y2, X2)` float32 embeddings.
        inst_ids:   `(B, Z2, Y2, X2)` uint8/long (`0`=bg, `1..K`=sheets, `255`=collision ignore).
        adj_pairs_batch: list of length `B`, each `(M_b, 2)` array of 1-indexed adjacent sheet ID pairs.

    Safely handles `K == 0` and `K == 1` samples with ZERO NaNs.
    """
    embeddings = embeddings.float()
    bsz, dim = embeddings.shape[0], embeddings.shape[1]
    device = embeddings.device

    total_var = embeddings.new_zeros(())
    total_dist = embeddings.new_zeros(())
    total_reg = embeddings.new_zeros(())
    valid_var_samples = 0
    valid_dist_samples = 0

    for b in range(bsz):
        emb = embeddings[b].reshape(dim, -1)  # (D, N)
        lbl = inst_ids[b].reshape(-1)         # (N,)
        valid_lbl = lbl[(lbl > 0) & (lbl < IGNORE_INST_ID)]
        if valid_lbl.numel() == 0:
            continue
        uniq = torch.unique(valid_lbl)
        k_num = int(uniq.numel())
        if k_num == 0:
            continue

        means = []
        var_terms = []
        id_to_idx: Dict[int, int] = {}
        for idx, sid_t in enumerate(uniq):
            sid = int(sid_t.item())
            id_to_idx[sid] = idx
            pts = emb[:, lbl == sid_t]  # (D, N_k)
            mu = pts.mean(dim=1)        # (D,)
            means.append(mu)
            # Smooth L2 distance for finite gradients at zero distance
            d_i = torch.sqrt(((pts - mu[:, None]) ** 2).sum(dim=0) + eps)
            var_terms.append(F.relu(d_i - delta_v).pow(2).mean())

        mu_mat = torch.stack(means, dim=0)  # (K, D)
        total_var = total_var + torch.stack(var_terms).mean()
        total_reg = total_reg + torch.sqrt((mu_mat ** 2).sum(dim=1) + eps).mean()
        valid_var_samples += 1

        if k_num >= 2:
            # Pairwise distances for all unordered pairs i < j
            diff = mu_mat[:, None, :] - mu_mat[None, :, :]  # (K, K, D)
            iu, ju = torch.triu_indices(k_num, k_num, offset=1, device=device)
            pair_diff = diff[iu, ju]  # (P, D)
            pair_dist = torch.sqrt((pair_diff ** 2).sum(dim=1) + eps)
            hinge = F.relu(2.0 * delta_d - pair_dist).pow(2)

            weights = torch.ones_like(hinge)
            adj = adj_pairs_batch[b]
            if adj is not None and len(adj) > 0:
                adj_np = adj.cpu().numpy() if isinstance(adj, torch.Tensor) else np.asarray(adj)
                # Build fast lookup from (idx_a, idx_b) -> position in triu_indices
                adj_set = set()
                for a_id, b_id in adj_np:
                    ia = id_to_idx.get(int(a_id))
                    ib = id_to_idx.get(int(b_id))
                    if ia is not None and ib is not None and ia != ib:
                        adj_set.add((min(ia, ib), max(ia, ib)))
                if adj_set:
                    w_np = np.ones(len(iu), dtype=np.float32)
                    iu_np, ju_np = iu.cpu().numpy(), ju.cpu().numpy()
                    for p_idx in range(len(iu_np)):
                        if (int(iu_np[p_idx]), int(ju_np[p_idx])) in adj_set:
                            w_np[p_idx] = adj_weight
                    weights = torch.from_numpy(w_np).to(device)

            total_dist = total_dist + (hinge * weights).sum() / weights.sum().clamp_min(1.0)
            valid_dist_samples += 1

    l_var = total_var / max(valid_var_samples, 1)
    l_dist = total_dist / max(valid_dist_samples, 1)
    l_reg = total_reg / max(valid_var_samples, 1)
    loss = l_var + l_dist + reg_weight * l_reg
    stats = {
        "loss": float(loss.detach().item()),
        "l_var": float(l_var.detach().item()),
        "l_dist": float(l_dist.detach().item()),
        "l_reg": float(l_reg.detach().item()),
    }
    return loss, stats


# ---------------------------------------------------------------------------
# Rotation-Invariant 13-Direction Affinity Computation
# ---------------------------------------------------------------------------


def compute_13dir_affinities(
    embeddings: torch.Tensor,
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> torch.Tensor:
    """Compute the 13 canonical half-neighborhood rotation-invariant affinities.

    For each offset `Δ_k = (dz, dy, dx)` in `AFFINITY_OFFSETS_ZYX`:
      `a_k(p) = exp(-||e(p) - e(p + Δ_k)||^2 / (2 * sigma^2))`
    Out-of-bounds neighbor cells on the tile edge receive `0.0`.

    Args:
        embeddings: `(B, D, Z2, Y2, X2)` float tensor.
    Returns:
        affinities: `(B, 13, Z2, Y2, X2)` float32 tensor in `[0, 1]`.
    """
    emb = embeddings.float()
    b, _, z2, y2, x2 = emb.shape
    aff = torch.zeros((b, 13, z2, y2, x2), dtype=torch.float32, device=emb.device)
    inv_2sig2 = 1.0 / (2.0 * float(sigma) * float(sigma))

    def _slice_pair(size: int, delta: int) -> Tuple[slice, slice]:
        if delta == 0:
            return slice(0, size), slice(0, size)
        if delta > 0:
            return slice(0, size - delta), slice(delta, size)
        return slice(-delta, size), slice(0, size + delta)

    for k, (dz, dy, dx) in enumerate(AFFINITY_OFFSETS_ZYX):
        sz0, sz1 = _slice_pair(z2, dz)
        sy0, sy1 = _slice_pair(y2, dy)
        sx0, sx1 = _slice_pair(x2, dx)
        diff = emb[:, :, sz0, sy0, sx0] - emb[:, :, sz1, sy1, sx1]
        dist2 = (diff * diff).sum(dim=1)
        aff[:, k, sz0, sy0, sx0] = torch.exp(-dist2 * inv_2sig2)

    return aff
