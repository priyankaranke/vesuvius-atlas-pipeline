"""Hopper SM90 Coalesced Triton NDHWC GroupNorm+SiLU(+Add) Kernels (FWD + BWD) & 64-Ch WGMMA Training Helpers.

Eliminates BOTH remaining GH200 training bottlenecks discovered by live `torch.profiler`:
  1. `nchwToNhwc` / `nhwcToNchw` cuDNN layout transposes (`97 ms/microbatch` = 18% of compiled step)
     and PyTorch Inductor's uncoalesced NDHWC GroupNorm fallback (`212 ms/microbatch`).
  2. Hopper SM90 64-channel WGMMA alignment misses on high-resolution `128^3` decoder Conv3ds
     (`97->48` and 5x `48->48` falling back to Ampere `sm80_xmma`), by fusing zero-padding
     to 64/128 channels directly into the Triton NDHWC GroupNorm+SiLU output/grad pass with
     100% exact FP32 statistics, exact autograd backward, and identical checkpoint `state_dict`!

Automatically falls back to portable PyTorch ops on CPU or non-Hopper (`SM < 9.0`) GPUs.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def is_hopper_sm90(device: torch.device) -> bool:
    if not (_HAS_TRITON and device.type == "cuda" and torch.cuda.is_available()):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if _HAS_TRITON:

    @triton.jit
    def _gn_fwd_stats_pass1(
        x_ptr,          # (B, V, C_in) BF16
        psum_ptr,       # (B, N_CHUNKS, C_valid) FP32
        psq_ptr,        # (B, N_CHUNKS, C_valid) FP32
        V: tl.constexpr,
        C_in: tl.constexpr,
        C_valid: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        VOX_PER_CHUNK: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_chunk = tl.program_id(0)
        b = tl.program_id(1)
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C_valid
        v_start = pid_chunk * VOX_PER_CHUNK
        v_end = tl.minimum(v_start + VOX_PER_CHUNK, V)

        acc_s = tl.zeros((BLOCK_V, BLOCK_C), dtype=tl.float32)
        acc_sq = tl.zeros((BLOCK_V, BLOCK_C), dtype=tl.float32)
        x_b = x_ptr + b.to(tl.int64) * V * C_in
        v = v_start
        while v < v_end:
            v_offs = v + tl.arange(0, BLOCK_V)
            m = (v_offs[:, None] < v_end) & c_mask[None, :]
            vals = tl.load(x_b + v_offs[:, None] * C_in + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
            acc_s += vals
            acc_sq += vals * vals
            v += BLOCK_V

        out_base = (b.to(tl.int64) * N_CHUNKS + pid_chunk) * C_valid
        tl.store(psum_ptr + out_base + c_offs, tl.sum(acc_s, axis=0), mask=c_mask)
        tl.store(psq_ptr + out_base + c_offs, tl.sum(acc_sq, axis=0), mask=c_mask)

    @triton.jit
    def _gn_fwd_stats_pass2(
        psum_ptr,       # (B, N_CHUNKS, C_valid) FP32
        psq_ptr,        # (B, N_CHUNKS, C_valid) FP32
        mean_ptr,       # (B, G) FP32
        rstd_ptr,       # (B, G) FP32
        C_valid: tl.constexpr,
        C_pg: tl.constexpr,
        G: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        BLOCK_CH: tl.constexpr,
        BLOCK_CG: tl.constexpr,
        INV_N: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid_bg = tl.program_id(0)
        b = pid_bg // G
        g = pid_bg % G
        ch = tl.arange(0, BLOCK_CH)
        cl = tl.arange(0, BLOCK_CG)
        m = (ch[:, None] < N_CHUNKS) & (cl[None, :] < C_pg)
        c_offs = g * C_pg + cl
        ptrs = (b.to(tl.int64) * N_CHUNKS + ch[:, None].to(tl.int64)) * C_valid + c_offs[None, :]
        s = tl.sum(tl.load(psum_ptr + ptrs, mask=m, other=0.0))
        sq = tl.sum(tl.load(psq_ptr + ptrs, mask=m, other=0.0))
        mean = s * INV_N
        var = tl.maximum(sq * INV_N - mean * mean, 0.0)
        rstd = tl.rsqrt(var + EPS)
        tl.store(mean_ptr + pid_bg, mean)
        tl.store(rstd_ptr + pid_bg, rstd)

    @triton.jit
    def _gn_fwd_apply(
        x_ptr,          # (B, V, C_in) BF16
        skip_ptr,       # (B, V, C_skip) BF16 (unused if not HAS_SKIP)
        out_ptr,        # (B, V, C_out) BF16
        mean_ptr,       # (B, G) FP32
        rstd_ptr,       # (B, G) FP32
        w_ptr,          # (C_valid,) BF16/FP32
        b_ptr,          # (C_valid,) BF16/FP32
        V: tl.constexpr,
        C_in: tl.constexpr,
        C_skip: tl.constexpr,
        C_valid: tl.constexpr,
        C_out: tl.constexpr,
        C_pg: tl.constexpr,
        G: tl.constexpr,
        HAS_SKIP: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        b = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < V
        c_offs = tl.arange(0, BLOCK_C)
        cv_mask = c_offs < C_valid
        co_mask = c_offs < C_out

        g_idx = tl.minimum(c_offs // C_pg, G - 1)
        mean = tl.load(mean_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        rstd = tl.load(rstd_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        w = tl.load(w_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)
        scale = rstd * w
        shift = bias - mean * scale

        m_in = v_mask[:, None] & cv_mask[None, :]
        x_b = x_ptr + b.to(tl.int64) * V * C_in
        x = tl.load(x_b + v_offs[:, None] * C_in + c_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
        u = x * scale[None, :] + shift[None, :]
        if HAS_SKIP:
            sk_b = skip_ptr + b.to(tl.int64) * V * C_skip
            sk = tl.load(sk_b + v_offs[:, None] * C_skip + c_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
            u = u + sk
        if APPLY_SILU:
            y = u * tl.sigmoid(u)
        else:
            y = u
        y = tl.where(cv_mask[None, :], y, 0.0)
        out_b = out_ptr + b.to(tl.int64) * V * C_out
        tl.store(out_b + v_offs[:, None] * C_out + c_offs[None, :], y.to(tl.bfloat16), mask=v_mask[:, None] & co_mask[None, :])

    @triton.jit
    def _gn_bwd_pass1(
        dy_ptr,         # (B, V, C_out) BF16
        x_ptr,          # (B, V, C_in) BF16
        skip_ptr,       # (B, V, C_skip) BF16 (unused if not HAS_SKIP)
        dskip_ptr,      # (B, V, C_skip) BF16 (unused if not HAS_SKIP)
        mean_ptr,       # (B, G) FP32
        rstd_ptr,       # (B, G) FP32
        w_ptr,          # (C_valid,) BF16/FP32
        b_ptr,          # (C_valid,) BF16/FP32
        p_du_ptr,       # (B, N_CHUNKS, C_valid) FP32  sum_v du
        p_dux_ptr,      # (B, N_CHUNKS, C_valid) FP32  sum_v du * xhat
        V: tl.constexpr,
        C_in: tl.constexpr,
        C_skip: tl.constexpr,
        C_valid: tl.constexpr,
        C_out: tl.constexpr,
        C_pg: tl.constexpr,
        G: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        VOX_PER_CHUNK: tl.constexpr,
        HAS_SKIP: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 1 of fused GN(+Add)+SiLU backward: compute chunk sums for dgamma/dbeta/c1/c2 and write dskip."""
        pid_chunk = tl.program_id(0)
        b = tl.program_id(1)
        c_offs = tl.arange(0, BLOCK_C)
        cv_mask = c_offs < C_valid
        cs_mask = c_offs < C_skip

        g_idx = tl.minimum(c_offs // C_pg, G - 1)
        mean = tl.load(mean_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        rstd = tl.load(rstd_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        w = tl.load(w_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)

        v_start = pid_chunk * VOX_PER_CHUNK
        v_end = tl.minimum(v_start + VOX_PER_CHUNK, V)

        acc_du = tl.zeros((BLOCK_V, BLOCK_C), dtype=tl.float32)
        acc_dux = tl.zeros((BLOCK_V, BLOCK_C), dtype=tl.float32)

        dy_b = dy_ptr + b.to(tl.int64) * V * C_out
        x_b = x_ptr + b.to(tl.int64) * V * C_in
        if HAS_SKIP:
            sk_b = skip_ptr + b.to(tl.int64) * V * C_skip
            dsk_b = dskip_ptr + b.to(tl.int64) * V * C_skip

        v = v_start
        while v < v_end:
            v_offs = v + tl.arange(0, BLOCK_V)
            v_mask = v_offs < v_end
            m = v_mask[:, None] & cv_mask[None, :]
            dy = tl.load(dy_b + v_offs[:, None] * C_out + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x = tl.load(x_b + v_offs[:, None] * C_in + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
            xhat = (x - mean[None, :]) * rstd[None, :]
            if APPLY_SILU:
                u = xhat * w[None, :] + bias[None, :]
                if HAS_SKIP:
                    sk = tl.load(sk_b + v_offs[:, None] * C_skip + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    u = u + sk
                sig = tl.sigmoid(u)
                du = dy * (sig * (1.0 + u * (1.0 - sig)))
            else:
                du = dy

            if HAS_SKIP:
                dsk_val = tl.where(cv_mask[None, :], du, 0.0)
                tl.store(dsk_b + v_offs[:, None] * C_skip + c_offs[None, :], dsk_val.to(tl.bfloat16), mask=v_mask[:, None] & cs_mask[None, :])

            acc_du += tl.where(m, du, 0.0)
            acc_dux += tl.where(m, du * xhat, 0.0)
            v += BLOCK_V

        out_base = (b.to(tl.int64) * N_CHUNKS + pid_chunk) * C_valid
        tl.store(p_du_ptr + out_base + c_offs, tl.sum(acc_du, axis=0), mask=cv_mask)
        tl.store(p_dux_ptr + out_base + c_offs, tl.sum(acc_dux, axis=0), mask=cv_mask)

    @triton.jit
    def _gn_bwd_pass2_dx(
        dy_ptr,         # (B, V, C_out) BF16
        x_ptr,          # (B, V, C_in) BF16
        skip_ptr,       # (B, V, C_skip) BF16
        dx_ptr,         # (B, V, C_in) BF16
        mean_ptr,       # (B, G) FP32
        rstd_ptr,       # (B, G) FP32
        c1_ptr,         # (B, G) FP32
        c2_ptr,         # (B, G) FP32
        w_ptr,          # (C_valid,) BF16/FP32
        b_ptr,          # (C_valid,) BF16/FP32
        V: tl.constexpr,
        C_in: tl.constexpr,
        C_skip: tl.constexpr,
        C_valid: tl.constexpr,
        C_out: tl.constexpr,
        C_pg: tl.constexpr,
        G: tl.constexpr,
        HAS_SKIP: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 2 of fused GN(+Add)+SiLU backward: compute exact dx in BF16 NDHWC (zero-padded tail)."""
        pid_v = tl.program_id(0)
        b = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < V
        c_offs = tl.arange(0, BLOCK_C)
        cv_mask = c_offs < C_valid
        ci_mask = c_offs < C_in

        g_idx = tl.minimum(c_offs // C_pg, G - 1)
        mean = tl.load(mean_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        rstd = tl.load(rstd_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        c1 = tl.load(c1_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        c2 = tl.load(c2_ptr + b * G + g_idx, mask=cv_mask, other=0.0)
        w = tl.load(w_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)
        bias = tl.load(b_ptr + c_offs, mask=cv_mask, other=0.0).to(tl.float32)

        m = v_mask[:, None] & cv_mask[None, :]
        dy_b = dy_ptr + b.to(tl.int64) * V * C_out
        x_b = x_ptr + b.to(tl.int64) * V * C_in
        dy = tl.load(dy_b + v_offs[:, None] * C_out + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
        x = tl.load(x_b + v_offs[:, None] * C_in + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
        xhat = (x - mean[None, :]) * rstd[None, :]
        if APPLY_SILU:
            u = xhat * w[None, :] + bias[None, :]
            if HAS_SKIP:
                sk_b = skip_ptr + b.to(tl.int64) * V * C_skip
                sk = tl.load(sk_b + v_offs[:, None] * C_skip + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
                u = u + sk
            sig = tl.sigmoid(u)
            du = dy * (sig * (1.0 + u * (1.0 - sig)))
        else:
            du = dy

        dx = rstd[None, :] * (w[None, :] * du - c1[None, :] - xhat * c2[None, :])
        dx = tl.where(cv_mask[None, :], dx, 0.0)
        dx_b = dx_ptr + b.to(tl.int64) * V * C_in
        tl.store(dx_b + v_offs[:, None] * C_in + c_offs[None, :], dx.to(tl.bfloat16), mask=v_mask[:, None] & ci_mask[None, :])

    @triton.jit
    def _concat2_pad_ndhwc_fwd(
        a_ptr, b_ptr, out_ptr,
        V: tl.constexpr, CA: tl.constexpr, CB: tl.constexpr, COUT: tl.constexpr,
        BLOCK_V: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bi = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = v_offs < V
        c_offs = tl.arange(0, BLOCK_C)
        bv = bi.to(tl.int64) * V + v_offs[:, None].to(tl.int64)
        is_a = c_offs < CA
        is_b = (c_offs >= CA) & (c_offs < CA + CB)
        av = tl.load(a_ptr + bv * CA + tl.minimum(c_offs, CA - 1)[None, :], mask=vm[:, None] & is_a[None, :], other=0.0)
        bc = tl.maximum(c_offs - CA, 0)
        bv_val = tl.load(b_ptr + bv * CB + tl.minimum(bc, CB - 1)[None, :], mask=vm[:, None] & is_b[None, :], other=0.0)
        out = tl.where(is_a[None, :], av, tl.where(is_b[None, :], bv_val, tl.zeros((BLOCK_V, BLOCK_C), dtype=tl.bfloat16)))
        tl.store(out_ptr + bv * COUT + c_offs[None, :], out, mask=vm[:, None] & (c_offs < COUT)[None, :])

    @triton.jit
    def _concat2_pad_ndhwc_bwd(
        dy_ptr, da_ptr, db_ptr,
        V: tl.constexpr, CA: tl.constexpr, CB: tl.constexpr, COUT: tl.constexpr,
        BLOCK_V: tl.constexpr, BLOCK_CA: tl.constexpr, BLOCK_CB: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bi = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = v_offs < V
        bv = bi.to(tl.int64) * V + v_offs[:, None].to(tl.int64)
        ca = tl.arange(0, BLOCK_CA)
        ma = vm[:, None] & (ca < CA)[None, :]
        da = tl.load(dy_ptr + bv * COUT + ca[None, :], mask=ma, other=0.0)
        tl.store(da_ptr + bv * CA + ca[None, :], da, mask=ma)
        cb = tl.arange(0, BLOCK_CB)
        mb = vm[:, None] & (cb < CB)[None, :]
        db = tl.load(dy_ptr + bv * COUT + (CA + cb)[None, :], mask=mb, other=0.0)
        tl.store(db_ptr + bv * CB + cb[None, :], db, mask=mb)

    @triton.jit
    def _concat3_d1_pad128_fwd(
        a_ptr, b_ptr, ct_ptr, out_ptr,
        V: tl.constexpr, C0: tl.constexpr, COUT: tl.constexpr,
        BLOCK_V: tl.constexpr, BLOCK_C0: tl.constexpr, BLOCK_REM: tl.constexpr,
    ):
        """Coalesced 3-way NDHWC concat+pad for /1 stage: [0:C0]=up0, [C0:2*C0]=skip0, [2*C0]=ct, [2*C0+1:COUT]=0."""
        pid_v = tl.program_id(0)
        bi = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = v_offs < V
        bv = bi.to(tl.int64) * V + v_offs[:, None].to(tl.int64)
        c0 = tl.arange(0, BLOCK_C0)
        m0 = vm[:, None] & (c0 < C0)[None, :]
        av = tl.load(a_ptr + bv * C0 + c0[None, :], mask=m0, other=0.0)
        tl.store(out_ptr + bv * COUT + c0[None, :], av, mask=m0)
        bv_val = tl.load(b_ptr + bv * C0 + c0[None, :], mask=m0, other=0.0)
        tl.store(out_ptr + bv * COUT + (C0 + c0)[None, :], bv_val, mask=m0)
        rem = tl.arange(0, BLOCK_REM)
        rem_n: tl.constexpr = COUT - 2 * C0
        ct_v = tl.load(ct_ptr + bi.to(tl.int64) * V + v_offs, mask=vm, other=0.0).to(tl.bfloat16)
        tail = tl.where((rem == 0)[None, :], ct_v[:, None], tl.zeros((BLOCK_V, BLOCK_REM), dtype=tl.bfloat16))
        tl.store(out_ptr + bv * COUT + (2 * C0 + rem)[None, :], tail, mask=vm[:, None] & (rem < rem_n)[None, :])

    @triton.jit
    def _concat3_d1_pad128_bwd(
        dy_ptr, da_ptr, db_ptr,
        V: tl.constexpr, C0: tl.constexpr, COUT: tl.constexpr,
        BLOCK_V: tl.constexpr, BLOCK_C0: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bi = tl.program_id(1)
        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        vm = v_offs < V
        bv = bi.to(tl.int64) * V + v_offs[:, None].to(tl.int64)
        c0 = tl.arange(0, BLOCK_C0)
        m0 = vm[:, None] & (c0 < C0)[None, :]
        da = tl.load(dy_ptr + bv * COUT + c0[None, :], mask=m0, other=0.0)
        tl.store(da_ptr + bv * C0 + c0[None, :], da, mask=m0)
        db = tl.load(dy_ptr + bv * COUT + (C0 + c0)[None, :], mask=m0, other=0.0)
        tl.store(db_ptr + bv * C0 + c0[None, :], db, mask=m0)


def _to_ndhwc_view(t: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int]]:
    """Zero-copy `(B, V, C)` view of a `channels_last_3d` `(B, C, D, H, W)` tensor."""
    b, c, d, h, w = t.shape
    if not t.is_contiguous(memory_format=torch.channels_last_3d):
        t = t.contiguous(memory_format=torch.channels_last_3d)
    return t.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c), (b, c, d, h, w)


def _from_ndhwc_view(flat: torch.Tensor, b: int, c: int, d: int, h: int, w: int) -> torch.Tensor:
    return flat.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3)


class _TritonGroupNormSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        skip: Optional[torch.Tensor],
        num_groups: int,
        eps: float,
        apply_silu: bool,
        c_valid: int,
        c_out: int,
    ) -> torch.Tensor:
        x_flat, (b, c_in, d, h, w) = _to_ndhwc_view(x)
        v = d * h * w
        c_pg = c_valid // num_groups
        block_c = max(16, _next_pow2(max(c_in, c_out)))
        block_v = 64 if block_c <= 64 else (32 if block_c <= 128 else 16)
        n_chunks = 64 if v >= 65536 else (16 if v >= 4096 else 4)
        vox_per_chunk = (v + n_chunks - 1) // n_chunks

        psum = torch.empty((b, n_chunks, c_valid), device=x.device, dtype=torch.float32)
        psq = torch.empty((b, n_chunks, c_valid), device=x.device, dtype=torch.float32)
        _gn_fwd_stats_pass1[(n_chunks, b)](
            x_flat, psum, psq,
            V=v, C_in=c_in, C_valid=c_valid, N_CHUNKS=n_chunks,
            VOX_PER_CHUNK=vox_per_chunk, BLOCK_V=block_v, BLOCK_C=block_c,
        )

        mean = torch.empty((b, num_groups), device=x.device, dtype=torch.float32)
        rstd = torch.empty((b, num_groups), device=x.device, dtype=torch.float32)
        _gn_fwd_stats_pass2[(b * num_groups,)](
            psum, psq, mean, rstd,
            C_valid=c_valid, C_pg=c_pg, G=num_groups, N_CHUNKS=n_chunks,
            BLOCK_CH=_next_pow2(n_chunks), BLOCK_CG=_next_pow2(c_pg),
            INV_N=1.0 / float(v * c_pg), EPS=float(eps),
        )

        has_skip = skip is not None
        if has_skip:
            sk_flat, (_, c_skip, _, _, _) = _to_ndhwc_view(skip)
        else:
            sk_flat = x_flat
            c_skip = c_in

        out_flat = torch.empty((b, v, c_out), device=x.device, dtype=torch.bfloat16)
        grid_v = (v + block_v - 1) // block_v
        _gn_fwd_apply[(grid_v, b)](
            x_flat, sk_flat, out_flat, mean, rstd, weight, bias,
            V=v, C_in=c_in, C_skip=c_skip, C_valid=c_valid, C_out=c_out,
            C_pg=c_pg, G=num_groups, HAS_SKIP=has_skip, APPLY_SILU=apply_silu,
            BLOCK_V=block_v, BLOCK_C=block_c,
        )

        ctx.save_for_backward(x_flat, weight, bias, mean, rstd, sk_flat if has_skip else torch.empty(0, device=x.device))
        ctx.meta = (b, c_in, d, h, w, c_skip, c_valid, c_out, num_groups, apply_silu, has_skip)
        return _from_ndhwc_view(out_flat, b, c_out, d, h, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_flat, weight, bias, mean, rstd, sk_saved = ctx.saved_tensors
        b, c_in, d, h, w, c_skip, c_valid, c_out, num_groups, apply_silu, has_skip = ctx.meta
        v = d * h * w
        c_pg = c_valid // num_groups
        dy_flat, _ = _to_ndhwc_view(grad_out)

        block_c = max(16, _next_pow2(max(c_in, c_out, c_skip)))
        block_v = 64 if block_c <= 64 else (32 if block_c <= 128 else 16)
        n_chunks = 64 if v >= 65536 else (16 if v >= 4096 else 4)
        vox_per_chunk = (v + n_chunks - 1) // n_chunks

        sk_flat = sk_saved if has_skip else x_flat
        dskip_flat = torch.empty((b, v, c_skip), device=x_flat.device, dtype=torch.bfloat16) if has_skip else x_flat
        p_du = torch.empty((b, n_chunks, c_valid), device=x_flat.device, dtype=torch.float32)
        p_dux = torch.empty((b, n_chunks, c_valid), device=x_flat.device, dtype=torch.float32)

        _gn_bwd_pass1[(n_chunks, b)](
            dy_flat, x_flat, sk_flat, dskip_flat, mean, rstd, weight, bias, p_du, p_dux,
            V=v, C_in=c_in, C_skip=c_skip, C_valid=c_valid, C_out=c_out,
            C_pg=c_pg, G=num_groups, N_CHUNKS=n_chunks, VOX_PER_CHUNK=vox_per_chunk,
            HAS_SKIP=has_skip, APPLY_SILU=apply_silu, BLOCK_V=block_v, BLOCK_C=block_c,
        )

        # Tiny (B, N_CHUNKS, C_valid) reductions on GPU (<0.03 ms!)
        sum_du_bc = p_du.sum(dim=1)    # (B, C_valid)
        sum_dux_bc = p_dux.sum(dim=1)  # (B, C_valid)
        dbeta = sum_du_bc.sum(dim=0).to(bias.dtype)
        dgamma = sum_dux_bc.sum(dim=0).to(weight.dtype)

        w_f32 = weight.float()
        inv_n = 1.0 / float(v * c_pg)
        c1 = (sum_du_bc * w_f32[None, :]).reshape(b, num_groups, c_pg).sum(dim=2) * inv_n
        c2 = (sum_dux_bc * w_f32[None, :]).reshape(b, num_groups, c_pg).sum(dim=2) * inv_n

        dx_flat = torch.empty((b, v, c_in), device=x_flat.device, dtype=torch.bfloat16)
        grid_v = (v + block_v - 1) // block_v
        _gn_bwd_pass2_dx[(grid_v, b)](
            dy_flat, x_flat, sk_flat, dx_flat, mean, rstd, c1, c2, weight, bias,
            V=v, C_in=c_in, C_skip=c_skip, C_valid=c_valid, C_out=c_out,
            C_pg=c_pg, G=num_groups, HAS_SKIP=has_skip, APPLY_SILU=apply_silu,
            BLOCK_V=block_v, BLOCK_C=block_c,
        )

        dx = _from_ndhwc_view(dx_flat, b, c_in, d, h, w)
        dskip = _from_ndhwc_view(dskip_flat, b, c_skip, d, h, w) if has_skip else None
        return dx, dgamma, dbeta, dskip, None, None, None, None, None


def triton_group_norm_silu(
    x: torch.Tensor,
    gn: nn.GroupNorm,
    *,
    skip: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
    c_out: Optional[int] = None,
) -> torch.Tensor:
    """Coalesced BF16 NDHWC GroupNorm(+Add)(+SiLU) with exact FP32 stats & optional channel zero-pad.

    Falls back automatically to portable PyTorch ops on CPU or non-BF16 tensors.
    """
    c_valid = gn.num_channels
    target_c_out = c_valid if c_out is None else int(c_out)
    if _HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        return _TritonGroupNormSiLUFn.apply(
            x, gn.weight, gn.bias, skip, gn.num_groups, gn.eps, apply_silu, c_valid, target_c_out
        )
    # Portable fallback
    xv = x[:, :c_valid] if x.shape[1] > c_valid else x
    y = gn(xv)
    if skip is not None:
        skv = skip[:, :c_valid] if skip.shape[1] > c_valid else skip
        y = y + skv
    if apply_silu:
        y = F.silu(y)
    if target_c_out > c_valid:
        y = F.pad(y, (0, 0, 0, 0, 0, 0, 0, target_c_out - c_valid))
    return y


def _pad_conv3d_weight_ndhwc(w: torch.Tensor, c_out_pad: int, c_in_pad: int) -> torch.Tensor:
    """Zero-pad Conv3d weight `(C_out, C_in, k, k, k)` to `(c_out_pad, c_in_pad, k, k, k)` in channels_last_3d."""
    c_out, c_in = w.shape[0], w.shape[1]
    if c_out_pad > c_out or c_in_pad > c_in:
        w = F.pad(w, (0, 0, 0, 0, 0, 0, 0, c_in_pad - c_in, 0, c_out_pad - c_out))
    if not w.is_contiguous(memory_format=torch.channels_last_3d):
        w = w.contiguous(memory_format=torch.channels_last_3d)
    return w


def _conv3d_ndhwc_aligned(
    x: torch.Tensor,
    conv: nn.Conv3d,
    *,
    c_out_pad: Optional[int] = None,
) -> torch.Tensor:
    """Run BF16 NDHWC Conv3d with optional 64-ch Hopper WGMMA weight padding & exact autograd."""
    c_in_x = x.shape[1]
    c_out_w, c_in_w = conv.weight.shape[0], conv.weight.shape[1]
    target_out = c_out_w if c_out_pad is None else int(c_out_pad)
    w_pad = _pad_conv3d_weight_ndhwc(conv.weight, target_out, c_in_x)
    b_pad = conv.bias
    if b_pad is not None and target_out > c_out_w:
        b_pad = F.pad(b_pad, (0, target_out - c_out_w))
    return F.conv3d(x, w_pad, b_pad, conv.stride, conv.padding, conv.dilation, conv.groups)


class _TritonConcat2PadNDHWCFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, c_out_pad: int) -> torch.Tensor:
        af, (bsz, ca, d, h, w) = _to_ndhwc_view(a)
        bf, (_, cb, _, _, _) = _to_ndhwc_view(b)
        v = d * h * w
        out_f = torch.empty((bsz, v, c_out_pad), device=a.device, dtype=torch.bfloat16)
        block_c = max(16, _next_pow2(c_out_pad))
        block_v = 32 if block_c <= 256 else 16
        _concat2_pad_ndhwc_fwd[((v + block_v - 1) // block_v, bsz)](
            af, bf, out_f, V=v, CA=ca, CB=cb, COUT=c_out_pad, BLOCK_V=block_v, BLOCK_C=block_c,
        )
        ctx.meta = (bsz, ca, cb, c_out_pad, d, h, w)
        return _from_ndhwc_view(out_f, bsz, c_out_pad, d, h, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bsz, ca, cb, c_out_pad, d, h, w = ctx.meta
        dy_f, _ = _to_ndhwc_view(grad_out)
        v = d * h * w
        da_f = torch.empty((bsz, v, ca), device=grad_out.device, dtype=torch.bfloat16)
        db_f = torch.empty((bsz, v, cb), device=grad_out.device, dtype=torch.bfloat16)
        bca = max(16, _next_pow2(ca))
        bcb = max(16, _next_pow2(cb))
        block_v = 32 if max(bca, bcb) <= 256 else 16
        _concat2_pad_ndhwc_bwd[((v + block_v - 1) // block_v, bsz)](
            dy_f, da_f, db_f, V=v, CA=ca, CB=cb, COUT=c_out_pad, BLOCK_V=block_v, BLOCK_CA=bca, BLOCK_CB=bcb,
        )
        return _from_ndhwc_view(da_f, bsz, ca, d, h, w), _from_ndhwc_view(db_f, bsz, cb, d, h, w), None


class _TritonConcatD1Pad128Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, ct_norm: torch.Tensor, c_out_pad: int) -> torch.Tensor:
        af, (bsz, c0, d, h, w) = _to_ndhwc_view(a)
        bf, _ = _to_ndhwc_view(b)
        v = d * h * w
        ct_flat = ct_norm.contiguous().reshape(bsz, v)
        out_f = torch.empty((bsz, v, c_out_pad), device=a.device, dtype=torch.bfloat16)
        bc0 = max(16, _next_pow2(c0))
        brem = max(16, _next_pow2(c_out_pad - 2 * c0))
        block_v = 64
        _concat3_d1_pad128_fwd[((v + block_v - 1) // block_v, bsz)](
            af, bf, ct_flat, out_f, V=v, C0=c0, COUT=c_out_pad, BLOCK_V=block_v, BLOCK_C0=bc0, BLOCK_REM=brem,
        )
        ctx.meta = (bsz, c0, c_out_pad, d, h, w)
        return _from_ndhwc_view(out_f, bsz, c_out_pad, d, h, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bsz, c0, c_out_pad, d, h, w = ctx.meta
        dy_f, _ = _to_ndhwc_view(grad_out)
        v = d * h * w
        da_f = torch.empty((bsz, v, c0), device=grad_out.device, dtype=torch.bfloat16)
        db_f = torch.empty((bsz, v, c0), device=grad_out.device, dtype=torch.bfloat16)
        bc0 = max(16, _next_pow2(c0))
        block_v = 64
        _concat3_d1_pad128_bwd[((v + block_v - 1) // block_v, bsz)](
            dy_f, da_f, db_f, V=v, C0=c0, COUT=c_out_pad, BLOCK_V=block_v, BLOCK_C0=bc0,
        )
        # ct_norm does not require grad (input CT)
        return _from_ndhwc_view(da_f, bsz, c0, d, h, w), _from_ndhwc_view(db_f, bsz, c0, d, h, w), None, None


def _concat_ndhwc_pad(tensors: Tuple[torch.Tensor, ...], c_out_pad: int) -> torch.Tensor:
    """Coalesced Triton NDHWC concat+pad (FWD+BWD) with portable fallback."""
    if _HAS_TRITON and tensors[0].is_cuda and tensors[0].dtype == torch.bfloat16:
        if len(tensors) == 2 and tensors[0].shape[1] + tensors[1].shape[1] <= 512:
            return _TritonConcat2PadNDHWCFn.apply(tensors[0], tensors[1], int(c_out_pad))
        if len(tensors) == 3 and tensors[0].shape[1] == tensors[1].shape[1] and tensors[2].shape[1] == 1 and not tensors[2].requires_grad:
            return _TritonConcatD1Pad128Fn.apply(tensors[0], tensors[1], tensors[2], int(c_out_pad))
    parts = []
    tot_c = 0
    for t in tensors:
        if not t.is_contiguous(memory_format=torch.channels_last_3d):
            t = t.contiguous(memory_format=torch.channels_last_3d)
        parts.append(t)
        tot_c += t.shape[1]
    if c_out_pad > tot_c:
        b, _, d, h, w = parts[0].shape
        z = torch.zeros((b, c_out_pad - tot_c, d, h, w), device=parts[0].device, dtype=parts[0].dtype).to(
            memory_format=torch.channels_last_3d
        )
        parts.append(z)
    out = torch.cat(parts, dim=1)
    if not out.is_contiguous(memory_format=torch.channels_last_3d):
        out = out.contiguous(memory_format=torch.channels_last_3d)
    return out


def _resblock_ndhwc_fwd(
    blk: nn.Module,
    x: torch.Tensor,
    *,
    c_out_pad: Optional[int] = None,
) -> torch.Tensor:
    """Exact BF16 NDHWC ResBlock3d forward using fused Triton GN+SiLU(+Add) & 64-ch Hopper padding."""
    c_valid = blk.gn1.num_channels
    pad_c = c_valid if c_out_pad is None else int(c_out_pad)
    y = _conv3d_ndhwc_aligned(x, blk.conv1, c_out_pad=pad_c)
    y = triton_group_norm_silu(y, blk.gn1, skip=None, apply_silu=True, c_out=pad_c)
    y = _conv3d_ndhwc_aligned(y, blk.conv2, c_out_pad=pad_c)
    if isinstance(blk.skip, nn.Conv3d):
        sk = _conv3d_ndhwc_aligned(x, blk.skip, c_out_pad=pad_c)
    else:
        sk = x
    return triton_group_norm_silu(y, blk.gn2, skip=sk, apply_silu=True, c_out=pad_c)


def _reduce_ndhwc_fwd(seq: nn.Sequential, x: torch.Tensor, *, c_out_pad: Optional[int] = None) -> torch.Tensor:
    conv: nn.Conv3d = seq[0]  # type: ignore[assignment]
    gn: nn.GroupNorm = seq[1]  # type: ignore[assignment]
    pad_c = gn.num_channels if c_out_pad is None else int(c_out_pad)
    y = _conv3d_ndhwc_aligned(x, conv, c_out_pad=pad_c)
    return triton_group_norm_silu(y, gn, skip=None, apply_silu=True, c_out=pad_c)


def enable_hopper_ndhwc_decoder(model: nn.Module) -> bool:
    """Activate Hopper SM90 end-to-end BF16 NDHWC + 64-ch WGMMA decoder forward/backward on `SurfaceModel`.

    Keeps 100% identical `state_dict` keys/shapes and exact autograd gradients.
    Returns True if activated, False if hardware falls back to portable PyTorch.
    """
    dec = model.decoder
    dev = next(dec.parameters()).device
    if not is_hopper_sm90(dev):
        return False

    # Convert decoder convs to channels_last_3d (zero-copy friendly for SM90 cuDNN)
    dec.to(memory_format=torch.channels_last_3d)
    from .model import build_sign_invariant_half_features

    def _align64(c: int) -> int:
        return ((c + 63) // 64) * 64

    def _hopper_decoder_forward(
        ct_norm: torch.Tensor,
        tokens: torch.Tensor,
        skips,
        mid_tokens: Optional[torch.Tensor] = None,
        *,
        return_aux: bool = False,
    ):
        # Only engage Triton NDHWC path when running BF16 on CUDA; otherwise fallback to standard forward
        if not (tokens.is_cuda and tokens.dtype == torch.bfloat16):
            return type(dec).forward(dec, ct_norm, tokens, skips, mid_tokens, return_aux=return_aux)

        c3, c2, c1, c0 = dec.cfg.widths
        c0_pad = _align64(c0)         # 48 -> 64
        c0_in_pad = _align64(2 * c0 + 1)  # 97 -> 128
        emb_in_pad = _align64(c1 + 8)     # 104 -> 128
        eh_pad = _align64(dec.cfg.embed_hidden)  # 128 -> 128

        if dec.cfg.use_mid_tokens and mid_tokens is not None:
            tok_cat = _concat_ndhwc_pad((tokens, mid_tokens), tokens.shape[1] + mid_tokens.shape[1])
        else:
            tok_cat = tokens.contiguous(memory_format=torch.channels_last_3d)

        # /8 stage (16^3)
        x = _reduce_ndhwc_fwd(dec.tokens_proj, tok_cat)
        x = _resblock_ndhwc_fwd(dec.bottom1, x)
        x = _resblock_ndhwc_fwd(dec.bottom2, x)

        # /4 stage (32^3)
        up2 = dec.up2(x)
        sk2 = _reduce_ndhwc_fwd(dec.skip2, skips[2].contiguous(memory_format=torch.channels_last_3d))
        x = _concat_ndhwc_pad((up2, sk2), 2 * c2)
        x = _resblock_ndhwc_fwd(dec.block2a, x)
        x = _resblock_ndhwc_fwd(dec.block2b, x)

        # /2 stage (64^3)
        up1 = dec.up1(x)
        sk1 = _reduce_ndhwc_fwd(dec.skip1, skips[1].contiguous(memory_format=torch.channels_last_3d))
        x = _concat_ndhwc_pad((up1, sk1), 2 * c1)
        x = _resblock_ndhwc_fwd(dec.block1a, x)
        feat_half = _resblock_ndhwc_fwd(dec.block1b, x)

        # /1 stage (128^3) — 64-ch Hopper WGMMA aligned (128->64, 64->64)!
        up0 = dec.up0(feat_half)
        sk0 = _reduce_ndhwc_fwd(dec.skip0, skips[0].contiguous(memory_format=torch.channels_last_3d))
        x0_in = _concat_ndhwc_pad((up0, sk0, ct_norm.to(feat_half.dtype)), c0_in_pad)
        x0 = _resblock_ndhwc_fwd(dec.block0a, x0_in, c_out_pad=c0_pad)
        x0 = _resblock_ndhwc_fwd(dec.block0b, x0, c_out_pad=c0_pad)

        # /1 heads (64->64 WGMMA conv + fused Triton GN+SiLU -> 1x1 conv)
        bh = _conv3d_ndhwc_aligned(x0, dec.band_head[0], c_out_pad=c0_pad)
        bh = triton_group_norm_silu(bh, dec.band_head[1], skip=None, apply_silu=True, c_out=c0)
        band_logits = dec.band_head[3](bh).float()

        nh = _conv3d_ndhwc_aligned(x0, dec.normal_head[0], c_out_pad=c0_pad)
        nh = triton_group_norm_silu(nh, dec.normal_head[1], skip=None, apply_silu=True, c_out=c0)
        normal_xyz = F.normalize(dec.normal_head[3](nh).float(), dim=1, eps=1e-6)

        # /2 embed head (104->128 WGMMA aligned!)
        emb_in = build_sign_invariant_half_features(feat_half, band_logits, normal_xyz, detach_aux=True)
        emb_in_pad_t = _concat_ndhwc_pad((emb_in,), emb_in_pad)
        em = _resblock_ndhwc_fwd(dec.embed_block1, emb_in_pad_t, c_out_pad=eh_pad)
        em = _resblock_ndhwc_fwd(dec.embed_block2, em, c_out_pad=eh_pad)
        embed_2vx = dec.embed_proj(em[:, : dec.cfg.embed_hidden]).float()

        if return_aux:
            surface_logits = dec.surface_head(x0[:, :c0]).float()
            return band_logits, normal_xyz, embed_2vx, surface_logits
        return band_logits, normal_xyz, embed_2vx

    dec.forward = _hopper_decoder_forward
    return True

