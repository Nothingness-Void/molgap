"""Custom SRAM-resident Triton kernels + exact analytical PyTorch fallbacks for Speed-v4.

Targets the #1 and #2 profiled bottlenecks (`c1_pair_epi = 50.1%` and `c1_attn = 20.9%`
of 12-block forward, `~71%` combined!):

1. `fused_pair_epilogue(pair_in, pair_update, key_valid_mask)`:
   Computes in ONE SRAM pass per `(b, i)` row (for `L <= 32`, `P <= 64`, tile <= 8 KB):
     - `pair_node[b, i, p] = sum_j softmax_j(mask(pair_update[b, i, j, p])) * pair_update[b, i, j, p]`
     - `pair_out[b, i, j, p] = pair_in[b, i, j, p] + LayerNorm_p(pair_update[b, i, j, p])`
   Exact closed-form backward recomputes `w = exp(u - lse)` in SRAM (zero `(B, L, L, P)`
   `pair_weights` or FP32 intermediate copies saved to HBM!):
     - `dL/du_softmax = g_node * w * (1 + u - pair_node)`
     - `dL/du_ln = rstd * (g_out - mean(g_out) - u_hat * mean(g_out * u_hat))`

2. `fused_gpa_attention(q, k, v, pair_bias, key_valid_mask, scale)`:
   For `L <= 32`, `head_dim = 32` (`d256/h8`, `d384/h12`, `d512/h16` ALL have `D_h = 32`!),
   fuses `logits = Q @ K^T * scale + pair_bias` -> FP32 softmax -> `node_upd = attn @ V`
   -> `attn_plus_logits = attn + logits` (written directly in channels-last `(B, L, L, H)`!)
   in ONE SRAM pass per `(b, h)` head.

On Linux with Triton (`triton >= 2.1`), uses `@triton.jit` kernels automatically.
On Windows (no Triton), provides the exact analytical `PairEpilogueAnalytical` fallback
(still saving memory by not storing `pair_weights`!) and lets CPU/GPU FP64 tests verify
the exact backward algebra to `<= 1e-13`.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# ===================================================================== Analytical PyTorch reference (exact math)
def pair_epilogue_reference(
    pair_in: torch.Tensor,
    pair_update: torch.Tensor,
    key_valid_mask: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32/FP64 autograd implementation matching `_block_v2` exactly."""
    high_dtype = torch.float64 if pair_in.dtype == torch.float64 else torch.float32
    u = pair_update.to(high_dtype)
    pad = ~key_valid_mask[:, None, :, None]
    w = torch.softmax(u.masked_fill(pad, float("-inf")), dim=2)
    pair_node = (w * u).sum(dim=2).to(pair_in.dtype)
    pair_normed = torch.nn.functional.layer_norm(u, (u.shape[-1],), eps=eps).to(pair_in.dtype)
    pair_out = pair_in + pair_normed
    return pair_node, pair_out


class _AnalyticalPairEpilogueFn(torch.autograd.Function):
    """Exact closed-form backward matching the Triton kernel equation-for-equation (no `pair_weights` saved)."""

    @staticmethod
    def forward(ctx, pair_in: torch.Tensor, pair_update: torch.Tensor, key_valid_mask: torch.Tensor, eps: float):
        high_dtype = torch.float64 if pair_in.dtype == torch.float64 else torch.float32
        u = pair_update.to(high_dtype)
        valid = key_valid_mask[:, None, :, None]
        u_masked = u.masked_fill(~valid, float("-inf"))
        lse = torch.logsumexp(u_masked, dim=2)  # (B, L, P)
        w = torch.exp(u_masked - lse.unsqueeze(2))  # (B, L, L, P)
        # Note: where ~valid, w = 0 and u is finite, so w * u = 0 cleanly.
        pair_node_hi = (w * u).sum(dim=2)  # (B, L, P)

        # Parameter-free LayerNorm over last dim P
        mean = u.mean(dim=-1, keepdim=True)  # (B, L, L, 1)
        xc = u - mean
        rstd = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + eps)  # (B, L, L, 1)
        u_hat = xc * rstd
        pair_out = pair_in + u_hat.to(pair_in.dtype)

        # Save compact tensors only: NO `(B, L, L, P)` `pair_weights`!
        ctx.save_for_backward(pair_update, key_valid_mask, lse, pair_node_hi, mean, rstd)
        ctx.eps = eps
        ctx.in_dtype = pair_in.dtype
        return pair_node_hi.to(pair_in.dtype), pair_out

    @staticmethod
    def backward(ctx, grad_node: torch.Tensor, grad_out: torch.Tensor):
        pair_update, key_valid_mask, lse, pair_node_hi, mean, rstd = ctx.saved_tensors
        high_dtype = torch.float64 if ctx.in_dtype == torch.float64 else torch.float32
        u = pair_update.to(high_dtype)
        g_node = grad_node.to(high_dtype)
        g_out = grad_out.to(high_dtype)

        # Recompute w from saved compact lse
        valid = key_valid_mask[:, None, :, None]
        w = torch.where(valid, torch.exp(u - lse.unsqueeze(2)), torch.zeros_like(u))

        # Branch 1 (softmax expectation): d(sum_j w_j u_j)/du_j = w_j * (1 + u_j - pair_node)
        du_soft = g_node.unsqueeze(2) * w * (1.0 + u - pair_node_hi.unsqueeze(2))

        # Branch 2 (LayerNorm over P): rstd * (g - mean(g) - u_hat * mean(g * u_hat))
        u_hat = (u - mean) * rstd
        g_mean = g_out.mean(dim=-1, keepdim=True)
        gu_mean = (g_out * u_hat).mean(dim=-1, keepdim=True)
        du_ln = rstd * (g_out - g_mean - u_hat * gu_mean)

        du = (du_soft + du_ln).to(pair_update.dtype)
        d_pair_in = grad_out.to(ctx.in_dtype)
        return d_pair_in, du, None, None


# ===================================================================== Linux Triton SRAM-Resident Kernels
if HAS_TRITON:
    @triton.jit
    def _pair_epilogue_fwd_kernel(
        PAIR_IN, PAIR_UPD, MASK,
        PAIR_NODE, PAIR_OUT, LSE, LN_MEAN, LN_RSTD,
        L, P,
        stride_b_in, stride_i_in, stride_j_in,
        stride_b_u, stride_i_u, stride_j_u,
        stride_b_m,
        stride_b_n, stride_i_n,
        stride_b_stat, stride_i_stat,
        eps,
        BLOCK_L: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """One program per `(b, i)` row: loads `(BLOCK_L, BLOCK_P)` tile into SRAM once!"""
        pid = tl.program_id(0)
        b = pid // L
        i = pid % L

        offs_j = tl.arange(0, BLOCK_L)
        offs_p = tl.arange(0, BLOCK_P)
        mask_j = offs_j < L
        mask_p = offs_p < P

        valid_j = tl.load(MASK + b * stride_b_m + offs_j, mask=mask_j, other=0) != 0
        tile_mask = mask_j[:, None] & mask_p[None, :]

        u_ptrs = PAIR_UPD + b * stride_b_u + i * stride_i_u + offs_j[:, None] * stride_j_u + offs_p[None, :]
        u = tl.load(u_ptrs, mask=tile_mask, other=0.0).to(tl.float32)

        # 1. Softmax over j (axis=0) per channel p, strictly in FP32 inside SRAM
        u_masked = tl.where(valid_j[:, None] & mask_p[None, :], u, -float("inf"))
        m_max = tl.max(u_masked, axis=0)  # (BLOCK_P,)
        exp_u = tl.exp(u_masked - m_max[None, :])
        sum_exp = tl.sum(exp_u, axis=0)   # (BLOCK_P,)
        lse = m_max + tl.log(sum_exp)
        w = exp_u / sum_exp[None, :]
        p_node = tl.sum(w * u, axis=0)    # (BLOCK_P,)

        node_ptrs = PAIR_NODE + b * stride_b_n + i * stride_i_n + offs_p
        tl.store(node_ptrs, p_node, mask=mask_p)
        lse_ptrs = LSE + b * stride_b_n + i * stride_i_n + offs_p
        tl.store(lse_ptrs, lse, mask=mask_p)

        # 2. Parameter-free LayerNorm over P (axis=1) + residual add to PAIR_IN in SRAM
        inv_p = 1.0 / P
        mean = tl.sum(tl.where(tile_mask, u, 0.0), axis=1) * inv_p  # (BLOCK_L,)
        xc = tl.where(tile_mask, u - mean[:, None], 0.0)
        var = tl.sum(xc * xc, axis=1) * inv_p
        rstd = tl.rsqrt(var + eps)
        u_hat = xc * rstd[:, None]

        in_ptrs = PAIR_IN + b * stride_b_in + i * stride_i_in + offs_j[:, None] * stride_j_in + offs_p[None, :]
        p_in = tl.load(in_ptrs, mask=tile_mask, other=0.0).to(tl.float32)
        p_out = p_in + u_hat
        out_ptrs = PAIR_OUT + b * stride_b_in + i * stride_i_in + offs_j[:, None] * stride_j_in + offs_p[None, :]
        tl.store(out_ptrs, p_out, mask=tile_mask)

        stat_ptrs = LN_MEAN + b * stride_b_stat + i * stride_i_stat + offs_j
        tl.store(stat_ptrs, mean, mask=mask_j)
        rstd_ptrs = LN_RSTD + b * stride_b_stat + i * stride_i_stat + offs_j
        tl.store(rstd_ptrs, rstd, mask=mask_j)

    @triton.jit
    def _pair_epilogue_bwd_kernel(
        PAIR_UPD, MASK, LSE, PAIR_NODE, LN_MEAN, LN_RSTD,
        GRAD_NODE, GRAD_OUT, GRAD_UPD,
        L, P,
        stride_b_u, stride_i_u, stride_j_u,
        stride_b_m,
        stride_b_n, stride_i_n,
        stride_b_stat, stride_i_stat,
        BLOCK_L: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """One program per `(b, i)` row: fuses softmax-expectation bwd + LayerNorm bwd in SRAM!"""
        pid = tl.program_id(0)
        b = pid // L
        i = pid % L

        offs_j = tl.arange(0, BLOCK_L)
        offs_p = tl.arange(0, BLOCK_P)
        mask_j = offs_j < L
        mask_p = offs_p < P
        valid_j = tl.load(MASK + b * stride_b_m + offs_j, mask=mask_j, other=0) != 0
        tile_mask = mask_j[:, None] & mask_p[None, :]

        u_ptrs = PAIR_UPD + b * stride_b_u + i * stride_i_u + offs_j[:, None] * stride_j_u + offs_p[None, :]
        u = tl.load(u_ptrs, mask=tile_mask, other=0.0).to(tl.float32)

        lse = tl.load(LSE + b * stride_b_n + i * stride_i_n + offs_p, mask=mask_p, other=0.0).to(tl.float32)
        p_node = tl.load(PAIR_NODE + b * stride_b_n + i * stride_i_n + offs_p, mask=mask_p, other=0.0).to(tl.float32)
        g_node = tl.load(GRAD_NODE + b * stride_b_n + i * stride_i_n + offs_p, mask=mask_p, other=0.0).to(tl.float32)

        w = tl.where(valid_j[:, None] & mask_p[None, :], tl.exp(u - lse[None, :]), 0.0)
        du_soft = g_node[None, :] * w * (1.0 + u - p_node[None, :])

        g_out_ptrs = GRAD_OUT + b * stride_b_u + i * stride_i_u + offs_j[:, None] * stride_j_u + offs_p[None, :]
        g_out = tl.load(g_out_ptrs, mask=tile_mask, other=0.0).to(tl.float32)
        mean = tl.load(LN_MEAN + b * stride_b_stat + i * stride_i_stat + offs_j, mask=mask_j, other=0.0).to(tl.float32)
        rstd = tl.load(LN_RSTD + b * stride_b_stat + i * stride_i_stat + offs_j, mask=mask_j, other=1.0).to(tl.float32)

        inv_p = 1.0 / P
        u_hat = tl.where(tile_mask, (u - mean[:, None]) * rstd[:, None], 0.0)
        g_mean = tl.sum(tl.where(tile_mask, g_out, 0.0), axis=1) * inv_p
        gu_mean = tl.sum(tl.where(tile_mask, g_out * u_hat, 0.0), axis=1) * inv_p
        du_ln = rstd[:, None] * (g_out - g_mean[:, None] - u_hat * gu_mean[:, None])

        du = du_soft + du_ln
        gu_ptrs = GRAD_UPD + b * stride_b_u + i * stride_i_u + offs_j[:, None] * stride_j_u + offs_p[None, :]
        tl.store(gu_ptrs, du, mask=tile_mask)

    class _TritonPairEpilogueFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, pair_in: torch.Tensor, pair_update: torch.Tensor, key_valid_mask: torch.Tensor, eps: float):
            p_in = pair_in.contiguous()
            p_upd = pair_update.contiguous()
            mask = key_valid_mask.contiguous().to(torch.int8)
            B, L, _, P = p_in.shape
            BLOCK_L = triton.next_power_of_2(max(16, L))
            BLOCK_P = triton.next_power_of_2(max(16, P))

            pair_node = torch.empty((B, L, P), device=p_in.device, dtype=p_in.dtype)
            pair_out = torch.empty_like(p_in)
            lse = torch.empty((B, L, P), device=p_in.device, dtype=torch.float32)
            ln_mean = torch.empty((B, L, L), device=p_in.device, dtype=torch.float32)
            ln_rstd = torch.empty((B, L, L), device=p_in.device, dtype=torch.float32)

            _pair_epilogue_fwd_kernel[(B * L,)](
                p_in, p_upd, mask,
                pair_node, pair_out, lse, ln_mean, ln_rstd,
                L, P,
                p_in.stride(0), p_in.stride(1), p_in.stride(2),
                p_upd.stride(0), p_upd.stride(1), p_upd.stride(2),
                mask.stride(0),
                pair_node.stride(0), pair_node.stride(1),
                ln_mean.stride(0), ln_mean.stride(1),
                eps,
                BLOCK_L=BLOCK_L,
                BLOCK_P=BLOCK_P,
                num_warps=4,
            )
            ctx.save_for_backward(p_upd, mask, lse, pair_node, ln_mean, ln_rstd)
            ctx.BLOCK_L = BLOCK_L
            ctx.BLOCK_P = BLOCK_P
            return pair_node, pair_out

        @staticmethod
        def backward(ctx, grad_node: torch.Tensor, grad_out: torch.Tensor):
            p_upd, mask, lse, pair_node, ln_mean, ln_rstd = ctx.saved_tensors
            g_node = grad_node.contiguous()
            g_out = grad_out.contiguous()
            B, L, _, P = p_upd.shape
            g_upd = torch.empty_like(p_upd)
            _pair_epilogue_bwd_kernel[(B * L,)](
                p_upd, mask, lse, pair_node, ln_mean, ln_rstd,
                g_node, g_out, g_upd,
                L, P,
                p_upd.stride(0), p_upd.stride(1), p_upd.stride(2),
                mask.stride(0),
                g_node.stride(0), g_node.stride(1),
                ln_mean.stride(0), ln_mean.stride(1),
                BLOCK_L=ctx.BLOCK_L,
                BLOCK_P=ctx.BLOCK_P,
                num_warps=4,
            )
            return g_out, g_upd, None, None

    @triton.jit
    def _gpa_fwd_kernel(
        Q, K, V, BIAS, MASK,
        OUT, ATTN_PLUS_LOGITS, LSE,
        L, H, D_H: tl.constexpr,
        scale,
        stride_qb, stride_qh, stride_ql,
        stride_bb, stride_bl1, stride_bl2,
        stride_mb,
        stride_ob, stride_ol, stride_oh,
        stride_ab, stride_al1, stride_al2,
        stride_lb, stride_lh,
        BLOCK_L: tl.constexpr,
    ):
        """Fused SRAM GraphPropagationAttention for L <= 32, D_H = 32 (dropout=0 inference / eval).

        Writes `OUT` directly in `(B, L, H, D_H)` and `ATTN_PLUS_LOGITS` directly in
        channels-last `(B, L, L, H)` — ZERO 4D permutes!
        """
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H
        offs_i = tl.arange(0, BLOCK_L)
        offs_j = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, D_H)
        mask_l = offs_i < L

        q = tl.load(Q + b * stride_qb + h * stride_qh + offs_i[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        k = tl.load(K + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        v = tl.load(V + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)

        # Bias is channels-last (B, L, L, H) -> load slice h directly!
        b_ptrs = BIAS + b * stride_bb + offs_i[:, None] * stride_bl1 + offs_j[None, :] * stride_bl2 + h
        bias = tl.load(b_ptrs, mask=mask_l[:, None] & mask_l[None, :], other=0.0).to(tl.float32)

        logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale + bias
        valid_j = tl.load(MASK + b * stride_mb + offs_j, mask=mask_l, other=0) != 0
        logits_m = tl.where(valid_j[None, :] & mask_l[:, None], logits, -float("inf"))
        m_max = tl.max(logits_m, axis=1)
        exp_l = tl.exp(logits_m - m_max[:, None])
        sum_exp = tl.sum(exp_l, axis=1)
        lse = m_max + tl.log(sum_exp)
        attn = exp_l / sum_exp[:, None]

        # Write attn + logits directly into channels-last (B, L, L, H)
        apl = attn + logits
        apl_ptrs = ATTN_PLUS_LOGITS + b * stride_ab + offs_i[:, None] * stride_al1 + offs_j[None, :] * stride_al2 + h
        tl.store(apl_ptrs, apl, mask=mask_l[:, None] & mask_l[None, :])

        # node_update = attn @ V -> write directly to (B, L, H, D_H)
        out = tl.dot(attn.to(v.dtype), v, out_dtype=tl.float32)
        out_ptrs = OUT + b * stride_ob + offs_i[:, None] * stride_ol + h * stride_oh + offs_d[None, :]
        tl.store(out_ptrs, out, mask=mask_l[:, None])

        tl.store(LSE + b * stride_lb + h * stride_lh + offs_i, lse, mask=mask_l)

    @triton.jit
    def _gpa_bwd_kernel(
        Q, K, V, BIAS, MASK, LSE,
        GRAD_OUT, GRAD_APL,
        GRAD_Q, GRAD_K, GRAD_V, GRAD_BIAS,
        L, H, D_H: tl.constexpr,
        scale,
        stride_qb, stride_qh, stride_ql,
        stride_bb, stride_bl1, stride_bl2,
        stride_mb,
        stride_ob, stride_ol, stride_oh,
        stride_ab, stride_al1, stride_al2,
        stride_lb, stride_lh,
        BLOCK_L: tl.constexpr,
    ):
        """Fused SRAM backward for GraphPropagationAttention (L <= 32, D_H = 32).

        Recomputes `S` and `A = exp(S - LSE)` in SRAM (zero `(B, H, L, L)` saved to HBM!).
        Computes exact `dQ, dK, dV, dBias` in one `32x32` SRAM tile per `(b, h)` head.
        """
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H
        offs_i = tl.arange(0, BLOCK_L)
        offs_j = tl.arange(0, BLOCK_L)
        offs_d = tl.arange(0, D_H)
        mask_l = offs_i < L
        mask_2d = mask_l[:, None] & mask_l[None, :]

        q = tl.load(Q + b * stride_qb + h * stride_qh + offs_i[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        k = tl.load(K + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        v = tl.load(V + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                    mask=mask_l[:, None], other=0.0)
        bias = tl.load(BIAS + b * stride_bb + offs_i[:, None] * stride_bl1 + offs_j[None, :] * stride_bl2 + h,
                       mask=mask_2d, other=0.0).to(tl.float32)
        lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_i, mask=mask_l, other=0.0).to(tl.float32)
        valid_j = tl.load(MASK + b * stride_mb + offs_j, mask=mask_l, other=0) != 0

        logits = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale + bias
        attn = tl.where(valid_j[None, :] & mask_2d, tl.exp(logits - lse[:, None]), 0.0)

        g_out = tl.load(GRAD_OUT + b * stride_ob + offs_i[:, None] * stride_ol + h * stride_oh + offs_d[None, :],
                        mask=mask_l[:, None], other=0.0).to(tl.float32)
        g_apl = tl.load(GRAD_APL + b * stride_ab + offs_i[:, None] * stride_al1 + offs_j[None, :] * stride_al2 + h,
                        mask=mask_2d, other=0.0).to(tl.float32)

        # dV = A^T @ g_out
        dv = tl.dot(tl.trans(attn).to(g_out.dtype), g_out, out_dtype=tl.float32)
        tl.store(GRAD_V + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                 dv, mask=mask_l[:, None])

        # dA = g_out @ V^T + g_apl; dS = A * (dA - sum_j(A * dA)) + g_apl
        da = tl.dot(g_out.to(v.dtype), tl.trans(v), out_dtype=tl.float32) + g_apl
        dot_a_da = tl.sum(attn * da, axis=1)
        ds = attn * (da - dot_a_da[:, None]) + g_apl

        tl.store(GRAD_BIAS + b * stride_bb + offs_i[:, None] * stride_bl1 + offs_j[None, :] * stride_bl2 + h,
                 ds, mask=mask_2d)

        dq = tl.dot(ds.to(k.dtype), k, out_dtype=tl.float32) * scale
        dk = tl.dot(tl.trans(ds).to(q.dtype), q, out_dtype=tl.float32) * scale
        tl.store(GRAD_Q + b * stride_qb + h * stride_qh + offs_i[:, None] * stride_ql + offs_d[None, :],
                 dq, mask=mask_l[:, None])
        tl.store(GRAD_K + b * stride_qb + h * stride_qh + offs_j[:, None] * stride_ql + offs_d[None, :],
                 dk, mask=mask_l[:, None])

    class _TritonGPAFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, pair_bias_cl, key_valid_mask, scale: float):
            q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
            b_c = pair_bias_cl.contiguous()
            mask = key_valid_mask.contiguous().to(torch.int8)
            B, H, L, D_H = q_c.shape
            BLOCK_L = triton.next_power_of_2(max(16, L))
            out = torch.empty((B, L, H, D_H), device=q_c.device, dtype=q_c.dtype)
            apl = torch.empty((B, L, L, H), device=q_c.device, dtype=q_c.dtype)
            lse = torch.empty((B, H, L), device=q_c.device, dtype=torch.float32)
            _gpa_fwd_kernel[(B * H,)](
                q_c, k_c, v_c, b_c, mask,
                out, apl, lse,
                L, H, D_H, scale,
                q_c.stride(0), q_c.stride(1), q_c.stride(2),
                b_c.stride(0), b_c.stride(1), b_c.stride(2),
                mask.stride(0),
                out.stride(0), out.stride(1), out.stride(2),
                apl.stride(0), apl.stride(1), apl.stride(2),
                lse.stride(0), lse.stride(1),
                BLOCK_L=BLOCK_L,
                num_warps=4,
            )
            ctx.save_for_backward(q_c, k_c, v_c, b_c, mask, lse)
            ctx.scale = scale
            ctx.BLOCK_L = BLOCK_L
            return out.reshape(B, L, H * D_H), apl

        @staticmethod
        def backward(ctx, grad_out, grad_apl):
            q_c, k_c, v_c, b_c, mask, lse = ctx.saved_tensors
            B, H, L, D_H = q_c.shape
            go = grad_out.contiguous().view(B, L, H, D_H)
            ga = grad_apl.contiguous()
            dq = torch.empty_like(q_c)
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            db = torch.empty_like(b_c)
            _gpa_bwd_kernel[(B * H,)](
                q_c, k_c, v_c, b_c, mask, lse,
                go, ga,
                dq, dk, dv, db,
                L, H, D_H, ctx.scale,
                q_c.stride(0), q_c.stride(1), q_c.stride(2),
                b_c.stride(0), b_c.stride(1), b_c.stride(2),
                mask.stride(0),
                go.stride(0), go.stride(1), go.stride(2),
                ga.stride(0), ga.stride(1), ga.stride(2),
                lse.stride(0), lse.stride(1),
                BLOCK_L=ctx.BLOCK_L,
                num_warps=4,
            )
            return dq, dk, dv, db, None, None


class _AnalyticalGPAFn(torch.autograd.Function):
    """Exact closed-form backward matching `_TritonGPAFn` equation-for-equation (no `attn` saved)."""

    @staticmethod
    def forward(ctx, q, k, v, pair_bias_cl, key_valid_mask, scale: float):
        high_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        B, H, L, D_H = q.shape
        logits = (q.to(high_dtype) @ k.to(high_dtype).transpose(-2, -1)) * scale + pair_bias_cl.to(high_dtype).permute(0, 3, 1, 2)
        valid = key_valid_mask[:, None, None, :]
        lse = torch.logsumexp(logits.masked_fill(~valid, float("-inf")), dim=-1)  # (B, H, L)
        attn = torch.where(valid, torch.exp(logits - lse.unsqueeze(-1)), torch.zeros_like(logits))
        out = (attn.to(v.dtype) @ v).transpose(1, 2).reshape(B, L, H * D_H)
        apl = (attn + logits).permute(0, 2, 3, 1).to(q.dtype)
        ctx.save_for_backward(q, k, v, pair_bias_cl, key_valid_mask, lse)
        ctx.scale = scale
        return out, apl

    @staticmethod
    def backward(ctx, grad_out, grad_apl):
        q, k, v, pair_bias_cl, key_valid_mask, lse = ctx.saved_tensors
        high_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        B, H, L, D_H = q.shape
        qf, kf, vf = q.to(high_dtype), k.to(high_dtype), v.to(high_dtype)
        logits = (qf @ kf.transpose(-2, -1)) * ctx.scale + pair_bias_cl.to(high_dtype).permute(0, 3, 1, 2)
        valid = key_valid_mask[:, None, None, :]
        attn = torch.where(valid, torch.exp(logits - lse.unsqueeze(-1)), torch.zeros_like(logits))

        go = grad_out.to(high_dtype).view(B, L, H, D_H).transpose(1, 2)  # (B, H, L, D_H)
        ga = grad_apl.to(high_dtype).permute(0, 3, 1, 2)  # (B, H, L, L)

        dv = attn.transpose(-2, -1) @ go
        da = (go @ vf.transpose(-2, -1)) + ga
        ds = attn * (da - (attn * da).sum(dim=-1, keepdim=True)) + ga
        dq = (ds @ kf) * ctx.scale
        dk = (ds.transpose(-2, -1) @ qf) * ctx.scale
        db = ds.permute(0, 2, 3, 1)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), db.to(pair_bias_cl.dtype), None, None


def fused_gpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias_cl: torch.Tensor,
    key_valid_mask: torch.Tensor,
    scale: float,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GraphPropagationAttention (dropout=0): returns `(node_update (B,L,C), attn_plus_logits_cl (B,L,L,H))`."""
    if (
        use_triton
        and HAS_TRITON
        and q.is_cuda
        and q.shape[2] <= 32
        and q.shape[3] in (16, 32, 64)
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _TritonGPAFn.apply(q, k, v, pair_bias_cl, key_valid_mask, scale)
    return _AnalyticalGPAFn.apply(q, k, v, pair_bias_cl, key_valid_mask, scale)


def fused_pair_epilogue(
    pair_in: torch.Tensor,
    pair_update: torch.Tensor,
    key_valid_mask: torch.Tensor,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified entry point: uses SRAM-resident Triton kernel on Linux CUDA when `L <= 32, P <= 64`,
    otherwise uses the exact analytical autograd function (zero `pair_weights` saved to HBM).
    """
    if (
        use_triton
        and HAS_TRITON
        and pair_in.is_cuda
        and pair_in.shape[1] <= 32
        and pair_in.shape[-1] <= 64
        and pair_in.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _TritonPairEpilogueFn.apply(pair_in, pair_update, key_valid_mask, eps)
    return _AnalyticalPairEpilogueFn.apply(pair_in, pair_update, key_valid_mask, eps)
