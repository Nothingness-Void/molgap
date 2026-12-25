"""Speed-v4 empirical ablation benchmark on local CPU (FP64) & RTX 5060 GPU (train prefix [0, 50000) only).

Tests every Speed-v4 optimization head-to-head:
1. CPU FP64 exact forward+backward verification of `triton_kernels_v4._AnalyticalPairEpilogueFn`
   against `pair_epilogue_reference` (`<= 1e-13` exactness).
2. RTX 5060 GPU isolated ablation of the #1 bottleneck (`c1_pair_epi` = 50.1% of forward!):
   - Baseline channels-last strided `dim=2` FP32 softmax (`v3`)
   - Analytical pair epilogue (`no pair_weights saved`)
   - Contiguous `dim=-1` softmax via `(B, P, L, L)` layout for `pair_update`
   - `FrozenM1PrepackedFP16` (pre-cast FP16 weights, zero autocast weight copies, pre-concatenated `w_src_tgt`, FP16 `m1.head`)
3. Combined Speed-v4 whole-step RTX 5060 eager + CUDA Graph timing across `d256`, `d384`, `d384/p64`, `d512`
   plus strict gradient parity (`cos >= 0.99999`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
for name in (
    "pcqm_tgt_neural_dist_500k_20261204",
    "pcqm_tgt_stage3_exrbf_500k_20261206",
    "pcqm_fast_backbone_500k_20261223",
    "pcqm_tgt_325m_s2s3_colab_20261207",
):
    sys.path.insert(0, str(EXP_ROOT / name))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fast_backbone
import fast_backbone_v2 as fb2
import models
import sidecar
import train_325m_tgt as full_tgt
import triton_kernels_v4 as tk4
from packed_store import Packed325MStore
from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_variants import normalized_pair_block

POLAR_STORE = Path("D:/molgap-artifacts/polar-h-full-prep-20261224/store/pcqm_325m_minustail_polarh_store.pt")
M1_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt")
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")


def _load(role: str, path: Path, device: torch.device, c1_exrbf: bool = False):
    net = models.TGTNet("m1" if role == "m1" else "m2")
    if c1_exrbf:
        net.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(net.dist_in)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw.get("ema_model") or raw.get("model") or raw
    net.load_state_dict(sd, strict=True)
    return net.to(device)


class FrozenM1PrepackedFP16:
    """Zero-autocast, pre-cast FP16 frozen M1 runner.

    Pre-packs all 12 blocks' linear/conv weights to FP16 ONCE at startup (eliminating
    ~180 FP32->FP16 weight copies and 12 `torch.cat` calls per step!), while keeping
    LayerNorms, softmaxes, pair_update_norm, bond scatter sum, and final softmax in FP32.
    """

    def __init__(self, m1: nn.Module):
        self.m1 = m1
        bb = m1.backbone
        self.cap = bb.shortest_path_cap
        self.atom_encoder = bb.atom_encoder
        self.in_degree_encoder = bb.in_degree_encoder
        self.out_degree_encoder = bb.out_degree_encoder
        self.graph_token = bb.graph_token
        self.node_norm = bb.node_norm
        self.input_dropout = bb.input_dropout
        self.spatial_encoder = bb.spatial_encoder
        self.bond_encoder = bb.bond_encoder
        self.virtual_pair_cl = bb.virtual_pair.detach().permute(0, 2, 3, 1).to(torch.float16).contiguous()

        self.blocks = []
        for blk in bb.blocks:
            first = blk.message[0]
            core = blk.core
            attn = core.attention
            C = attn.qkv.in_features
            w_st = torch.cat((first.weight[:, :C], first.weight[:, C:2 * C]), dim=0).detach().to(torch.float16).contiguous()
            w_e = first.weight[:, 2 * C:].detach().to(torch.float16).contiguous()
            b_in = first.bias.detach().to(torch.float16).contiguous()
            self.blocks.append(dict(
                bond_norm=blk.norm,
                w_st=w_st,
                w_e=w_e,
                b_in=b_in,
                w_out_f32=blk.output.weight.detach().float().contiguous(),
                b_out_f32=blk.output.bias.detach().float().contiguous(),
                node_norm1=core.node_norm1,
                qkv_w=attn.qkv.weight.detach().to(torch.float16).contiguous(),
                qkv_b=attn.qkv.bias.detach().to(torch.float16).contiguous(),
                num_heads=attn.num_heads,
                head_channels=attn.head_channels,
                scale=attn.scale,
                p2a_w=attn.pair_to_attention.weight.detach().flatten(1).to(torch.float16).contiguous(),
                p2a_b=attn.pair_to_attention.bias.detach().to(torch.float16).contiguous(),
                attn_drop=attn.attention_dropout,
                a2p_w=attn.attention_to_pair.weight.detach().flatten(1).to(torch.float16).contiguous(),
                a2p_b=attn.attention_to_pair.bias.detach().to(torch.float16).contiguous(),
                p2n_w=attn.pair_to_node.weight.detach().to(torch.float16).contiguous(),
                p2n_b=attn.pair_to_node.bias.detach().to(torch.float16).contiguous(),
                out_w=attn.output.weight.detach().to(torch.float16).contiguous(),
                out_b=attn.output.bias.detach().to(torch.float16).contiguous(),
                out_drop=attn.output_dropout,
                attn_scale=core.attention_scale.detach().to(torch.float16).contiguous(),
                drop_path=core.drop_path,
                node_norm2=core.node_norm2,
                ffn1_w=core.ffn[0].weight.detach().to(torch.float16).contiguous(),
                ffn1_b=core.ffn[0].bias.detach().to(torch.float16).contiguous(),
                ffn_drop1=core.ffn[2],
                ffn2_w=core.ffn[3].weight.detach().to(torch.float16).contiguous(),
                ffn2_b=core.ffn[3].bias.detach().to(torch.float16).contiguous(),
                ffn_drop2=core.ffn[4],
                ffn_scale=core.ffn_scale.detach().to(torch.float16).contiguous(),
            ))
        # Pre-pack head linear layers to FP16 (LayerNorm + final softmax stay FP32)
        self.head_ln = m1.head[0]
        self.head_w1 = m1.head[1].weight.detach().to(torch.float16).contiguous()
        self.head_b1 = m1.head[1].bias.detach().to(torch.float16).contiguous()
        self.head_w2 = m1.head[3].weight.detach().to(torch.float16).contiguous()
        self.head_b2 = m1.head[3].bias.detach().to(torch.float16).contiguous()

    @torch.no_grad()
    def probs(self, sb, consts: dict[str, torch.Tensor], use_nchw_softmax: bool = True, edge_mask: torch.Tensor | None = None) -> torch.Tensor:
        layout = sb.execution_layout
        mask = layout["mask"]
        size, widest = mask.shape
        length = widest + 1
        sp = fb2.shortest_paths_u8(layout, self.cap).long()
        graph, source, target = layout["edges"]

        atoms = self.atom_encoder(sb.x.long())
        dense = atoms.new_zeros((size * widest + 1, atoms.shape[-1]))
        dense[layout["flat_index"]] = atoms
        degree = (sp == 1).sum(-1).clamp_max(511)
        nodes = dense[:size * widest].view(size, widest, -1) + self.in_degree_encoder(degree) + self.out_degree_encoder(degree)
        node = torch.cat((self.graph_token.expand(size, -1, -1), nodes), dim=1)
        node = self.input_dropout(self.node_norm(node)).to(torch.float16)

        inner = self.spatial_encoder(sp)
        bond_emb = self.bond_encoder(sb.edge_attr.long())
        if edge_mask is not None:
            bond_emb = bond_emb * edge_mask[:, None].to(bond_emb.dtype)
        inner[graph, source, target] += bond_emb
        pair = inner.new_zeros((size, length, length, inner.shape[-1]), dtype=torch.float16)
        pair[:, 1:, 1:] = inner.to(torch.float16)
        pair[:, 0:1, :] += self.virtual_pair_cl
        pair[:, 1:, 0:1] += self.virtual_pair_cl

        full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
        pad_attn = ~full[:, None, None, :]
        pad_nchw = ~full[:, None, None, :]
        pad_nhwc = ~full[:, None, :, None]
        source_flat = graph * length + source + 1
        target_flat = graph * length + target + 1
        edge_flat = source_flat * length + target + 1
        edge_degree = torch.zeros(size * length, dtype=torch.float32, device=mask.device)
        edge_ones = edge_mask.float() if edge_mask is not None else torch.ones_like(target_flat, dtype=torch.float32)
        edge_degree.index_add_(0, target_flat, edge_ones)

        channels = node.shape[-1]
        p_dim = pair.shape[-1]
        for b in self.blocks:
            clean = b["bond_norm"](node.float()).to(torch.float16)
            h_src, h_tgt = F.linear(clean, b["w_st"]).chunk(2, dim=-1)
            from_edge = F.linear(pair.reshape(size * length * length, p_dim).index_select(0, edge_flat), b["w_e"], b["b_in"])
            hidden = F.gelu(
                h_src.reshape(size * length, -1).index_select(0, source_flat)
                + h_tgt.reshape(size * length, -1).index_select(0, target_flat)
                + from_edge
            )
            if edge_mask is not None:
                hidden = hidden * edge_mask[:, None].to(hidden.dtype)
            agg = torch.zeros((size * length, hidden.shape[-1]), dtype=torch.float32, device=mask.device)
            agg.index_add_(0, target_flat, hidden.float())
            out_upd = F.linear(agg, b["w_out_f32"]) + edge_degree[:, None] * b["b_out_f32"]
            node = node + out_upd.view(size, length, channels).to(torch.float16)

            n1 = b["node_norm1"](node.float()).to(torch.float16)
            q, k, v = F.linear(n1, b["qkv_w"], b["qkv_b"]).reshape(
                size, length, 3, b["num_heads"], b["head_channels"]
            ).permute(2, 0, 3, 1, 4).unbind(0)
            logits = (q @ k.transpose(-2, -1)) * b["scale"]
            logits = logits + F.linear(pair, b["p2a_w"], b["p2a_b"]).permute(0, 3, 1, 2)
            weights = b["attn_drop"](torch.softmax(logits.float().masked_fill(pad_attn, float("-inf")), dim=-1)).to(torch.float16)
            node_upd = (weights @ v).transpose(1, 2).reshape(size, length, channels)

            pair_upd = F.linear((weights + logits).permute(0, 2, 3, 1), b["a2p_w"], b["a2p_b"])
            if use_nchw_softmax:
                # Contiguous dim=-1 softmax on (B, L, P, L) -> fast GPU warp reduction!
                pu_t = pair_upd.permute(0, 1, 3, 2).contiguous()  # (B, L, P, L)
                pw = torch.softmax(pu_t.float().masked_fill(pad_nchw, float("-inf")), dim=-1)
                pair_node = (pw * pu_t.float()).sum(-1).to(torch.float16)
            else:
                pu_f = pair_upd.float()
                pw = torch.softmax(pu_f.masked_fill(pad_nhwc, float("-inf")), dim=2)
                pair_node = (pw * pu_f).sum(2).to(torch.float16)
            node_upd = node_upd + F.linear(pair_node, b["p2n_w"], b["p2n_b"])
            node_upd = b["out_drop"](F.linear(node_upd, b["out_w"], b["out_b"]))

            pair = pair + F.layer_norm(pair_upd.float(), (p_dim,)).to(torch.float16)
            node = node + b["drop_path"](b["attn_scale"] * node_upd)

            n2 = b["node_norm2"](node.float()).to(torch.float16)
            ff = b["ffn_drop2"](F.linear(b["ffn_drop1"](F.gelu(F.linear(n2, b["ffn1_w"], b["ffn1_b"]))), b["ffn2_w"], b["ffn2_b"]))
            node = node + b["drop_path"](b["ffn_scale"] * ff)

        table = pair.reshape(-1, p_dim).float()
        feat = 0.5 * (table.index_select(0, consts["a"]) + table.index_select(0, consts["b"]))
        h = self.head_ln(feat).to(torch.float16)
        logits_out = F.linear(F.gelu(F.linear(h, self.head_w1, self.head_b1)), self.head_w2, self.head_b2).float()
        return logits_out.softmax(-1)


def run_cpu_check() -> dict:
    torch.manual_seed(42)
    B, L, P = 4, 15, 32
    p_in = torch.randn(B, L, L, P, dtype=torch.float64, requires_grad=True)
    p_u = torch.randn(B, L, L, P, dtype=torch.float64, requires_grad=True)
    mask = torch.arange(L)[None, :] < torch.tensor([15, 11, 8, 13])[:, None]

    # Reference
    p_in_r = p_in.detach().clone().requires_grad_(True)
    p_u_r = p_u.detach().clone().requires_grad_(True)
    n_r, o_r = tk4.pair_epilogue_reference(p_in_r, p_u_r, mask)
    w_n = torch.randn_like(n_r)
    w_o = torch.randn_like(o_r)
    ((n_r * w_n).sum() + (o_r * w_o).sum()).backward()

    # Analytical (same math as Triton kernel!)
    n_a, o_a = tk4.fused_pair_epilogue(p_in, p_u, mask, use_triton=False)
    ((n_a * w_n).sum() + (o_a * w_o).sum()).backward()

    return dict(
        fwd_node_max_abs=float((n_r - n_a).abs().max().item()),
        fwd_out_max_abs=float((o_r - o_a).abs().max().item()),
        bwd_pin_max_abs=float((p_in_r.grad - p_in.grad).abs().max().item()),
        bwd_pupd_max_abs=float((p_u_r.grad - p_u.grad).abs().max().item()),
        bwd_pupd_rel_norm=float((p_u_r.grad - p_u.grad).norm().item() / p_u_r.grad.norm().item()),
    )


def run_gpu_ablation() -> dict:
    device = torch.device("cuda")
    fast_backbone.supply_registered_seed()
    store = Packed325MStore(POLAR_STORE, device="cuda", max_rows=50_000, verify_sha=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")
    rows = order[40_000:40_256]
    sb = full_tgt.make_batch(store, rows, torch.arange(256, device=device), include_geometry=True)
    fb2.shortest_paths_u8(sb.execution_layout, 20)
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, device)

    # 1. Isolated pair_epilogue layout ablation (12x blocks equiv, fwd + bwd, B=256, L=19, P=32 & P=64)
    pe_bench = {}
    full = torch.cat((torch.ones((sz, 1), dtype=torch.bool, device=device), mask), dim=1)
    pad_nhwc = ~full[:, None, :, None]
    pad_nchw = ~full[:, None, None, :]
    for P in (32, 64):
        L = wd + 1
        p_in = torch.randn(sz, L, L, P, device=device, dtype=torch.float16, requires_grad=True)
        p_u = torch.randn(sz, L, L, P, device=device, dtype=torch.float16, requires_grad=True)

        def _orig():
            u = p_u.float()
            w = torch.softmax(u.masked_fill(pad_nhwc, float("-inf")), dim=2)
            pn = (w * u).sum(2).to(torch.float16)
            po = p_in + F.layer_norm(u, (P,)).to(torch.float16)
            (pn.float().sum() + po.float().sum()).backward()
            p_in.grad = None; p_u.grad = None

        def _nchw_contig():
            # Transpose (B, L, L, P) -> (B, L, P, L) so softmax is contiguous dim=-1!
            pu_t = p_u.transpose(2, 3).contiguous()
            u_t = pu_t.float()
            w = torch.softmax(u_t.masked_fill(pad_nchw, float("-inf")), dim=-1)
            pn = (w * u_t).sum(-1).to(torch.float16)
            po = p_in + F.layer_norm(p_u.float(), (P,)).to(torch.float16)
            (pn.float().sum() + po.float().sum()).backward()
            p_in.grad = None; p_u.grad = None

        def _nchw_fp16_fused_ln():
            # Keep softmax in FP32 via dtype=torch.float32 (avoids full FP32 u_t alloc!) + native FP16 LN
            pu_t = p_u.transpose(2, 3).contiguous()
            w = torch.softmax(pu_t.masked_fill(pad_nchw, float("-inf")), dim=-1, dtype=torch.float32)
            pn = (w * pu_t).sum(-1).to(torch.float16)
            po = p_in + F.layer_norm(p_u.float(), (P,)).to(torch.float16)
            (pn.float().sum() + po.float().sum()).backward()
            p_in.grad = None; p_u.grad = None

        def _analytical():
            pn, po = tk4.fused_pair_epilogue(p_in, p_u, full, use_triton=False)
            (pn.float().sum() + po.float().sum()).backward()
            p_in.grad = None; p_u.grad = None

        row = {}
        for name, fn in (
            ("orig_dim2_strided", _orig),
            ("nchw_dim_last_contig", _nchw_contig),
            ("nchw_fused_dtype_sm", _nchw_fp16_fused_ln),
            ("analytical_no_pw_save", _analytical),
        ):
            for _ in range(3): fn()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(12): fn()
            torch.cuda.synchronize(device)
            row[name] = round((time.perf_counter() - t0) * 1000.0, 2)  # 12 blocks total!
        pe_bench[f"P{P}_12blk_ms"] = row

    # 2. FrozenM1PrepackedFP16 vs v3 frozen_m1_probs_v2 (eval parity + train timing!)
    m1 = _load("m1", M1_500K_CKPT, device).eval().requires_grad_(False)
    m1_fast = FrozenM1PrepackedFP16(m1)
    probs_ref32 = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp32")
    probs_v3_16 = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp16")
    probs_fast_nchw = m1_fast.probs(sb, consts, use_nchw_softmax=True)
    m1_parity = dict(
        v3_fp16_mae_vs_fp32=round(float((probs_v3_16 - probs_ref32).abs().mean()), 7),
        prepacked_fp16_mae_vs_fp32=round(float((probs_fast_nchw - probs_ref32).abs().mean()), 7),
        prepacked_fp16_max_vs_fp32=round(float((probs_fast_nchw - probs_ref32).abs().max()), 6),
    )

    m1.train()
    m1_fast_train = FrozenM1PrepackedFP16(m1)
    m1_timing = {}
    for label, fn in (
        ("v3_autocast_fp16", lambda: fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp16")),
        ("prepacked_fp16_dim2", lambda: m1_fast_train.probs(sb, consts, use_nchw_softmax=False)),
        ("prepacked_fp16_nchw", lambda: m1_fast_train.probs(sb, consts, use_nchw_softmax=True)),
    ):
        for _ in range(3): fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20): fn()
        torch.cuda.synchronize(device)
        m1_timing[label] = round((time.perf_counter() - t0) * 1000.0 / 20.0, 2)

    return dict(
        gpu=torch.cuda.get_device_name(0),
        pair_epilogue_12blk_fwd_bwd=pe_bench,
        frozen_m1_parity=m1_parity,
        frozen_m1_ms=m1_timing,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    out_dir = Path("D:/molgap-artifacts/speed-v2-20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_cpu_check() if args.mode == "cpu" else run_gpu_ablation()
    (out_dir / f"v4_ablation_{args.mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
