"""Speed-v6 complete local verification (CPU FP64 + custom_op opcheck + RTX 5060 GPU parity & speed).

Strictly reads ONLY official training rows `[0, 50000)`. Zero dev/sel/tail/valid access.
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

import bench_v4_ideas as bv4
import fast_backbone
import fast_backbone_v2 as fb2
import fast_backbone_v6 as fb6
import models
import sidecar
import train_325m_tgt as full_tgt
import triton_kernels_v6 as tk6
import width_expand_v5 as we5
from packed_store import Packed325MStore
from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_variants import normalized_pair_block

POLAR_STORE = Path("D:/molgap-artifacts/polar-h-full-prep-20261224/store/pcqm_325m_minustail_polarh_store.pt")
M1_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt")
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")


def run_cpu_opchecks() -> dict:
    """Verify exact FP64 forward+backward AND `torch.library.opcheck` (FakeTensor/Dynamo/Autograd) on ALL 3 custom_ops!"""
    torch.manual_seed(0)
    res = {}

    # 1. Pair Epilogue custom_op
    B, L, P = 3, 15, 32
    p_in = torch.randn(B, L, L, P, dtype=torch.float64, requires_grad=True)
    p_u = torch.randn(B, L, L, P, dtype=torch.float64, requires_grad=True)
    mask = torch.arange(L)[None, :] < torch.tensor([15, 11, 8])[:, None]
    torch.library.opcheck(tk6._op_pair_epilogue_fwd, (p_in.detach(), p_u.detach(), mask, 1e-5))
    # Exact FP64 bwd vs reference
    p_in_r, p_u_r = p_in.detach().clone().requires_grad_(True), p_u.detach().clone().requires_grad_(True)
    u_r = p_u_r
    w_r = torch.softmax(u_r.masked_fill(~mask[:, None, :, None], float("-inf")), dim=2)
    pn_r = (w_r * u_r).sum(2)
    po_r = p_in_r + F.layer_norm(u_r, (P,))
    wn, wo = torch.randn_like(pn_r), torch.randn_like(po_r)
    ((pn_r * wn).sum() + (po_r * wo).sum()).backward()
    pn_6, po_6 = tk6.fused_pair_epilogue_v6(p_in, p_u, mask)
    ((pn_6 * wn).sum() + (po_6 * wo).sum()).backward()
    res["pair_epilogue_custom_op"] = dict(
        opcheck="PASS",
        fwd_max=float((po_r - po_6).abs().max().item()),
        bwd_rel=float((p_u_r.grad - p_u.grad).norm().item() / p_u_r.grad.norm().item()),
    )

    # 2. Fused GPA custom_op WITH dropout > 0!
    H, D_H = 8, 32
    scale = D_H ** -0.5
    q = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(B, L, L, H, dtype=torch.float64, requires_grad=True)
    torch.library.opcheck(tk6._op_gpa_fwd, (q.detach(), k.detach(), v.detach(), bias.detach(), mask, scale, 0.1, 123))
    # Exact FP64 bwd with dropout=0.1 against matching generator
    qr, kr, vr, br = [t.detach().clone().requires_grad_(True) for t in (q, k, v, bias)]
    logits_r = (qr @ kr.transpose(-2, -1)) * scale + br.permute(0, 3, 1, 2)
    attn_r = torch.softmax(logits_r.masked_fill(~mask[:, None, None, :], float("-inf")), dim=-1)
    gen = torch.Generator().manual_seed(123)
    keep = torch.rand(attn_r.shape, generator=gen) > 0.1
    attn_d = torch.where(keep, attn_r / 0.9, torch.zeros_like(attn_r))
    out_r = (attn_d @ vr).transpose(1, 2).reshape(B, L, H * D_H)
    apl_r = (attn_d + logits_r).permute(0, 2, 3, 1)
    wg1, wg2 = torch.randn_like(out_r), torch.randn_like(apl_r)
    ((out_r * wg1).sum() + (apl_r * wg2).sum()).backward()
    out_6, apl_6 = tk6.fused_gpa_v6(q, k, v, bias, mask, scale, dropout_p=0.1, philox_seed=123)
    ((out_6 * wg1).sum() + (apl_6 * wg2).sum()).backward()
    res["gpa_dropout_custom_op"] = dict(
        opcheck="PASS",
        fwd_max=float((out_r - out_6).abs().max().item()),
        bwd_dq_rel=float((qr.grad - q.grad).norm().item() / qr.grad.norm().item()),
        bwd_dbias_rel=float((br.grad - bias.grad).norm().item() / br.grad.norm().item()),
    )

    # 3. Fused Bond Gather+GELU+Scatter custom_op WITH edge_mask!
    N, E, D_b = 45, 90, 64
    hs = torch.randn(N, D_b, dtype=torch.float64, requires_grad=True)
    ht = torch.randn(N, D_b, dtype=torch.float64, requires_grad=True)
    fe = torch.randn(E, D_b, dtype=torch.float64, requires_grad=True)
    si = torch.randint(0, N, (E,))
    ti = torch.randint(0, N, (E,))
    em = torch.arange(E) < 75
    torch.library.opcheck(tk6._op_bond_ggs_fwd, (hs.detach(), ht.detach(), fe.detach(), si, ti, em))
    hsr, htr, fer = [t.detach().clone().requires_grad_(True) for t in (hs, ht, fe)]
    act_r = F.gelu(hsr.index_select(0, si) + htr.index_select(0, ti) + fer) * em[:, None].double()
    agg_r = torch.zeros(N, D_b, dtype=torch.float64).index_add_(0, ti, act_r)
    wa = torch.randn_like(agg_r)
    (agg_r * wa).sum().backward()
    agg_6 = tk6.fused_bond_gather_gelu_scatter_v6(hs, ht, fe, si, ti, em)
    (agg_6 * wa).sum().backward()
    res["bond_ggs_custom_op"] = dict(
        opcheck="PASS",
        fwd_max=float((agg_r - agg_6).abs().max().item()),
        bwd_hs_rel=float((hsr.grad - hs.grad).norm().item() / hsr.grad.norm().item()),
        bwd_fe_rel=float((fer.grad - fe.grad).norm().item() / fer.grad.norm().item()),
    )

    # 4. Full 12-block `_block_v6` `torch.compile(backend="aot_eager", fullgraph=True)` forward + backward!
    import torch._dynamo as dynamo
    from molgap.gptrans import OGBGPTransTiny
    from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
    from molgap.gptrans_variants import normalized_pair_block

    torch.manual_seed(0)
    base = OGBGPTransTiny(node_channels=256, pair_channels=32, num_layers=12, num_heads=8)
    base.__class__ = BondLocalGPTrans
    base.blocks = nn.ModuleList(
        BondLocalBlock(normalized_pair_block(b, "pair_update_norm"), channels=256, pair_channels=32)
        for b in base.blocks
    )
    base.train()
    B2, W2, D2, P2 = 2, 11, 256, 32
    node_in = torch.randn(B2, W2, D2, requires_grad=True)
    pair_in = torch.randn(B2, W2, W2, P2, requires_grad=True)
    kv = torch.ones(B2, W2, dtype=torch.bool)
    kv[0, -2:] = False
    pa = ~kv[:, None, None, :]
    pp = ~kv[:, None, :, None]
    sf = torch.randint(0, B2 * W2, (28,))
    tf = torch.randint(0, B2 * W2, (28,))
    ef = torch.randint(0, B2 * W2 * W2, (28,))
    deg = torch.ones(B2 * W2)

    def full_12blk(n, p):
        for blk in base.blocks:
            n, p = fb6._block_v6(
                blk, n, p, pa, pp, kv, sf, tf, ef, deg,
                torch.float32, True, True, None, -1,
                use_triton_gpa=True, use_triton_bond=True,
            )
        return n, p

    exp = dynamo.explain(full_12blk)(node_in.detach(), pair_in.detach())
    assert exp.graph_count == 1 and exp.graph_break_count == 0, f"Unexpected breaks: {exp.break_reasons}"
    compiled_12 = torch.compile(full_12blk, backend="aot_eager", fullgraph=True)
    n_out, p_out = compiled_12(node_in, pair_in)
    loss = n_out.sum() + p_out.sum()
    loss.backward()
    assert node_in.grad is not None and torch.isfinite(node_in.grad).all()
    assert pair_in.grad is not None and torch.isfinite(pair_in.grad).all()
    # Second call verifies fresh dropout mask & zero recompilation with philox_seed=-1!
    n_out2, _ = compiled_12(node_in.detach(), pair_in.detach())
    dropout_varies = bool((n_out.detach() - n_out2).abs().max().item() > 1e-6)
    res["full_12blk_fullgraph_compile"] = dict(
        status="PASS",
        graph_count=int(exp.graph_count),
        graph_break_count=int(exp.graph_break_count),
        fwd_bwd_finite=True,
        dropout_varies_per_step=dropout_varies,
    )
    return res


def _grad_metrics(g_ref, g_new) -> dict:
    d = torch.cat([(a.double() - b.double()).reshape(-1) for a, b in zip(g_ref, g_new)])
    r = torch.cat([a.double().reshape(-1) for a in g_ref])
    return dict(
        rel_norm=round(float(d.norm() / r.norm().clamp_min(1e-30)), 6),
        max_abs=round(float(d.abs().max()), 6),
        cos=round(float(F.cosine_similarity((r + d)[None], r[None]).item()), 6),
    )


def _make_wide(D: int, P: int, H: int, device: torch.device):
    net = models.TGTNet("m2")
    base = OGBGPTransTiny(node_channels=D, pair_channels=P, num_layers=12, num_heads=H)
    base.__class__ = BondLocalGPTrans
    base.blocks = nn.ModuleList(
        BondLocalBlock(normalized_pair_block(b, "pair_update_norm"), channels=D, pair_channels=P)
        for b in base.blocks
    )
    net.backbone = base
    net.head = models.dist_head(P)
    net.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(models.DistanceInput(P))
    return net.to(device)


def run_gpu_bench() -> dict:
    device = torch.device("cuda")
    fast_backbone.supply_registered_seed()
    store = Packed325MStore(POLAR_STORE, device="cuda", max_rows=50_000, verify_sha=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")

    # 1. Real 500K weight parity: v6 zero-FP32-copy FP16 + FrozenM1UltraFP16 vs FP32 reference
    p_rows = order[25_000:25_128]
    sb_p = full_tgt.make_batch(store, p_rows, torch.arange(128, device=device), include_geometry=True)
    fb2.shortest_paths_u8(sb_p.execution_layout, 20)
    lay = sb_p.execution_layout
    mask_p = lay["mask"]
    sz_p, wd_p = mask_p.shape
    consts_p = fb2.pair_constants_cached(sz_p, wd_p, device)
    pmask_p = mask_p[consts_p["g"], consts_p["i"]] & mask_p[consts_p["g"], consts_p["j"]]
    sp_p = fb2.shortest_paths_u8(lay, 20).long()
    g_p, src_p, tgt_p = lay["edges"]
    _, bins_p = fb2.sync_free_true_bins(sidecar.dense_positions(sb_p), consts_p, sidecar.DELTA, sidecar.NBINS)

    m1_eval = bv4._load("m1", M1_500K_CKPT, device).eval().requires_grad_(False)
    m1_ultra_eval = fb6.FrozenM1UltraFP16(m1_eval)
    probs_ref32 = fb2.frozen_m1_probs_v2(m1_eval, sb_p, consts_p, precision_mode="fp32")
    probs_ultra = m1_ultra_eval.probs(sb_p, consts_p)

    def get_grads(use_v6: bool):
        net = bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).eval()
        if not use_v6:
            delta = fb2.sync_free_expected_rbf_delta_cl(net.dist_in, probs_ref32, pmask_p, sz_p, wd_p, consts_p).permute(0, 3, 1, 2).contiguous()
            gap, pair = net(sb_p, delta=delta)
            pair_cl = pair.permute(0, 2, 3, 1).contiguous()
        else:
            delta = fb2.sync_free_expected_rbf_delta_cl(net.dist_in, probs_ultra, pmask_p, sz_p, wd_p, consts_p, amp_dtype=torch.float16)
            gap, pair_cl = fb6.pair_core_v6(
                net.backbone, sb_p.x, sb_p.edge_attr, lay["flat_index"], mask_p, g_p, src_p, tgt_p, sp_p, delta, "fp16"
            )
        l1 = ((gap.view(-1) - (sb_p.y - 5.695) / 1.161).abs() * sb_p.valid_mol.float()).sum() / sb_p.valid_mol.float().sum().clamp_min(1)
        ce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(net, pair_cl, consts_p), bins_p, pmask_p, sb_p.valid_mol, consts_p["g"], sz_p)
        loss = l1 + 0.1 * ce
        loss.backward()
        return float(loss.item()), [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    l_ref, g_ref = get_grads(False)
    l_v6, g_v6 = get_grads(True)
    parity = dict(
        m1_ultra_prob_mae=round(float((probs_ultra - probs_ref32).abs().mean()), 7),
        v6_fp16_loss_abs=round(abs(l_ref - l_v6), 6),
        v6_fp16_grad=_grad_metrics(g_ref, g_v6),
    )

    # 2. Speed & VRAM benchmark on w=18 B=256 (RTX 5060: FrozenM1UltraFP16 + pair_core_v6 + CUDAGraph!)
    rows = order[40_000:40_256]
    sb = full_tgt.make_batch(store, rows, torch.arange(256, device=device), include_geometry=True)
    fb2.shortest_paths_u8(sb.execution_layout, 20)
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)

    m1 = bv4._load("m1", M1_500K_CKPT, device).train().requires_grad_(False)
    m1_v4 = bv4.FrozenM1PrepackedFP16(m1)
    m1_v6 = fb6.FrozenM1UltraFP16(m1)

    # Compare M1 forward alone: v4 vs v6
    for _ in range(5):
        m1_v4.probs(sb, consts, use_nchw_softmax=False)
        m1_v6.probs(sb, consts)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(25): m1_v4.probs(sb, consts, use_nchw_softmax=False)
    torch.cuda.synchronize(device)
    m1_v4_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    t0 = time.perf_counter()
    for _ in range(25): m1_v6.probs(sb, consts)
    torch.cuda.synchronize(device)
    m1_v6_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    # Compare full C1 CUDA Graph: v4 vs v6 (1-member, 3-member, wide models!)
    static_scale = torch.tensor(1024.0, device=device)
    inv_scale = torch.tensor(1.0 / 1024.0, device=device)

    def bench_cg(models_list, use_v6: bool):
        opts = [torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.0, fused=True, capturable=True) for m in models_list]
        ps_list = [tuple(m.parameters()) for m in models_list]

        def body():
            for opt in opts:
                opt.zero_grad(set_to_none=False)
            probs = m1_v6.probs(sb, consts) if use_v6 else m1_v4.probs(sb, consts, use_nchw_softmax=False)
            last_loss = None
            for c1, opt, params in zip(models_list, opts, ps_list):
                delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts, amp_dtype=torch.float16)
                if use_v6:
                    gap, pair_cl = fb6.pair_core_v6(
                        c1.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp16"
                    )
                else:
                    gap, pair_cl = fb2.pair_core_v2(
                        c1.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp16"
                    )
                valid_f = sb.valid_mol.float()
                l1 = ((gap.view(-1) - (sb.y - 5.695) / 1.161).abs() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
                ce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1, pair_cl, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
                loss = l1 + 0.1 * ce
                (loss * static_scale).backward()
                grads = [p.grad for p in params if p.grad is not None]
                torch._foreach_mul_(grads, inv_scale)
                torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
                opt.step()
                last_loss = loss.detach()
            return last_loss

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3): body()
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize(device)
        del warm; torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out = body()
        torch.cuda.synchronize(device)
        for _ in range(3): cg.replay()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(25): cg.replay()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 25.0
        res = dict(
            cg_ms=round(ms, 2),
            ms_per_member=round(ms / len(models_list), 2),
            speedup_vs_old_fp32=round(151.61 / (ms / len(models_list)), 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            finite=bool(torch.isfinite(out).item()),
        )
        del cg, opts
        gc.collect(); torch.cuda.empty_cache()
        return res

    speed = {}
    c1 = bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train()
    speed["v4_d256_1m_cg"] = bench_cg([c1], use_v6=False)
    speed["v6_d256_1m_cg"] = bench_cg([c1], use_v6=True)
    del c1; gc.collect(); torch.cuda.empty_cache()

    c1s = [bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train() for _ in range(3)]
    speed["v6_d256_3m_shared_cg"] = bench_cg(c1s, use_v6=True)
    del c1s; gc.collect(); torch.cuda.empty_cache()

    for label, builder in (
        ("v6_d256_ffn4x_cg", lambda: we5.expand_ffn_width(bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True), 4.0)),
        ("v6_d384_p32_cg", lambda: _make_wide(384, 32, 12, device)),
        ("v6_d384_p64_cg", lambda: _make_wide(384, 64, 12, device)),
        ("v6_d512_p32_cg", lambda: _make_wide(512, 32, 16, device)),
    ):
        net = builder().train()
        speed[label] = bench_cg([net], use_v6=True)
        del net; gc.collect(); torch.cuda.empty_cache()

    return dict(
        gpu=torch.cuda.get_device_name(0),
        parity=parity,
        m1_forward_ms=dict(v4_prepacked=round(m1_v4_ms, 2), v6_ultra_native_ln=round(m1_v6_ms, 2), speedup=round(m1_v4_ms / m1_v6_ms, 3)),
        cudagraph_speed=speed,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    out_dir = Path("D:/molgap-artifacts/speed-v2-20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_cpu_opchecks() if args.mode == "cpu" else run_gpu_bench()
    (out_dir / f"v6_{args.mode}_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
