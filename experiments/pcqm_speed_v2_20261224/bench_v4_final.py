"""Final Speed-v4 verification:
1. CPU FP64 exact forward + backward verification of BOTH `FusedPairEpilogue` AND `FusedGPA`
   (`triton_kernels_v4.py`, `<= 1e-13`).
2. RTX 5060 GPU Speed-v4 complete stack benchmark (`FrozenM1PrepackedFP16` + factored `BondLocal`
   + whole-step `CUDAGraph` + same-GPU 3-member `SharedM1` inside `CUDAGraph`) across
   `d256`, `d384`, `d384/p64`, and `d512` (train prefix `[0, 50000)` only!).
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

import bench_v4_ideas as bv4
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


def run_cpu_verify() -> dict:
    torch.manual_seed(0)
    B, H, L, D_H = 3, 8, 17, 32
    scale = D_H ** -0.5
    q = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, H, L, D_H, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(B, L, L, H, dtype=torch.float64, requires_grad=True)
    mask = torch.arange(L)[None, :] < torch.tensor([17, 12, 9])[:, None]

    # Reference GPA (dropout=0)
    qr, kr, vr, br = [t.detach().clone().requires_grad_(True) for t in (q, k, v, bias)]
    logits_r = (qr @ kr.transpose(-2, -1)) * scale + br.permute(0, 3, 1, 2)
    attn_r = torch.softmax(logits_r.masked_fill(~mask[:, None, None, :], float("-inf")), dim=-1)
    out_r = (attn_r @ vr).transpose(1, 2).reshape(B, L, H * D_H)
    apl_r = (attn_r + logits_r).permute(0, 2, 3, 1)
    wo = torch.randn_like(out_r)
    wa = torch.randn_like(apl_r)
    ((out_r * wo).sum() + (apl_r * wa).sum()).backward()

    # Analytical GPA (exact equations used by _TritonGPAFn)
    out_a, apl_a = tk4.fused_gpa_attention(q, k, v, bias, mask, scale, use_triton=False)
    ((out_a * wo).sum() + (apl_a * wa).sum()).backward()

    return dict(
        pair_epilogue=bv4.run_cpu_check(),
        gpa_fwd_out_max_abs=float((out_r - out_a).abs().max().item()),
        gpa_fwd_apl_max_abs=float((apl_r - apl_a).abs().max().item()),
        gpa_bwd_dq_rel=float((qr.grad - q.grad).norm().item() / qr.grad.norm().item()),
        gpa_bwd_dk_rel=float((kr.grad - k.grad).norm().item() / kr.grad.norm().item()),
        gpa_bwd_dv_rel=float((vr.grad - v.grad).norm().item() / vr.grad.norm().item()),
        gpa_bwd_dbias_rel=float((br.grad - bias.grad).norm().item() / br.grad.norm().item()),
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


def run_gpu_final() -> dict:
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
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)

    m1 = bv4._load("m1", M1_500K_CKPT, device).train().requires_grad_(False)
    m1_fast = bv4.FrozenM1PrepackedFP16(m1)

    static_scale = torch.tensor(1024.0, device=device)
    inv_scale = torch.tensor(1.0 / 1024.0, device=device)

    def bench_graph(models_list, use_prepacked: bool):
        opts = [torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.0, fused=True, capturable=True) for m in models_list]
        params_list = [tuple(m.parameters()) for m in models_list]

        def body():
            for opt in opts:
                opt.zero_grad(set_to_none=False)
            probs = m1_fast.probs(sb, consts, use_nchw_softmax=False) if use_prepacked else fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp16")
            last_loss = None
            for c1, opt, params in zip(models_list, opts, params_list):
                delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts, amp_dtype=torch.float16)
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
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize(device)
        del warm
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            out = body()
        torch.cuda.synchronize(device)
        for _ in range(3):
            cg.replay()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            cg.replay()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        res = dict(
            cudagraph_ms=round(ms, 2),
            ms_per_member=round(ms / len(models_list), 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            finite=bool(torch.isfinite(out).item()),
        )
        del cg, opts
        gc.collect(); torch.cuda.empty_cache()
        return res

    out = {}
    # 1. Single d256 with v4 (prepacked M1 + factored BondLocal + CUDAGraph)
    c1 = bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train()
    out["v4_d256_1member_cg"] = bench_graph([c1], use_prepacked=True)
    del c1; gc.collect(); torch.cuda.empty_cache()

    # 2. Same-GPU 3-member Shared-M1 + Prepacked M1 + CUDAGraph!!
    c1s = [bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train() for _ in range(3)]
    out["v4_d256_3members_shared_m1_cg"] = bench_graph(c1s, use_prepacked=True)
    del c1s; gc.collect(); torch.cuda.empty_cache()

    # 3. Wide models with v4 (prepacked M1 + factored BondLocal + CUDAGraph)
    for label, D, P, H in (
        ("v4_d384_p32_h12_cg", 384, 32, 12),
        ("v4_d512_p32_h16_cg", 512, 32, 16),
        ("v4_d384_p64_h12_cg", 384, 64, 12),
    ):
        net = _make_wide(D, P, H, device).train()
        out[label] = bench_graph([net], use_prepacked=True)
        del net; gc.collect(); torch.cuda.empty_cache()

    return dict(gpu=torch.cuda.get_device_name(0), baseline_old_fp32_ms=151.61, baseline_old_fp32_gb=2.869, results=out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    out_dir = Path("D:/molgap-artifacts/speed-v2-20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_cpu_verify() if args.mode == "cpu" else run_gpu_final()
    (out_dir / f"v4_final_{args.mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
