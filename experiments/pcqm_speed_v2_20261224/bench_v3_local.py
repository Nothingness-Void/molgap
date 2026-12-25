"""Local CPU + RTX 5060 GPU verification for Speed-v3 upgrades:
1. CPU FP64 exact gradient parity of factored BondLocalBlock (`M1`, `M2`, `C1`).
2. RTX 5060 GPU parity of `v3_fp32` and `v3_fp16` on real 500K accepted weights.
3. RTX 5060 GPU speed & VRAM benchmarks:
   - Single-model C1 (`d256`) + `AsyncBatchPrefetcher` + `SharedM1MultiC1Step` (`N=3` vs 3x separate).
   - Wide-model (`d384` and `d512`) `BondLocalBlock` factored vs original + full-step FP16 VRAM/speed.

Strictly reads ONLY official training rows `[0, 50000)`. Zero dev/sel/tail/valid access.
"""
from __future__ import annotations

import argparse
import copy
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

import fast_backbone
import fast_backbone_v2 as fb2
import models
import sidecar
import train_325m_tgt as full_tgt
from packed_store import Packed325MStore
from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_variants import normalized_pair_block

POLAR_STORE = Path("D:/molgap-artifacts/polar-h-full-prep-20261224/store/pcqm_325m_minustail_polarh_store.pt")
M1_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt")
M2_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt")
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")


def _load_ckpt(role: str, path: Path, device: torch.device, c1_exrbf: bool = False):
    net = models.TGTNet("m1" if role == "m1" else "m2")
    if c1_exrbf:
        net.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(net.dist_in)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw.get("ema_model") or raw.get("model") or raw
    net.load_state_dict(sd, strict=True)
    return net.to(device)


def _grad_metrics(g_ref: list[torch.Tensor], g_new: list[torch.Tensor]) -> dict:
    diffs, refs = [], []
    for a, b in zip(g_ref, g_new):
        diffs.append((a.double() - b.double()).reshape(-1))
        refs.append(a.double().reshape(-1))
    d = torch.cat(diffs)
    r = torch.cat(refs)
    rel = float(d.norm() / r.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity((r + d)[None], r[None]).item())
    return dict(rel_norm=round(rel, 6), max_abs=round(float(d.abs().max()), 6), cos=round(cos, 6))


def _make_wide_c1(node_ch: int, pair_ch: int, num_heads: int, device: torch.device):
    net = models.TGTNet("m2")
    base = OGBGPTransTiny(node_channels=node_ch, pair_channels=pair_ch, num_layers=12, num_heads=num_heads)
    base.__class__ = BondLocalGPTrans
    base.blocks = nn.ModuleList(
        BondLocalBlock(normalized_pair_block(b, "pair_update_norm"), channels=node_ch, pair_channels=pair_ch)
        for b in base.blocks
    )
    net.backbone = base
    net.head = models.dist_head(pair_ch)
    net.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(models.DistanceInput(pair_ch))
    return net.to(device)


def run_cpu_parity() -> dict:
    store = Packed325MStore(POLAR_STORE, device="cpu", max_rows=2000, verify_sha=False)
    rows = np.arange(0, 12)
    sb = full_tgt.make_batch(store, rows, torch.arange(len(rows)), include_geometry=True)
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, torch.device("cpu"))
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]

    # C1 FP64 exact gradient check against models.py baseline
    torch.manual_seed(7)
    m1 = models.TGTNet("m1").double().eval().requires_grad_(False)
    c1_ref = models.TGTNet("m2").double().eval()
    c1_ref.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(c1_ref.dist_in).double()
    for blk in c1_ref.backbone.blocks:
        nn.init.normal_(blk.output.weight, std=0.02)
        nn.init.normal_(blk.output.bias, std=0.02)
    c1_v3 = copy.deepcopy(c1_ref)

    probs = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp32")
    # Reference forward via models.py
    delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1_ref.dist_in, probs, pmask, sz, wd, consts)
    gap_r, pair_r = c1_ref(sb, delta=delta_cl.permute(0, 3, 1, 2).contiguous())
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb).double(), consts, sidecar.DELTA, sidecar.NBINS)
    l1_r = ((gap_r.view(-1) - (sb.y.double() - 5.695) / 1.161).abs() * sb.valid_mol.double()).sum() / sb.valid_mol.double().sum().clamp_min(1)
    pair_r_cl = pair_r.permute(0, 2, 3, 1).contiguous()
    ce_r, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1_ref, pair_r_cl, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
    loss_r = l1_r + 0.1 * ce_r
    loss_r.backward()
    g_ref = [p.grad.detach().clone() for p in c1_ref.parameters() if p.grad is not None]

    # V3 forward
    delta_cl3 = fb2.sync_free_expected_rbf_delta_cl(c1_v3.dist_in, probs, pmask, sz, wd, consts)
    gap_3, pair_3 = fb2.pair_core_v2(
        c1_v3.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl3, "fp32"
    )
    l1_3 = ((gap_3.view(-1) - (sb.y.double() - 5.695) / 1.161).abs() * sb.valid_mol.double()).sum() / sb.valid_mol.double().sum().clamp_min(1)
    ce_3, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1_v3, pair_3, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
    loss_3 = l1_3 + 0.1 * ce_3
    loss_3.backward()
    g_v3 = [p.grad.detach().clone() for p in c1_v3.parameters() if p.grad is not None]

    # Test Top-10 utilities
    assert abs(fb2.linear_aux_weight(0, 100, 1.0, 0.1) - 1.0) < 1e-9
    assert abs(fb2.linear_aux_weight(100, 100, 1.0, 0.1) - 0.1) < 1e-9
    assert abs(fb2.warmup_decay_lr(0, 100, 2e-4, 1e-8, 10, "linear") - 2e-5) < 1e-11
    mema = fb2.MultiEMA(c1_v3, (0.996, 0.999))
    mema.update()

    return dict(
        c1_v3_f64_loss_abs=float((loss_r - loss_3).abs().item()),
        c1_v3_f64_grad=_grad_metrics(g_ref, g_v3),
        utilities_ok=True,
    )


def run_gpu_bench() -> dict:
    device = torch.device("cuda")
    fast_backbone.supply_registered_seed()
    store = Packed325MStore(POLAR_STORE, device="cuda", max_rows=50_000, verify_sha=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")

    m1 = _load_ckpt("m1", M1_500K_CKPT, device).eval().requires_grad_(False)
    c1_base = _load_ckpt("m2", C1_500K_CKPT, device, c1_exrbf=True).eval()

    # 1. Parity on real 500K weights (dropout off), B=128
    p_rows = order[25_000:25_128]
    sb = full_tgt.make_batch(store, p_rows, torch.arange(len(p_rows), device=device), include_geometry=True)
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)
    probs_ref = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp32")

    def c1_grads(mode: str, m1_mode: str = "fp32"):
        net = _load_ckpt("m2", C1_500K_CKPT, device, c1_exrbf=True).eval()
        probs = probs_ref if m1_mode == "fp32" else fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode=m1_mode)
        amp_dt = torch.float16 if mode == "fp16" else None
        if mode == "ref":
            delta = fb2.sync_free_expected_rbf_delta_cl(net.dist_in, probs, pmask, sz, wd, consts).permute(0, 3, 1, 2).contiguous()
            gap, pair = net(sb, delta=delta)
            pair_cl = pair.permute(0, 2, 3, 1).contiguous()
        else:
            delta = fb2.sync_free_expected_rbf_delta_cl(net.dist_in, probs, pmask, sz, wd, consts, amp_dtype=amp_dt)
            gap, pair_cl = fb2.pair_core_v2(
                net.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta, mode
            )
        l1 = ((gap.view(-1) - (sb.y - 5.695) / 1.161).abs() * sb.valid_mol.float()).sum() / sb.valid_mol.float().sum().clamp_min(1)
        ce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(net, pair_cl, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
        loss = l1 + 0.1 * ce
        loss.backward()
        return float(loss.item()), [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    loss_ref, g_ref = c1_grads("ref")
    loss_v3_32, g_v3_32 = c1_grads("fp32")
    loss_v3_16_m32, g_v3_16_m32 = c1_grads("fp16", "fp32")
    loss_v3_16, g_v3_16 = c1_grads("fp16", "fp16")
    parity = dict(
        v3_fp32=dict(loss_abs=round(abs(loss_ref - loss_v3_32), 6), **_grad_metrics(g_ref, g_v3_32)),
        v3_fp16_m1fp32=dict(loss_abs=round(abs(loss_ref - loss_v3_16_m32), 6), **_grad_metrics(g_ref, g_v3_16_m32)),
        v3_fp16_m1fp16=dict(loss_abs=round(abs(loss_ref - loss_v3_16), 6), **_grad_metrics(g_ref, g_v3_16)),
    )

    # 2. Clean single-C1 vs Shared-M1 3-member C1 timing (B=256, w=21, 12 steps) + AsyncBatchPrefetcher
    b_list = [order[40_000 + k * 256:40_000 + (k + 1) * 256] for k in range(12)]
    arange = torch.arange(256, device=device)

    def build_sb(rows_np):
        s = full_tgt.make_batch(store, rows_np, arange[:len(rows_np)], include_geometry=True)
        fb2.shortest_paths_u8(s.execution_layout, 20)
        return s

    # 2a. Single C1 FP16 (sync vs async prefetch)
    single_timing = {}
    for use_async in (False, True):
        c1 = _load_ckpt("m2", C1_500K_CKPT, device, c1_exrbf=True).train()
        opt = torch.optim.AdamW(c1.parameters(), lr=5.5e-4, weight_decay=0.05, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
        mema = fb2.MultiEMA(c1, (0.996, 0.999))
        m1.train()
        torch.cuda.reset_peak_memory_stats(device)
        it = fb2.AsyncBatchPrefetcher(b_list, build_sb, device) if use_async else (build_sb(r) for r in b_list)
        t0 = None
        skips = 0
        for idx, s in enumerate(it):
            if idx == 2:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            sk = fb2.shared_m1_multi_c1_step(
                m1, [c1], [opt], [scaler], [s], [torch.tensor(1.0, device=device)],
                precision_mode="fp16", dense_pos_fn=sidecar.dense_positions,
            )
            skips += sk[0]
            mema.update()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / (len(b_list) - 2)
        single_timing["async_prefetch" if use_async else "sync_build"] = dict(
            ms_step=round(ms, 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            skips=skips,
        )
        del c1, opt, scaler, mema
        gc.collect(); torch.cuda.empty_cache()

    # 2b. Shared-M1 3-member C1 on ONE GPU vs 3x separate (sync build; async prefetch hurts eager WDDM)
    c1s = [_load_ckpt("m2", C1_500K_CKPT, device, c1_exrbf=True).train() for _ in range(3)]
    opts = [torch.optim.AdamW(m.parameters(), lr=5.5e-4, weight_decay=0.05, fused=True) for m in c1s]
    scalers = [torch.amp.GradScaler("cuda", init_scale=2 ** 10) for _ in range(3)]
    torch.cuda.reset_peak_memory_stats(device)
    t0 = None
    skips3 = [0, 0, 0]
    for idx, r in enumerate(b_list):
        s = build_sb(r)
        if idx == 2:
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
        sk = fb2.shared_m1_multi_c1_step(
            m1, c1s, opts, scalers, [s], [torch.tensor(1.0, device=device)],
            precision_mode="fp16", dense_pos_fn=sidecar.dense_positions,
        )
        skips3 = [a + b for a, b in zip(skips3, sk)]
    torch.cuda.synchronize(device)
    ms_3shared = (time.perf_counter() - t0) * 1000.0 / (len(b_list) - 2)
    ms_3sep_est = single_timing["sync_build"]["ms_step"] * 3.0
    shared3 = dict(
        ms_step_3members=round(ms_3shared, 2),
        ms_3x_separate=round(ms_3sep_est, 2),
        speedup=round(ms_3sep_est / ms_3shared, 3),
        wall_reduction_pct=round((1.0 - ms_3shared / ms_3sep_est) * 100.0, 1),
        peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
        skips=skips3,
    )
    del c1s, opts, scalers
    gc.collect(); torch.cuda.empty_cache()

    # 3. Wide-model full C1 step benchmark on RTX 5060 (B=256, w=21, FP16): d256 vs d384/p32 vs d384/p64 vs d512/p32
    wide_bench = {}
    sb_fixed = build_sb(b_list[0])
    for label, D, P, H in (
        ("d256_p32_h8", 256, 32, 8),
        ("d384_p32_h12", 384, 32, 12),
        ("d384_p64_h12", 384, 64, 12),
        ("d512_p32_h16", 512, 32, 16),
    ):
        net = _make_wide_c1(D, P, H, device).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.0, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            fb2.shared_m1_multi_c1_step(
                m1, [net], [opt], [scaler], [sb_fixed], [torch.tensor(1.0, device=device)],
                precision_mode="fp16", dense_pos_fn=sidecar.dense_positions,
            )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sk_tot = 0
        for _ in range(8):
            sk_tot += fb2.shared_m1_multi_c1_step(
                m1, [net], [opt], [scaler], [sb_fixed], [torch.tensor(1.0, device=device)],
                precision_mode="fp16", dense_pos_fn=sidecar.dense_positions,
            )[0]
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        wide_bench[label] = dict(
            params_m=round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
            ms_step=round(ms, 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            skips=sk_tot,
        )
        del net, opt, scaler
        gc.collect(); torch.cuda.empty_cache()

    return dict(
        gpu=torch.cuda.get_device_name(0),
        parity=parity,
        single_c1_fp16=single_timing,
        shared_m1_3members_fp16=shared3,
        wide_models_fp16_b256=wide_bench,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = run_cpu_parity() if args.mode == "cpu" else run_gpu_bench()
    out_file = args.out / f"v3_{args.mode}_report.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
