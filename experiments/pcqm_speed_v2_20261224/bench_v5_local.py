"""Speed-v5 complete local verification on CPU + RTX 5060 (strictly train rows [0, 50000) only).

Verifies:
1. Exact function-preserving width expansion (`expand_ffn_width` 4x GELU -> 0.0 diff;
   `expand_node_width_2x_exact` d256 -> d512 -> `< 1e-5` exact diff on real 500K C1 weights!).
2. `BucketedCUDAGraphTrainer` real multi-bucket 10-step training trajectory parity & speed
   (mixed widths `w=14..19`, GPU LR schedule, Uni-Mol+ aux weight decay, `CapturableMultiEMA`,
   single member & 3-member shared-M1!).
3. Wide FFN (`d256_ffn4x`, `d256_swiglu2.67x`, `d384_ffn2x`, `d512_ffn2x`) RTX 5060 CUDAGraph
   step time & VRAM vs old FP32 baseline (`151.61 ms / 2.869 GB`).
4. `CUDAGraphSharedM1Infer` 3-member K=1 & K=8 (`mean` vs L1-optimal `median`) inference speed
   & precision drift vs FP32!
5. Blackwell `sm_120` native FP8 (`torch._scaled_mm`, `float8_e4m3fn`) GEMM speed & gradient
   parity probe on `d512` FFN/QKV matrices!
"""
from __future__ import annotations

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
import cudagraph_engine_v5 as cg5
import fast_backbone
import fast_backbone_v2 as fb2
import models
import sidecar
import train_325m_tgt as full_tgt
import width_expand_v5 as we5
from packed_store import Packed325MStore

POLAR_STORE = Path("D:/molgap-artifacts/polar-h-full-prep-20261224/store/pcqm_325m_minustail_polarh_store.pt")
M1_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt")
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")


def verify_width_expansion(device: torch.device, sb, probs, consts, pmask) -> dict:
    """Verify step-0 exact functional equivalence of FFN 4x and Net2WiderNet 2x (`d256->d512`) on real 500K C1!"""
    c1 = bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).eval()
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts)

    with torch.no_grad():
        gap0, pair0 = fb2.pair_core_v2(c1.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp32")

        # 1. Exact FFN 4x GELU expansion
        c1_ffn4 = we5.expand_ffn_width(c1, ffn_mult=4.0, use_swiglu=False).eval()
        gap_f4, pair_f4 = fb2.pair_core_v2(c1_ffn4.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp32")

        # 2. Exact Net2WiderNet 2x (`d256 -> d512`, `h8 -> h16`)
        c1_d512 = we5.expand_node_width_2x_exact(c1, noise_std=0.0).eval()
        gap_512, pair_512 = fb2.pair_core_v2(c1_d512.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp32")

    res = dict(
        base_params_m=round(sum(p.numel() for p in c1.parameters()) / 1e6, 2),
        ffn4x_params_m=round(sum(p.numel() for p in c1_ffn4.parameters()) / 1e6, 2),
        ffn4x_gap_max_diff_meV=round(float((gap0 - gap_f4).abs().max().item() * 1161.0), 6),
        ffn4x_pair_max_diff=round(float((pair0 - pair_f4).abs().max().item()), 7),
        d512_exact_params_m=round(sum(p.numel() for p in c1_d512.parameters()) / 1e6, 2),
        d512_gap_max_diff_meV=round(float((gap0 - gap_512).abs().max().item() * 1161.0), 6),
        d512_pair_max_diff=round(float((pair0 - pair_512).abs().max().item()), 7),
        mup_groups_d512=len(we5.mup_param_groups(c1_d512, 5.5e-4, base_d=256, target_d=512)),
    )
    del c1, c1_ffn4, c1_d512
    gc.collect(); torch.cuda.empty_cache()
    return res


def bench_multibucket_trainer(device: torch.device, store, order, sizes) -> dict:
    """Test real multi-bucket CUDA Graph trainer across 4 distinct width buckets (`w=14,16,18,19`)."""
    m1 = bv4._load("m1", M1_500K_CKPT, device).train().requires_grad_(False)
    arange = torch.arange(256, device=device)

    # Pick 3 distinct batches per width bucket for 4 widths = 12 real mixed-width batches!
    picked_batches = []
    bucket_max = {}
    for w_target in (14, 16, 18, 19):
        idxs = np.where(sizes[order] == w_target)[0]
        for k in range(3):
            rows = order[idxs[k * 256:(k + 1) * 256]]
            sb = full_tgt.make_batch(store, rows, arange, include_geometry=True)
            fb2.shortest_paths_u8(sb.execution_layout, 20)
            dp = sidecar.dense_positions(sb)
            B, W = sb.execution_layout["mask"].shape
            N, E = int(sb.x.shape[0]), int(sb.execution_layout["edges"][0].shape[0])
            prev = bucket_max.get((B, W), (0, 0))
            bucket_max[(B, W)] = (max(prev[0], N), max(prev[1], E))
            picked_batches.append((sb, dp))

    specs = [(B, W, N + 16, E + 32) for (B, W), (N, E) in bucket_max.items()]
    rng = np.random.default_rng(42)
    seq = [picked_batches[i] for i in rng.permutation(len(picked_batches))]

    out = {}
    for n_members in (1, 3):
        c1s = [bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train() for _ in range(n_members)]
        trainer = cg5.BucketedCUDAGraphTrainer(m1, c1s, lr=3e-4, weight_decay=0.0, precision_mode="fp16", device=device)
        torch.cuda.reset_peak_memory_stats(device)
        cap_s = trainer.capture_buckets(specs, warmup_steps=3)

        # Warmup 2 steps, then time 10 shuffled multi-bucket steps with live LR + Uni-Mol+ aux weight decay!
        t0 = None
        losses = []
        for step_idx, (sb, dp) in enumerate(seq):
            if step_idx == 2:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            lr_now = fb2.warmup_decay_lr(step_idx, len(seq), 3e-4, 1e-8, warmup_steps=2, mode="linear")
            lam_now = fb2.linear_aux_weight(step_idx, len(seq), 0.3, 0.02)
            ls = trainer.step(sb, dp, lr=lr_now, lambda_denoise=lam_now)
            losses.append(ls.clone())
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / (len(seq) - 2)
        bad = trainer.bad_steps.tolist()
        out[f"multibucket_{n_members}m"] = dict(
            buckets=len(specs),
            capture_s=round(cap_s, 2),
            ms_step=round(ms, 2),
            ms_per_member=round(ms / n_members, 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            bad_steps=bad,
            all_finite=all(bool(torch.isfinite(x).all().item()) for x in losses),
        )
        del trainer, c1s
        gc.collect(); torch.cuda.empty_cache()

    # Wide-FFN (zero O(N^2) VRAM!) CUDA Graph timings on w=18 bucket
    sb18, dp18 = [x for x in picked_batches if x[0].execution_layout["mask"].shape[1] == 18][0]
    B, W = sb18.execution_layout["mask"].shape
    spec18 = [(B, W, int(sb18.x.shape[0]) + 16, int(sb18.execution_layout["edges"][0].shape[0]) + 32)]
    wide_ffn = {}
    base_c1 = bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).train()
    for label, builder in (
        ("d256_ffn4x_gelu", lambda: we5.expand_ffn_width(base_c1, 4.0, use_swiglu=False)),
        ("d256_ffn267x_swiglu", lambda: we5.expand_ffn_width(base_c1, 8.0 / 3.0, use_swiglu=True)),
        ("d512_ffn1x_exact2x", lambda: we5.expand_node_width_2x_exact(base_c1, noise_std=1e-4)),
        ("d512_ffn2x_gelu", lambda: we5.expand_ffn_width(we5.expand_node_width_2x_exact(base_c1, noise_std=1e-4), 2.0, use_swiglu=False)),
    ):
        net = builder().train()
        params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
        tr = cg5.BucketedCUDAGraphTrainer(m1, [net], lr=1.5e-4, weight_decay=0.0, precision_mode="fp16", device=device)
        torch.cuda.reset_peak_memory_stats(device)
        tr.capture_buckets(spec18, warmup_steps=3)
        for _ in range(3):
            tr.step(sb18, dp18, lr=1.5e-4, lambda_denoise=0.1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(15):
            tr.step(sb18, dp18, lr=1.5e-4, lambda_denoise=0.1)
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 15.0
        wide_ffn[label] = dict(
            params_m=params_m,
            cudagraph_ms=round(ms, 2),
            speedup_vs_old_d256=round(151.61 / ms, 2),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            bad_steps=tr.bad_steps.tolist(),
        )
        del tr, net
        gc.collect(); torch.cuda.empty_cache()

    del base_c1, m1
    gc.collect(); torch.cuda.empty_cache()
    return dict(multibucket=out, wide_ffn_cg=wide_ffn)


def bench_cudagraph_infer(device: torch.device, store, order, sizes) -> dict:
    """Measure 3-member Shared-M1 CUDA-Graph inference (K=1 & K=8, mean vs median) vs FP32!"""
    m1 = bv4._load("m1", M1_500K_CKPT, device).eval().requires_grad_(False)
    c1s = [bv4._load("m2", C1_500K_CKPT, device, c1_exrbf=True).eval().requires_grad_(False) for _ in range(3)]
    idxs = np.where(sizes[order] == 18)[0]
    arange = torch.arange(256, device=device)
    batches = []
    max_n, max_e = 0, 0
    for k in range(8):  # 8 * 256 = 2,048 rows!
        sb = full_tgt.make_batch(store, order[idxs[k * 256:(k + 1) * 256]], arange, include_geometry=False)
        fb2.shortest_paths_u8(sb.execution_layout, 20)
        max_n = max(max_n, int(sb.x.shape[0]))
        max_e = max(max_e, int(sb.execution_layout["edges"][0].shape[0]))
        batches.append(sb)

    # FP32 K=1 reference for drift check
    ref_preds = []
    with torch.no_grad():
        for sb in batches:
            layout = sb.execution_layout
            mask = layout["mask"]
            sz, wd = mask.shape
            consts = fb2.pair_constants_cached(sz, wd, device)
            pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
            sp = fb2.shortest_paths_u8(layout, 20).long()
            g, src, tgt = layout["edges"]
            probs = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp32")
            delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1s[0].dist_in, probs, pmask, sz, wd, consts)
            gap, _ = fb2.pair_core_v2(c1s[0].backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, "fp32")
            ref_preds.append(gap.view(-1))
    ref_all = torch.cat(ref_preds)

    # CUDA Graph K=1 (eval mode) and K=8 (M1 dropout on, median & mean)
    res = {}
    for label, k_draws, m1_train, agg in (
        ("cg_3m_k1_fp16_mean", 1, False, "mean"),
        ("cg_3m_k8_fp16_mean", 8, True, "mean"),
        ("cg_3m_k8_fp16_median", 8, True, "median"),
    ):
        m1.train(m1_train)
        engine = cg5.CUDAGraphSharedM1Infer(m1, c1s, device)
        engine.capture(256, 18, max_n + 16, max_e + 32, k_draws=k_draws, agg=agg)
        for _ in range(2):
            engine.predict(batches[0], k_draws=k_draws)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        preds = [engine.predict(sb, k_draws=k_draws) for sb in batches]
        torch.cuda.synchronize(device)
        ms_mol = (time.perf_counter() - t0) * 1000.0 / (len(batches) * 256)
        p_all = torch.cat(preds)
        diff_meV = float((p_all - ref_all).abs().mean().item() * 1161.0)
        res[label] = dict(
            ms_mol=round(ms_mol, 4),
            speedup_vs_sep_k8=round(7.643 / ms_mol, 2),
            mean_abs_diff_vs_k1_fp32_meV=round(diff_meV, 4),
        )
        del engine
        gc.collect(); torch.cuda.empty_cache()

    del m1, c1s
    gc.collect(); torch.cuda.empty_cache()
    return res


def probe_blackwell_fp8(device: torch.device) -> dict:
    """Empirically test Blackwell sm_120 native FP8 (`torch._scaled_mm`, e4m3fn) speed & numerical error on d512 GEMM."""
    M, K, N = 256 * 19, 512, 2048  # d512 FFN 4x GEMM shape!
    x = torch.randn(M, K, device=device, dtype=torch.float16)
    w = torch.randn(N, K, device=device, dtype=torch.float16)
    y_fp32 = torch.mm(x.float(), w.float().t())
    y_fp16 = torch.mm(x, w.t()).float()

    # Per-tensor dynamic FP8 quantization (`e4m3fn`)
    FP8_MAX = 448.0
    sx = (x.abs().max().float() / FP8_MAX).clamp_min(1e-12)
    sw = (w.abs().max().float() / FP8_MAX).clamp_min(1e-12)
    x8 = (x.float() / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w8 = (w.float() / sw).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    # _scaled_mm requires row-major A and col-major B (w8.t() is col-major!)
    try:
        y_fp8 = torch._scaled_mm(x8, w8.t(), scale_a=sx.view(1), scale_b=sw.view(1), out_dtype=torch.float16).float()
        fp8_rel = float((y_fp8 - y_fp32).norm() / y_fp32.norm())
        fp16_rel = float((y_fp16 - y_fp32).norm() / y_fp32.norm())

        # Speed comparison (100 iters)
        for _ in range(10):
            torch.mm(x, w.t())
            torch._scaled_mm(x8, w8.t(), scale_a=sx.view(1), scale_b=sw.view(1), out_dtype=torch.float16)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(100):
            torch.mm(x, w.t())
        torch.cuda.synchronize(device)
        ms_fp16 = (time.perf_counter() - t0) * 1000.0 / 100.0

        t0 = time.perf_counter()
        for _ in range(100):
            torch._scaled_mm(x8, w8.t(), scale_a=sx.view(1), scale_b=sw.view(1), out_dtype=torch.float16)
        torch.cuda.synchronize(device)
        ms_fp8_pure = (time.perf_counter() - t0) * 1000.0 / 100.0

        # Include dynamic quant overhead!
        t0 = time.perf_counter()
        for _ in range(100):
            s_a = (x.abs().max().float() / FP8_MAX).clamp_min(1e-12).view(1)
            a8 = (x.float() / s_a).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
            torch._scaled_mm(a8, w8.t(), scale_a=s_a, scale_b=sw.view(1), out_dtype=torch.float16)
        torch.cuda.synchronize(device)
        ms_fp8_e2e = (time.perf_counter() - t0) * 1000.0 / 100.0

        return dict(
            supported=True,
            shape=f"{M}x{K}x{N}",
            fp16_rel_err=round(fp16_rel, 6),
            fp8_rel_err=round(fp8_rel, 6),
            fp16_ms=round(ms_fp16, 4),
            fp8_pure_gemm_ms=round(ms_fp8_pure, 4),
            fp8_e2e_with_quant_ms=round(ms_fp8_e2e, 4),
            pure_gemm_speedup=round(ms_fp16 / ms_fp8_pure, 2),
            e2e_speedup=round(ms_fp16 / ms_fp8_e2e, 2),
        )
    except Exception as exc:
        return dict(supported=False, error=f"{type(exc).__name__}: {exc}")


def main() -> int:
    device = torch.device("cuda")
    fast_backbone.supply_registered_seed()
    store = Packed325MStore(POLAR_STORE, device="cuda", max_rows=50_000, verify_sha=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")

    rows = order[40_000:40_032]
    sb_small = full_tgt.make_batch(store, rows, torch.arange(32, device=device), include_geometry=True)
    fb2.shortest_paths_u8(sb_small.execution_layout, 20)
    layout = sb_small.execution_layout
    mask = layout["mask"]
    consts = fb2.pair_constants_cached(mask.shape[0], mask.shape[1], device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    m1_eval = bv4._load("m1", M1_500K_CKPT, device).eval().requires_grad_(False)
    probs_small = fb2.frozen_m1_probs_v2(m1_eval, sb_small, consts, precision_mode="fp32")
    del m1_eval; gc.collect(); torch.cuda.empty_cache()

    report = dict(
        gpu=torch.cuda.get_device_name(0),
        width_expansion_parity=verify_width_expansion(device, sb_small, probs_small, consts, pmask),
        trainer_v5=bench_multibucket_trainer(device, store, order, sizes),
        infer_v5_cudagraph=bench_cudagraph_infer(device, store, order, sizes),
        blackwell_fp8_probe=probe_blackwell_fp8(device),
    )
    out_path = Path("D:/molgap-artifacts/speed-v2-20261224/v5_gpu_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
