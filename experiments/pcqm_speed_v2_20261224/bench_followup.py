"""Focused GPU follow-up: bf16_fp32res parity, C1 fp16 + frozen-M1 fp16 speed, and FP16 inference drift."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import bench_local as bl
import fast_backbone_v2 as fb2
import fast_polar_infer as fpi
import train_325m_tgt as full_tgt


def main() -> int:
    device = torch.device("cuda")
    store = bl.load_polar_store_prefix("cuda", max_rows=16_000)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    idx_w20 = np.where((sizes >= 17) & (sizes <= 21))[0][:256]
    rows_256 = np.sort(idx_w20)
    bl.assert_train_only(rows_256)

    m1, m2, c1 = bl.build_models(device, load_500k=True)
    m1.requires_grad_(False)

    # 1. Parity of bf16_fp32res vs fp16_trueres vs fp32 (no weight mutation!)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arange64 = torch.arange(64, device=device)
    rows64 = rows_256[:64]
    batch64 = full_tgt.make_batch(store, rows64, arange64, include_geometry=True)
    parity = {}
    for stage, net in (("m1", m1), ("m2", m2), ("c1", c1)):
        if stage == "m1":
            m1.requires_grad_(True)
        net.eval()
        m1.eval()
        net.zero_grad(set_to_none=True)
        loss_ref = bl._run_stage_step_orig(stage, net, m1, batch64)
        loss_ref.backward()
        g_ref = bl.grad_vector(net)
        sp = {}
        for mode in ("bf16_fp32res", "fp16"):
            net.zero_grad(set_to_none=True)
            b = full_tgt.make_batch(store, rows64, arange64, include_geometry=True)
            m1m = mode if stage == "c1" else "fp32"
            loss_c = bl._run_stage_step_v2(stage, net, m1, b, mode, m1_precision=m1m)
            if mode == "fp16":
                sc = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
                sc.scale(loss_c).backward()
                sc.unscale_(torch.optim.SGD(net.parameters(), lr=1e-3))
            else:
                loss_c.backward()
            g_c = bl.grad_vector(net)
            sp[mode] = dict(
                loss_abs=round(abs(loss_c.item() - loss_ref.item()), 6),
                finite=bool(torch.isfinite(g_c).all().item()),
                **{k: round(v, 6) for k, v in bl.grad_metrics(g_ref, g_c).items()},
            )
        if stage == "m1":
            m1.requires_grad_(False)
        parity[stage] = sp

    # 2. Clean C1 timing (fresh weights, zero optimizer mutation across modes!)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    arange256 = torch.arange(256, device=device)
    c1_init = {k: v.detach().clone() for k, v in c1.state_dict().items()}
    c1_timing = {}
    for label, pmode, m1mode in (
        ("v2_fp32", "fp32", "fp32"),
        ("v2_bf16_fp32res", "bf16_fp32res", "bf16_fp32res"),
        ("v2_fp16_trueres_m1fp32", "fp16", "fp32"),
        ("v2_fp16_trueres_m1fp16", "fp16", "fp16"),
    ):
        c1.load_state_dict(c1_init, strict=True)
        c1.train()
        m1.train()
        opt = torch.optim.AdamW(c1.parameters(), lr=1e-4, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10) if pmode == "fp16" else None
        skipped = [0]

        def step(pm=pmode, m1m=m1mode, sc=scaler):
            b = full_tgt.make_batch(store, rows_256, arange256, include_geometry=True)
            opt.zero_grad(set_to_none=True)
            loss = bl._run_stage_step_v2("c1", c1, m1, b, pm, m1_precision=m1m)
            if sc is not None:
                sc.scale(loss).backward()
                sc.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), 1.0, foreach=True)
                if not torch.isfinite(gn):
                    skipped[0] += 1
                sc.step(opt)
                sc.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), 1.0, foreach=True)
                opt.step()

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(5):
            step()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(25):
            step()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / 25
        c1_timing[label] = dict(
            ms_step=round(ms, 2),
            peak_alloc_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            skipped=skipped[0],
        )

    # 3. 3-member inference parity: FP32 vs FP16_trueres+TF32 vs BF16_fp32res+TF32 (2,048 train rows)
    c1.load_state_dict(c1_init, strict=True)
    x0, e0, b0, xp0, ep0, _ = bl.load_shard0_packed(2048)
    members = [c1, c1, c1]
    _, k1_fp32, k1_fp32_ms = fpi.shared_m1_ensemble_predict(
        m1, members, x0, e0, b0, xp0, ep0, bl.NORM_500K,
        k=1, batch_size=256, device=device, seed=0, precision_mode="fp32", tf32=False,
    )
    infer = {"k1_fp32": dict(ms_mol=round(k1_fp32_ms, 3), mean_abs_diff_meV=0.0)}
    for label, pmode, tf32 in (
        ("k1_fp16_trueres_tf32", "fp16", True),
        ("k1_bf16_fp32res_tf32", "bf16_fp32res", True),
        ("k1_fp32_tf32", "fp32", True),
    ):
        _, pred, ms = fpi.shared_m1_ensemble_predict(
            m1, members, x0, e0, b0, xp0, ep0, bl.NORM_500K,
            k=1, batch_size=256, device=device, seed=0, precision_mode=pmode, tf32=tf32,
        )
        diff = (pred - k1_fp32).abs() * 1000.0
        infer[label] = dict(
            ms_mol=round(ms, 3),
            speedup_vs_sep_k8=round(7.643 / max(ms, 1e-6), 2),
            mean_abs_diff_meV=round(diff.mean().item(), 4),
            max_abs_diff_meV=round(diff.max().item(), 4),
        )

    out_dir = Path("D:/molgap-artifacts/speed-v2-20261224")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(parity=parity, c1_timing_clean=c1_timing, infer_k1_precision=infer)
    (out_dir / "gpu_followup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
