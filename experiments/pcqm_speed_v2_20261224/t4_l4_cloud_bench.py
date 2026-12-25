"""Linux cloud GPU (Kaggle T4 / Colab L4 / A100 / Modal) compile + precision + cache verifier.

Tests what Windows RTX 5060 (no Triton) cannot test:
1. `torch.compile(backend="inductor", dynamic=True)` on `fast_backbone_v2.pair_core_v2`
   across FP32, true-FP16 + GradScaler (T4/L4/A100), and BF16_fp32res (L4/A100).
2. Persistent `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` cold vs warm reload timing
   (measures warm reload in a fresh child process pointing at the same `--cache-dir`).
3. Full 3.25M polar-H batch-shape VRAM stress (with 3.25M store ballast tensor and
   `batch_shapes.json`, including `848x30` split `2x424` via `w >= 21` micro-batching)
   plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Strictly reads training prefix rows `[0, 50000)` only (VerificationPrefix). No accuracy claim.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_SRC = HERE.parent.parent / "src"
for _p in (REPO_SRC, HERE):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_backbone_v2 as fb2

FULL_ROWS = 3_250_000


def _load_prefix_store(args, device):
    import numpy as np
    import torch
    import fast_polar_infer as fpi
    import runtime as rt
    from packed_store import Packed325MStore

    if args.store is not None:
        store = Packed325MStore(args.store, device=device, max_rows=50_000, verify_sha=False)
        shapes = None
        ballast = None
        return store, shapes, ballast

    shards = rt.load_shards(args)
    cohort = rt.VerificationPrefix(args.fixed, shards, "train") if args.smoke else rt.Cohort(args.fixed, shards, "train")
    if args.polar_h is not None:
        overlay = torch.load(args.polar_h, map_location="cpu", weights_only=False)
        if overlay["format"] != "molgap-polar-h-overlay-v1" or overlay["rows"] < cohort.num_rows:
            raise ValueError("Unexpected polar-H overlay")
        import polar_chain
        polar_chain.add_polar_h(cohort, overlay)

    store = Packed325MStore.__new__(Packed325MStore)
    store.device = device
    store.num_graphs = cohort.num_rows
    store.store_sha256 = "prefix-50k-polar"
    store.manifest = {}
    xptr = torch.from_numpy(cohort.xptr[:cohort.num_rows + 1].copy())
    eptr = torch.from_numpy(cohort.eptr[:cohort.num_rows + 1].copy())
    nodes, edges = int(xptr[-1]), int(eptr[-1])
    store.node_ptr_cpu, store.edge_ptr_cpu = xptr, eptr
    store.num_nodes, store.num_edges = nodes, edges
    store.node_ptr_gpu, store.edge_ptr_gpu = xptr.to(device), eptr.to(device)
    store.all_x = torch.from_numpy(cohort.x[:nodes].astype(np.uint8)).to(device)
    store.all_edge_index = torch.from_numpy(cohort.edge[:, :edges].astype(np.int16)).to(device)
    store.all_edge_attr = torch.from_numpy(cohort.bond[:edges].astype(np.uint8)).to(device)
    store.all_y = torch.from_numpy(cohort.labels[:cohort.num_rows].astype(np.float32)).to(device)
    store.all_pos = torch.from_numpy(cohort.pos[:nodes].astype(np.float32)).to(device)
    store.all_valid = torch.from_numpy(cohort.valid[:cohort.num_rows].astype(bool)).to(device)

    shapes = None
    ballast = None
    if args.shapes is not None and args.shapes.exists():
        shapes_doc = json.loads(args.shapes.read_bytes())
        shapes = [(int(e["rows"]), int(e["width"]), int(e["batches"])) for e in shapes_doc["polar"]]
        stored = sum(
            t.nbytes for t in (
                store.all_x, store.all_edge_index, store.all_edge_attr, store.all_y,
                store.all_pos, store.all_valid, store.node_ptr_gpu, store.edge_ptr_gpu,
            )
        )
        full_nodes = int(shapes_doc["heavy_nodes"]) + int(shapes_doc["polar_nodes"])
        full_bytes = full_nodes * 21 + int(shapes_doc["directed_edges"]) * 7 + FULL_ROWS * (4 + 1 + 16)
        if device.type == "cuda":
            ballast = torch.zeros(max(0, full_bytes - stored), dtype=torch.uint8, device=device)
    return store, shapes, ballast


def _rows_for_shape(order, sorted_sizes, count: int, width: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    high = int(np.searchsorted(sorted_sizes, width, "right"))
    low = int(np.searchsorted(sorted_sizes, sorted_sizes[high - 1], "left"))
    if high - low >= count:
        picked = rng.choice(order[low:high], count, replace=False)
    else:
        picked = np.resize(order[max(0, high - count):high], count)
    return np.sort(picked)


def _pad_layout_width(batch, width: int, device):
    import torch

    layout = batch.execution_layout
    if layout["max_nodes"] >= width:
        return batch
    counts = batch.ptr[1:] - batch.ptr[:-1]
    batch_size = int(counts.numel())
    node_idx = torch.arange(int(batch.x.size(0)), device=device)
    local = node_idx - torch.repeat_interleave(batch.ptr[:-1], counts)
    mask = torch.arange(width, device=device)[None, :] < counts[:, None]
    layout["mask"] = mask
    layout["flat_index"] = batch.batch * width + local
    layout["max_nodes"] = width
    layout.pop("shortest_paths_u8", None)
    return batch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--fixed", type=Path, default=None)
    parser.add_argument("--sidecar-dir", type=Path, default=None)
    parser.add_argument("--dev-dir", type=Path, default=None)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--dev-manifest", type=Path, default=None)
    parser.add_argument("--polar-h", type=Path, default=None)
    parser.add_argument("--shapes", type=Path, default=None)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16_fp32res"), default="fp16")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--width-threshold", type=int, default=24)
    parser.add_argument("--micro-splits", type=int, default=2)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-v6", action="store_true")
    parser.add_argument("--test-warm-cache", action="store_true")
    parser.add_argument("--warm-child", action="store_true")
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--wall-seconds", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    # Set persistent compile cache BEFORE importing torch.
    cache_env = fb2.configure_compile_cache(args.cache_dir)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    exp_root = HERE.parent
    for name in (
        "pcqm_tgt_neural_dist_500k_20261204",
        "pcqm_tgt_stage3_exrbf_500k_20261206",
        "pcqm_fast_backbone_500k_20261223",
        "pcqm_polar_h_replicate_500k_20261216",
        "pcqm_tgt_325m_s2s3_colab_20261207",
        "pcqm_full_scale_probe_t4_20261224",
    ):
        p = exp_root / name
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import runtime as rt  # noqa: F401
    import numpy as np
    import torch
    import fast_backbone
    import models
    import sidecar
    import train_325m_tgt as full_tgt

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    if args.precision == "bf16_fp32res" and is_cuda and not torch.cuda.is_bf16_supported():
        raise SystemExit("BF16 requested on GPU without BF16 support")

    if is_cuda and args.compile:
        from torch._inductor import config as inductor_config
        if hasattr(inductor_config.triton, "coalesce_tiling_analysis"):
            inductor_config.triton.coalesce_tiling_analysis = False
        for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 256)

    fast_backbone.supply_registered_seed()
    torch.manual_seed(42)

    if args.shapes is None:
        default_shapes = exp_root / "pcqm_full_scale_probe_t4_20261224" / "batch_shapes.json"
        if default_shapes.exists():
            args.shapes = default_shapes

    store, shapes, _ballast = _load_prefix_store(args, device)
    if args.ready_file is not None and not args.warm_child:
        args.ready_file.parent.mkdir(parents=True, exist_ok=True)
        args.ready_file.write_text("ready", encoding="utf-8")

    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")
    sorted_sizes = sizes[order]

    m1 = models.TGTNet("m1").to(device).requires_grad_(False)
    c1 = models.TGTNet("m2").to(device)
    c1.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in).to(device)
    opt = torch.optim.AdamW(c1.parameters(), lr=5.5e-4, weight_decay=0.05, fused=is_cuda)
    use_scaler = is_cuda and args.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10) if use_scaler else None

    import fast_backbone_v6 as fb6
    def _pair_core_v6_triton(*a, **kw):
        return fb6.pair_core_v6(*a, use_triton_v6=True, **kw)

    core_fn = _pair_core_v6_triton if args.use_v6 else fb2.pair_core_v2
    run_core = (
        torch.compile(core_fn, dynamic=True, backend="inductor")
        if (is_cuda and args.compile)
        else core_fn
    )
    checker = fb2.DeferredFiniteChecker(check_every=25)
    amp_dtype = torch.bfloat16 if args.precision.startswith("bf16") else (torch.float16 if args.precision == "fp16" else None)
    if not is_cuda:
        amp_dtype = None
    eff_mode = args.precision if is_cuda else "fp32"

    # Build shuffled step schedule covering real 3.25M polar-H shapes (including widest 848x30).
    if args.smoke:
        schedule = [(16, 14), (16, 22), (16, 18)]
    elif shapes:
        # Include the widest shape explicitly + representative buckets across the pass.
        widest_first = sorted(shapes, key=lambda t: (-t[1], -t[0]))
        picked = [(r, w) for r, w, _ in widest_first[:6]]
        rest = [(r, w) for r, w, _ in shapes if (r, w) not in picked]
        rng = np.random.default_rng(42)
        if rest:
            idxs = rng.choice(len(rest), size=max(0, args.steps - len(picked)), replace=True)
            picked.extend(rest[int(i)] for i in idxs)
        rng.shuffle(picked)
        schedule = picked[:args.steps]
    else:
        n_batches = min(args.steps, len(order) // args.batch_size)
        schedule = [(args.batch_size, int(sorted_sizes[min(len(order) - 1, (k + 1) * args.batch_size - 1)])) for k in range(n_batches)]

    if args.warm_child:
        schedule = schedule[:min(4, len(schedule))]

    arange_max = max(r for r, _ in schedule)
    arange = torch.arange(arange_max, device=device)

    def run_step(step_idx: int, rows_cnt: int, width: int):
        rows_np = _rows_for_shape(order, sorted_sizes, rows_cnt, width, seed=1000 + step_idx)
        parts = fb2.micro_batch_parts(rows_np, width=width, width_threshold=args.width_threshold, micro_splits=args.micro_splits)
        sbs = []
        for p in parts:
            sb = full_tgt.make_batch(store, p, arange[:len(p)], include_geometry=True)
            sbs.append(_pad_layout_width(sb, width, device))
        ws = fb2.exact_microbatch_weights([sb.valid_mol for sb in sbs])
        opt.zero_grad(set_to_none=True)
        total_loss = None
        for sb, wt in zip(sbs, ws):
            layout = sb.execution_layout
            mask = layout["mask"]
            sz, wd = mask.shape
            consts = fb2.pair_constants_cached(sz, wd, device)
            pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
            sp = fb2.shortest_paths_u8(layout, c1.backbone.shortest_path_cap).long()
            g, src, tgt = layout["edges"]
            probs = fb2.frozen_m1_probs_v2(m1, sb, consts, run_core=run_core, precision_mode=eff_mode)
            delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts, amp_dtype=amp_dtype)
            gap, pair_cl = run_core(
                c1.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, eff_mode
            )
            l1 = ((gap.view(-1) - (sb.y - 5.695) / 1.161).abs() * sb.valid_mol.float()).sum() / sb.valid_mol.float().sum().clamp_min(1)
            _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)
            ce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1, pair_cl, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
            loss = (l1 + 0.1 * ce) * wt
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            total_loss = loss.detach() if total_loss is None else total_loss + loss.detach()

        skipped = 0
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), 1.0, foreach=True)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                skipped = 1
        else:
            gn = torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), 1.0, foreach=True)
            checker.record(total_loss, gn)
            checker.maybe_check(1, step_idx + 1)
            opt.step()
        return skipped

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t_first = time.perf_counter()
    skips = run_step(0, *schedule[0])
    if is_cuda:
        torch.cuda.synchronize(device)
    first_step_s = time.perf_counter() - t_first

    per_shape = []
    t_rest = time.perf_counter()
    for idx, (r, w) in enumerate(schedule[1:], start=1):
        t0 = time.perf_counter()
        skips += run_step(idx, r, w)
        if is_cuda:
            torch.cuda.synchronize(device)
        per_shape.append(dict(rows=r, width=w, ms=round((time.perf_counter() - t0) * 1000.0, 2)))
    checker.maybe_check(1, len(schedule), force=True)
    if is_cuda:
        torch.cuda.synchronize(device)
    rest_ms = (time.perf_counter() - t_rest) * 1000.0 / max(1, len(schedule) - 1)

    report = dict(
        gpu=torch.cuda.get_device_name(0) if is_cuda else "cpu",
        torch=torch.__version__,
        precision=eff_mode,
        use_v6=bool(args.use_v6),
        compiled=bool(is_cuda and args.compile),
        warm_child=bool(args.warm_child),
        width_threshold=args.width_threshold,
        micro_splits=args.micro_splits,
        steps=len(schedule),
        skipped_steps=skips,
        cache_env=cache_env,
        first_step_seconds=round(first_step_s, 2),
        mean_ms_step=round(rest_ms, 2),
        peak_alloc_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if is_cuda else 0.0,
        peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3) if is_cuda else 0.0,
        widest_step=max(per_shape, key=lambda d: (d["width"], d["rows"])) if per_shape else None,
        per_shape=per_shape,
    )

    if is_cuda and not args.warm_child and not args.smoke:
        # Micro-benchmark V3-1 exact BondLocalBlock algebraic factorization across widths (d256/d384/d512).
        import torch.nn as nn
        import torch.nn.functional as F
        from molgap.gptrans_bond_local import BondLocalBlock

        class _Id(nn.Module):
            def forward(self, n, p, pad):
                return n, p

        bl_bench = {}
        dt = torch.float16 if eff_mode == "fp16" else torch.float32
        B_bl, W_bl, P_bl, E_per = 1024, 18, 32, 32
        g_bl = torch.arange(B_bl, device=device).repeat_interleave(E_per)
        src_bl = torch.randint(1, W_bl, (B_bl * E_per,), device=device)
        tgt_bl = torch.randint(1, W_bl, (B_bl * E_per,), device=device)
        ft_bl = g_bl * W_bl + tgt_bl
        deg_bl = torch.zeros(B_bl * W_bl, device=device, dtype=dt)
        deg_bl.index_add_(0, ft_bl, torch.ones_like(ft_bl, dtype=dt))
        for D_bl in (256, 384, 512):
            blk = BondLocalBlock(_Id(), channels=D_bl, pair_channels=P_bl).to(device=device, dtype=dt)
            nn.init.normal_(blk.output.weight, std=0.02)
            node_bl = torch.randn(B_bl, W_bl, D_bl, device=device, dtype=dt)
            pair_cl_bl = torch.randn(B_bl, W_bl, W_bl, P_bl, device=device, dtype=dt)
            pair_nchw_bl = pair_cl_bl.permute(0, 3, 1, 2).contiguous()
            w_st = torch.cat((blk.message[0].weight[:, :D_bl], blk.message[0].weight[:, D_bl:2 * D_bl]), dim=0).contiguous()
            w_p = blk.message[0].weight[:, 2 * D_bl:].contiguous()
            b_in = blk.message[0].bias
            w_out, b_out = blk.output.weight, blk.output.bias

            def _orig():
                return blk(node_bl, pair_nchw_bl, None, (g_bl, src_bl, tgt_bl), flat_target=ft_bl)[0]

            def _factored():
                cl = blk.norm(node_bl)
                h_st = F.linear(cl, w_st)
                h_s, h_t = h_st.chunk(2, dim=-1)
                pe = pair_cl_bl[g_bl, src_bl, tgt_bl]
                me = F.gelu(h_s[g_bl, src_bl] + h_t[g_bl, tgt_bl] + F.linear(pe, w_p, b_in))
                agg = me.new_zeros(B_bl * W_bl, 64)
                agg.index_add_(0, ft_bl, me)
                upd = F.linear(agg, w_out) + deg_bl[:, None] * b_out
                return node_bl + upd.view_as(node_bl)

            for _ in range(5):
                _orig(); _factored()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(30):
                _orig()
            torch.cuda.synchronize(device)
            ms_orig = (time.perf_counter() - t0) * 1000.0 / 30.0
            t0 = time.perf_counter()
            for _ in range(30):
                _factored()
            torch.cuda.synchronize(device)
            ms_fac = (time.perf_counter() - t0) * 1000.0 / 30.0
            bl_bench[f"d{D_bl}"] = dict(orig_ms=round(ms_orig, 3), factored_ms=round(ms_fac, 3), speedup=round(ms_orig / ms_fac, 2))
            del blk, node_bl, pair_cl_bl, pair_nchw_bl
        report["bond_local_v3_microbench"] = bl_bench

    # Optional warm-cache child verification using the exact same persistent --cache-dir.
    if args.test_warm_cache and not args.warm_child:
        child_cmd = [sys.executable, str(Path(__file__).resolve()), "--warm-child"]
        for flag, val in (
            ("--cache-dir", args.cache_dir),
            ("--out", args.out),
            ("--store", args.store),
            ("--fixed", args.fixed),
            ("--sidecar-dir", args.sidecar_dir),
            ("--dev-dir", args.dev_dir),
            ("--train-manifest", args.train_manifest),
            ("--dev-manifest", args.dev_manifest),
            ("--polar-h", args.polar_h),
            ("--shapes", args.shapes),
        ):
            if val is not None:
                child_cmd.extend([flag, str(val)])
        child_cmd.extend([
            "--precision", args.precision,
            "--width-threshold", str(args.width_threshold),
            "--micro-splits", str(args.micro_splits),
            "--device", args.device,
        ])
        if args.compile:
            child_cmd.append("--compile")
        if args.use_v6:
            child_cmd.append("--use-v6")
        if args.smoke:
            child_cmd.append("--smoke")
        proc = subprocess.run(child_cmd, capture_output=True, text=True, check=False)
        warm_path = args.out / f"cloud_bench_{eff_mode}_warm.json"
        if proc.returncode == 0 and warm_path.exists():
            report["warm_cache_reload"] = json.loads(warm_path.read_text(encoding="utf-8"))
        else:
            report["warm_cache_error"] = (proc.stderr or proc.stdout)[-800:]

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_warm" if args.warm_child else ""
    out_file = args.out / f"cloud_bench_{eff_mode}{suffix}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
