"""Fine-grained operator & phase profiler for Speed-v3 on RTX 5060 (train prefix [0, 50000) only).

Measures:
1. Exact CUDA-event breakdown of every sub-stage inside C1 `v3_fp16` (`B=256, w=21`):
   - Frozen M1 backbone vs M1 head+softmax
   - ExpectedRBF `dist_in` + `index_copy_`
   - C1 backbone per-phase (input embeds, 12x BondLocal, 12x Attn, 12x PairEpilogue, 12x FFN, readout)
   - Loss + C1 head + CE
   - Backward + GradScaler unscale + clip + AdamW
2. Full `torch.profiler` top-15 CUDA kernels (total CUDA time + CPU launch count!).
3. Whole-step `torch.cuda.CUDAGraph` speedup on Windows RTX 5060 for `v3_fp16` (`d256`, `d384`, `d512`)
   to measure exact Windows WDDM kernel-launch overhead elimination!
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
import torch.nn.functional as F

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
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")


def _load(role: str, path: Path, device: torch.device, c1_exrbf: bool = False):
    net = models.TGTNet("m1" if role == "m1" else "m2")
    if c1_exrbf:
        net.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(net.dist_in)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw.get("ema_model") or raw.get("model") or raw
    net.load_state_dict(sd, strict=True)
    return net.to(device)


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


def _ev_pair():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def profile_phases(m1, c1, sb, device: torch.device) -> dict:
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)
    opt = torch.optim.AdamW(c1.parameters(), lr=5.5e-4, weight_decay=0.0, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)

    def run_instrumented():
        ev = {k: _ev_pair() for k in (
            "m1_core", "m1_head", "dist_in", "c1_embed", "c1_bond", "c1_attn",
            "c1_pair_epi", "c1_ffn", "c1_readout_loss", "backward", "opt_step",
        )}
        opt.zero_grad(set_to_none=True)

        ev["m1_core"][0].record()
        with torch.no_grad():
            _, m1_pair = fb2.pair_core_v2(
                m1.backbone, sb.x.long(), sb.edge_attr.long(), layout["flat_index"],
                mask, g, src, tgt, sp, None, "fp16"
            )
        ev["m1_core"][1].record()

        ev["m1_head"][0].record()
        with torch.no_grad():
            probs = fb2.pair_logits_cl(m1, m1_pair, consts).softmax(-1)
        ev["m1_head"][1].record()

        ev["dist_in"][0].record()
        delta_cl = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts, amp_dtype=torch.float16)
        ev["dist_in"][1].record()

        # Detailed C1 forward breakdown
        bb = c1.backbone
        length = wd + 1
        ev["c1_embed"][0].record()
        with torch.autocast("cuda", dtype=torch.float16):
            atoms = bb.atom_encoder(sb.x)
            dense = atoms.new_zeros((sz * wd, atoms.shape[-1]))
            dense[layout["flat_index"]] = atoms
            degree = (sp == 1).sum(-1).clamp_max(511)
            nodes = dense.view(sz, wd, -1) + bb.in_degree_encoder(degree) + bb.out_degree_encoder(degree)
            node = torch.cat((bb.graph_token.expand(sz, -1, -1), nodes), dim=1)
            node = bb.input_dropout(bb.node_norm(node))
            inner = bb.spatial_encoder(sp)
            inner[g, src, tgt] += bb.bond_encoder(sb.edge_attr)
            pair = inner.new_zeros((sz, length, length, inner.shape[-1]))
            pair[:, 1:, 1:] = inner
            virtual = bb.virtual_pair.permute(0, 2, 3, 1)
            pair[:, 0:1, :] += virtual
            pair[:, 1:, 0:1] += virtual
            pair[:, 1:, 1:] = pair[:, 1:, 1:] + delta_cl.to(pair.dtype)
            node = node.to(torch.float16)
            pair = pair.to(torch.float16)
            full = torch.cat((torch.ones((sz, 1), dtype=torch.bool, device=device), mask), dim=1)
            pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
            source_flat = g * length + src + 1
            target_flat = g * length + tgt + 1
            edge_flat = source_flat * length + tgt + 1
            edge_degree = torch.zeros(sz * length, dtype=torch.float32, device=device)
            edge_degree.index_add_(0, target_flat, torch.ones_like(target_flat, dtype=torch.float32))
        ev["c1_embed"][1].record()

        # Time 12 blocks split into 4 buckets using lists of event pairs
        blk_evs = {k: [] for k in ("bond", "attn", "pair_epi", "ffn")}
        with torch.autocast("cuda", dtype=torch.float16):
            for block in bb.blocks:
                channels = node.shape[-1]
                # 1. BondLocal
                s0, s1 = _ev_pair(); s0.record()
                first = block.message[0]
                clean = block.norm(node)
                w_st = torch.cat((first.weight[:, :channels], first.weight[:, channels:2 * channels]), dim=0)
                h_src, h_tgt = F.linear(clean, w_st).chunk(2, dim=-1)
                from_edge = F.linear(
                    pair.reshape(sz * length * length, -1).index_select(0, edge_flat),
                    first.weight[:, 2 * channels:], first.bias
                )
                hidden = block.message[1](
                    h_src.reshape(sz * length, -1).index_select(0, source_flat)
                    + h_tgt.reshape(sz * length, -1).index_select(0, target_flat)
                    + from_edge
                )
                agg = torch.zeros((sz * length, hidden.shape[-1]), dtype=torch.float32, device=device)
                agg.index_add_(0, target_flat, hidden.float())
                with torch.autocast("cuda", enabled=False):
                    out_upd = F.linear(agg, block.output.weight.float()) + edge_degree[:, None] * block.output.bias.float()
                node = node + out_upd.view(sz, length, channels).to(torch.float16)
                s1.record(); blk_evs["bond"].append((s0, s1))

                # 2. Attention
                s0, s1 = _ev_pair(); s0.record()
                core = block.core
                attention = core.attention
                query, key, value = attention.qkv(core.node_norm1(node)).reshape(
                    sz, length, 3, attention.num_heads, attention.head_channels
                ).permute(2, 0, 3, 1, 4).unbind(0)
                logits = (query @ key.transpose(-2, -1)) * attention.scale
                bias = attention.pair_to_attention
                logits = logits + F.linear(pair, bias.weight.flatten(1), bias.bias).permute(0, 3, 1, 2)
                weights = attention.attention_dropout(
                    torch.softmax(logits.float().masked_fill(pad_attention, float("-inf")), dim=-1)
                ).to(value.dtype)
                node_update = (weights @ value).transpose(1, 2).reshape(sz, length, channels)
                s1.record(); blk_evs["attn"].append((s0, s1))

                # 3. Pair epilogue
                s0, s1 = _ev_pair(); s0.record()
                back = attention.attention_to_pair
                pair_update = F.linear((weights + logits.to(weights.dtype)).permute(0, 2, 3, 1), back.weight.flatten(1), back.bias)
                pair_update_hi = pair_update.float()
                pair_weights = torch.softmax(pair_update_hi.masked_fill(pad_pair, float("-inf")), dim=2)
                pair_node = (pair_weights * pair_update_hi).sum(2).to(node_update.dtype)
                node_update = node_update + attention.pair_to_node(pair_node)
                node_update = attention.output_dropout(attention.output(node_update))
                pair_normed = F.layer_norm(pair_update_hi, (pair.shape[-1],)).to(torch.float16)
                pair = pair + pair_normed
                node = node + core.drop_path((core.attention_scale * node_update).to(torch.float16))
                s1.record(); blk_evs["pair_epi"].append((s0, s1))

                # 4. FFN
                s0, s1 = _ev_pair(); s0.record()
                node = node + core.drop_path((core.ffn_scale * core.ffn(core.node_norm2(node))).to(torch.float16))
                s1.record(); blk_evs["ffn"].append((s0, s1))

        ev["c1_readout_loss"][0].record()
        state = torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1).float()
        with torch.autocast("cuda", enabled=False):
            gap = bb.readout(state).float()
            pair_f32 = pair.float()
        l1 = ((gap.view(-1) - (sb.y - 5.695) / 1.161).abs() * sb.valid_mol.float()).sum() / sb.valid_mol.float().sum().clamp_min(1)
        ce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1, pair_f32, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
        loss = l1 + 0.1 * ce
        ev["c1_readout_loss"][1].record()

        ev["backward"][0].record()
        scaler.scale(loss).backward()
        ev["backward"][1].record()

        ev["opt_step"][0].record()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), 1.0, foreach=True)
        scaler.step(opt)
        scaler.update()
        ev["opt_step"][1].record()

        torch.cuda.synchronize(device)
        out = {k: ev[k][0].elapsed_time(ev[k][1]) for k in (
            "m1_core", "m1_head", "dist_in", "c1_embed", "c1_readout_loss", "backward", "opt_step"
        )}
        for bk, pairs in blk_evs.items():
            out[f"c1_{bk}"] = sum(a.elapsed_time(b) for a, b in pairs)
        out["sum_phases_ms"] = sum(out.values())
        return out

    # Warmup
    for _ in range(3):
        run_instrumented()
    runs = [run_instrumented() for _ in range(8)]
    avg = {k: round(float(np.mean([r[k] for r in runs])), 2) for k in runs[0]}
    return avg


def benchmark_cudagraph_windows(m1, sb, device: torch.device) -> dict:
    """Measure eager vs whole-step CUDA Graph on Windows RTX 5060 (no Triton!) across d256/d384/d512."""
    layout = sb.execution_layout
    mask = layout["mask"]
    sz, wd = mask.shape
    consts = fb2.pair_constants_cached(sz, wd, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    sp = fb2.shortest_paths_u8(layout, 20).long()
    g, src, tgt = layout["edges"]
    _, bins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), consts, sidecar.DELTA, sidecar.NBINS)

    results = {}
    for label, D, P, H in (
        ("d256_p32_h8", 256, 32, 8),
        ("d384_p32_h12", 384, 32, 12),
        ("d384_p64_h12", 384, 64, 12),
        ("d512_p32_h16", 512, 32, 16),
    ):
        c1 = _load("m2", C1_500K_CKPT, device, c1_exrbf=True).train() if D == 256 else _make_wide(D, P, H, device).train()
        # Use capturable=True AdamW + fixed static loss scale (no host sync!) for pure graph replay
        opt = torch.optim.AdamW(c1.parameters(), lr=3e-4, weight_decay=0.0, fused=True, capturable=True)
        static_scale = torch.tensor(1024.0, device=device)
        inv_scale = torch.tensor(1.0 / 1024.0, device=device)
        params = tuple(c1.parameters())

        def step_body():
            opt.zero_grad(set_to_none=False)
            probs = fb2.frozen_m1_probs_v2(m1, sb, consts, precision_mode="fp16")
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
            return loss.detach()

        # Eager baseline
        for _ in range(3):
            step_body()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(10):
            step_body()
        torch.cuda.synchronize(device)
        eager_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

        # CUDA Graph capture (staged warmup first!)
        warm_s = torch.cuda.Stream()
        warm_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_s):
            for _ in range(3):
                step_body()
        torch.cuda.current_stream().wait_stream(warm_s)
        torch.cuda.synchronize(device)
        del warm_s
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = step_body()
        torch.cuda.synchronize(device)

        # Replay timing
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize(device)
        graph_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        finite = bool(torch.isfinite(g_out).item())

        results[label] = dict(
            eager_ms=round(eager_ms, 2),
            cudagraph_ms=round(graph_ms, 2),
            speedup=round(eager_ms / graph_ms, 3),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
            finite=finite,
        )
        del graph, c1, opt
        gc.collect(); torch.cuda.empty_cache()
    return results


def main() -> int:
    device = torch.device("cuda")
    fast_backbone.supply_registered_seed()
    store = Packed325MStore(POLAR_STORE, device="cuda", max_rows=50_000, verify_sha=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")
    rows = order[40_000:40_256]
    sb = full_tgt.make_batch(store, rows, torch.arange(256, device=device), include_geometry=True)
    fb2.shortest_paths_u8(sb.execution_layout, 20)

    m1 = _load("m1", M1_500K_CKPT, device).train().requires_grad_(False)
    c1 = _load("m2", C1_500K_CKPT, device, c1_exrbf=True).train()

    phases = profile_phases(m1, c1, sb, device)
    del c1
    gc.collect(); torch.cuda.empty_cache()

    cg = benchmark_cudagraph_windows(m1, sb, device)

    # Quick PyTorch profiler kernel count check on 1 eager d256 step
    c1 = _load("m2", C1_500K_CKPT, device, c1_exrbf=True).train()
    opt = torch.optim.AdamW(c1.parameters(), lr=5.5e-4, weight_decay=0.0, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
    fb2.shared_m1_multi_c1_step(m1, [c1], [opt], [scaler], [sb], [torch.tensor(1.0, device=device)], precision_mode="fp16", dense_pos_fn=sidecar.dense_positions)
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        fb2.shared_m1_multi_c1_step(m1, [c1], [opt], [scaler], [sb], [torch.tensor(1.0, device=device)], precision_mode="fp16", dense_pos_fn=sidecar.dense_positions)
        torch.cuda.synchronize(device)
    evts = prof.key_averages()
    top_cuda = sorted(evts, key=lambda e: e.self_device_time_total, reverse=True)[:15]
    top_ops = [
        dict(name=e.key[:60], calls=int(e.count), cuda_ms=round(e.self_device_time_total / 1000.0, 2), cpu_ms=round(e.self_cpu_time_total / 1000.0, 2))
        for e in top_cuda
    ]
    total_cuda_ms = round(sum(e.self_device_time_total for e in evts) / 1000.0, 2)
    total_cpu_ms = round(sum(e.self_cpu_time_total for e in evts) / 1000.0, 2)
    total_calls = int(sum(e.count for e in evts if e.self_device_time_total > 0))

    out = dict(
        gpu=torch.cuda.get_device_name(0),
        shape=dict(batch=256, width=int(sb.execution_layout["mask"].shape[1])),
        phase_breakdown_ms=phases,
        profiler_summary=dict(total_cuda_ms=total_cuda_ms, total_cpu_ms=total_cpu_ms, cuda_op_calls=total_calls, top_15_ops=top_ops),
        cudagraph_windows=cg,
    )
    out_path = Path("D:/molgap-artifacts/speed-v2-20261224/v4_profile_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
