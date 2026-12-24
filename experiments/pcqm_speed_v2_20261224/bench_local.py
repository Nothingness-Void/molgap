"""Local CPU + RTX 5060 parity, VRAM, and speed verification for `pcqm_speed_v2_20261224`.

Strictly reads ONLY official training rows `[0, 50000)` (`train_shard_0000.pt` and
prefix of `pcqm_325m_minustail_polarh_store.pt`). Zero dev, sel, tail_holdout_v1,
official_valid, or test rows are ever opened or read.

Usage:
  python bench_local.py --mode cpu --out <dir>
  python bench_local.py --mode gpu --out <dir>   (submit via platforms/local/local_sched.py --gpu)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
for name in (
    "pcqm_tgt_neural_dist_500k_20261204",
    "pcqm_tgt_stage3_exrbf_500k_20261206",
    "pcqm_fast_backbone_500k_20261223",
    "pcqm_step_graph_20261223",
    "pcqm_polar_h_replicate_500k_20261216",
    "pcqm_tgt_325m_s2s3_colab_20261207",
):
    sys.path.insert(0, str(EXP_ROOT / name))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
from torch.nn import functional as F

import fast_backbone
import fast_backbone_v2 as fb2
import fast_polar_infer as fpi
import models
import polar_chain
import sidecar
import static_step
import train_325m_tgt as full_tgt
from packed_store import Packed325MStore

from molgap.pcqm_topology import load_packed_topology_shard
from molgap.training_reproducibility import atomic_json

TRAIN_SHARD_0 = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train/train_shard_0000.pt")
POLAR_STORE = Path("D:/molgap-artifacts/polar-h-full-prep-20261224/store/pcqm_325m_minustail_polarh_store.pt")
M1_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt")
M2_500K_CKPT = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt")
C1_500K_CKPT = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen/final_ema.pt")

MAX_ALLOWED_ROW = 50_000  # Strictly inside [0, 50000) train prefix only.
NORM_500K = (5.69484785548952, 1.1609073178422544)


def assert_train_only(rows_np: np.ndarray) -> None:
    if len(rows_np) > 0 and (int(rows_np.min()) < 0 or int(rows_np.max()) >= MAX_ALLOWED_ROW):
        raise ValueError(f"Row range [{rows_np.min()}, {rows_np.max()}] violates [0, {MAX_ALLOWED_ROW})")


def load_shard0_packed(limit: int = 50_000):
    assert 1 <= limit <= MAX_ALLOWED_ROW
    graphs = load_packed_topology_shard(TRAIN_SHARD_0)
    data, spans = graphs._data, graphs.slices
    assert torch.equal(data.source_idx.reshape(-1)[:limit], torch.arange(limit))
    xptr = spans["x"].numpy()[:limit + 1].copy()
    eptr = spans["edge_index"].numpy()[:limit + 1].copy()
    x = data.x[:xptr[-1]].numpy().copy()
    edge = data.edge_index[:, :eptr[-1]].numpy().copy()
    bond = data.edge_attr[:eptr[-1]].numpy().copy()
    y = data.y.reshape(-1)[:limit].numpy().copy()
    return x, edge, bond, xptr, eptr, y


def load_polar_store_prefix(device: str, max_rows: int = 16_000) -> Packed325MStore:
    assert 1 <= max_rows <= MAX_ALLOWED_ROW
    return Packed325MStore(POLAR_STORE, device=device, max_rows=max_rows, verify_sha=False)


def build_models(device: torch.device, load_500k: bool = True):
    fast_backbone.supply_registered_seed()
    torch.manual_seed(42)
    m1 = models.TGTNet("m1").to(device)
    m2 = models.TGTNet("m2").to(device)
    c1 = models.TGTNet("m2").to(device)
    c1.dist_in = full_tgt.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in).to(device)
    if load_500k and M1_500K_CKPT.is_file() and M2_500K_CKPT.is_file() and C1_500K_CKPT.is_file():
        m1.load_state_dict(torch.load(M1_500K_CKPT, map_location="cpu", weights_only=True)["model"], strict=True)
        m2.load_state_dict(torch.load(M2_500K_CKPT, map_location="cpu", weights_only=True)["model"], strict=True)
        c1.load_state_dict(torch.load(C1_500K_CKPT, map_location="cpu", weights_only=True)["model"], strict=True)
    return m1, m2, c1


def grad_vector(model) -> torch.Tensor:
    parts = [p.grad.detach().reshape(-1).double() for p in model.parameters() if p.grad is not None]
    return torch.cat(parts)


def grad_metrics(g_ref: torch.Tensor, g_cand: torch.Tensor) -> dict[str, float]:
    diff = (g_cand - g_ref).norm().item()
    ref_norm = max(g_ref.norm().item(), 1e-12)
    cos = F.cosine_similarity(g_ref[None, :], g_cand[None, :]).item()
    return dict(rel_norm=diff / ref_norm, max_abs=(g_cand - g_ref).abs().max().item(), cos=cos)


# ---------------------------------------------------------------- CPU checks
def check_polar_h_vectorized(limit: int = 50_000) -> dict:
    x, edge, bond, xptr, eptr, _ = load_shard0_packed(limit)
    t0 = time.perf_counter()
    # Reference polar_chain.add_polar_h path
    sizes = np.diff(xptr)
    count = np.where(np.isin(x[:, 0], fpi.POLAR_Z_INDEX), x[:, 4], 0).astype(np.int64)
    parent = np.repeat(np.arange(len(x)) - np.repeat(xptr[:-1], sizes), count)
    pointer = np.r_[0, np.add.reduceat(count, xptr[:-1]).cumsum()]
    overlay = {
        "polar_parent": torch.from_numpy(parent.astype(np.int16)),
        "polar_ptr": torch.from_numpy(pointer),
        "polar_pos": torch.zeros((len(parent), 3)),
    }
    cohort = SimpleNamespace(
        x=x.copy(), edge=edge.copy(), bond=bond.copy(),
        pos=np.zeros((len(x), 3), dtype=np.float32),
        xptr=xptr.copy(), eptr=eptr.copy(), labels=np.empty(len(sizes)), start=0, role="2d",
    )
    polar_chain.add_polar_h(cohort, overlay)
    ref_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    fx, fedge, fbond, fxptr, feptr = fpi.polar_h_2d_fast(x, edge, bond, xptr, eptr)
    fast_s = time.perf_counter() - t1

    exact = (
        np.array_equal(cohort.x, fx)
        and np.array_equal(cohort.edge, fedge)
        and np.array_equal(cohort.bond, fbond)
        and np.array_equal(cohort.xptr, fxptr)
        and np.array_equal(cohort.eptr, feptr)
    )
    return dict(
        rows=limit,
        atoms_out=int(fxptr[-1]),
        edges_out=int(feptr[-1]),
        bit_exact=bool(exact),
        ref_seconds=round(ref_s, 4),
        fast_seconds=round(fast_s, 4),
        speedup=round(ref_s / max(fast_s, 1e-6), 2),
    )


def check_cpu_f64_parity() -> dict:
    device = torch.device("cpu")
    store = load_polar_store_prefix("cpu", max_rows=256)
    rows = np.arange(16, dtype=np.int64)
    assert_train_only(rows)
    arange = torch.arange(len(rows), device=device)
    batch = full_tgt.make_batch(store, rows, arange, include_geometry=True)
    batch.pos = batch.pos.double()
    batch.y = batch.y.double()

    m1, m2, c1 = build_models(device, load_500k=False)
    for net in (m1, m2, c1):
        net.double().eval()

    results = {}
    mask = batch.execution_layout["mask"]
    size, width = mask.shape
    consts = fb2.pair_constants_cached(size, width, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    dense_pos = sidecar.dense_positions(batch)
    mean, std = NORM_500K

    # --- M1 parity (ref vs v2 sync-free)
    m1.zero_grad(set_to_none=True)
    _, pair_ref = m1(batch)
    g_ref, i_ref, j_ref = sidecar.pair_index(batch)
    _, bins_ref = sidecar.true_bins(batch, g_ref, i_ref, j_ref, dense=dense_pos)
    loss_ref, _ = models.molecule_mean_ce(m1.logits(pair_ref, g_ref, i_ref, j_ref), bins_ref, g_ref, batch.num_graphs)
    loss_ref.backward()
    grad_ref = grad_vector(m1)

    m1.zero_grad(set_to_none=True)
    spatial = fb2.shortest_paths_u8(batch.execution_layout, m1.backbone.shortest_path_cap).long()
    graph, source, target = batch.execution_layout["edges"]
    _, pair_v2 = fb2.pair_core_v2(
        m1.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
        mask, graph, source, target, spatial, None, "fp32",
    )
    _, bins_v2 = fb2.sync_free_true_bins(dense_pos, consts, sidecar.DELTA, sidecar.NBINS)
    loss_v2, _ = fb2.sync_free_molecule_ce(
        fb2.pair_logits_cl(m1, pair_v2, consts), bins_v2, pmask, batch.valid_mol, consts["g"], size
    )
    loss_v2.backward()
    grad_v2 = grad_vector(m1)
    results["m1_f64"] = dict(
        loss_rel=abs(loss_v2.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-12),
        **grad_metrics(grad_ref, grad_v2),
    )

    # --- M2 parity (ref vs v2 sync-free)
    dist = torch.cdist(dense_pos, dense_pos) * batch.valid_mol[:, None, None]
    m2.zero_grad(set_to_none=True)
    delta_ref = m2.dist_in(dist, mask)
    gap_ref, pair_ref = m2(batch, delta=delta_ref)
    l1_ref = ((gap_ref - (batch.y - mean) / std).abs() * batch.valid_mol.double()).sum() / batch.valid_mol.double().sum().clamp_min(1)
    ce_ref, _ = models.molecule_mean_ce(m2.logits(pair_ref, g_ref, i_ref, j_ref), bins_ref, g_ref, batch.num_graphs)
    (l1_ref + 0.5 * ce_ref).backward()
    grad_ref = grad_vector(m2)

    m2.zero_grad(set_to_none=True)
    delta_v2 = fb2.sync_free_distance_delta_cl(m2.dist_in, dist, mask)
    gap_v2, pair_v2 = fb2.pair_core_v2(
        m2.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
        mask, graph, source, target, spatial, delta_v2, "fp32",
    )
    l1_v2 = ((gap_v2.view(-1) - (batch.y - mean) / std).abs() * batch.valid_mol.double()).sum() / batch.valid_mol.double().sum().clamp_min(1)
    ce_v2, _ = fb2.sync_free_molecule_ce(
        fb2.pair_logits_cl(m2, pair_v2, consts), bins_v2, pmask, batch.valid_mol, consts["g"], size
    )
    (l1_v2 + 0.5 * ce_v2).backward()
    grad_v2 = grad_vector(m2)
    results["m2_f64"] = dict(
        loss_rel=abs((l1_v2 + 0.5 * ce_v2).item() - (l1_ref + 0.5 * ce_ref).item()) / max(abs((l1_ref + 0.5 * ce_ref).item()), 1e-12),
        **grad_metrics(grad_ref, grad_v2),
    )

    # --- C1 parity (ref vs v2 sync-free)
    m1.requires_grad_(False)
    c1.zero_grad(set_to_none=True)
    idx_all = sidecar.pair_index(batch, only_valid=False)
    with torch.no_grad():
        _, front_ref = m1(batch)
        probs_ref = m1.logits(front_ref, *idx_all).double().softmax(-1)
    delta_ref = c1.dist_in(probs_ref, mask, idx_all)
    gap_ref, pair_ref = c1(batch, delta=delta_ref)
    l1_ref = ((gap_ref - (batch.y - mean) / std).abs() * batch.valid_mol.double()).sum() / batch.valid_mol.double().sum().clamp_min(1)
    ce_ref, _ = models.molecule_mean_ce(c1.logits(pair_ref, g_ref, i_ref, j_ref), bins_ref, g_ref, batch.num_graphs)
    (l1_ref + 0.1 * ce_ref.double()).backward()
    grad_ref = grad_vector(c1)

    c1.zero_grad(set_to_none=True)
    with torch.no_grad():
        _, front_v2 = fb2.pair_core_v2(
            m1.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
            mask, graph, source, target, spatial, None, "fp32",
        )
        probs_v2 = fb2.pair_logits_cl(m1, front_v2, consts).float().double().softmax(-1)
    delta_v2 = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs_v2, pmask, size, width, consts)
    gap_v2, pair_v2 = fb2.pair_core_v2(
        c1.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
        mask, graph, source, target, spatial, delta_v2, "fp32",
    )
    l1_v2 = ((gap_v2.view(-1) - (batch.y - mean) / std).abs() * batch.valid_mol.double()).sum() / batch.valid_mol.double().sum().clamp_min(1)
    ce_v2, _ = fb2.sync_free_molecule_ce(
        fb2.pair_logits_cl(c1, pair_v2, consts).float(), bins_v2, pmask, batch.valid_mol, consts["g"], size
    )
    (l1_v2 + 0.1 * ce_v2.double()).backward()
    grad_v2 = grad_vector(c1)
    results["c1_f64"] = dict(
        loss_rel=abs((l1_v2 + 0.1 * ce_v2.double()).item() - (l1_ref + 0.1 * ce_ref.double()).item()) / max(abs((l1_ref + 0.1 * ce_ref.double()).item()), 1e-12),
        **grad_metrics(grad_ref, grad_v2),
    )

    # --- Micro-batch exact gradient parity on w>=21 (2x split vs single batch, pure float64)
    c1.zero_grad(set_to_none=True)
    with torch.no_grad():
        _, front_mb_ref = fb2.pair_core_v2(
            m1.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
            mask, graph, source, target, spatial, None, "fp32",
        )
        probs_mb_ref = fb2.pair_logits_cl(m1, front_mb_ref, consts).softmax(-1)
    delta_mb_ref = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, probs_mb_ref, pmask, size, width, consts)
    gap_mb_ref, pair_mb_ref = fb2.pair_core_v2(
        c1.backbone, batch.x, batch.edge_attr, batch.execution_layout["flat_index"],
        mask, graph, source, target, spatial, delta_mb_ref, "fp32",
    )
    l1_mb_ref = ((gap_mb_ref.view(-1) - (batch.y - mean) / std).abs() * batch.valid_mol.double()).sum() / batch.valid_mol.double().sum().clamp_min(1)
    ce_mb_ref, _ = fb2.sync_free_molecule_ce(
        fb2.pair_logits_cl(c1, pair_mb_ref, consts), bins_v2, pmask, batch.valid_mol, consts["g"], size
    )
    (l1_mb_ref + 0.1 * ce_mb_ref).backward()
    grad_mb_ref = grad_vector(c1)

    c1.zero_grad(set_to_none=True)
    parts = fb2.micro_batch_parts(rows, width=25, width_threshold=21, micro_splits=2)
    sub_batches = [full_tgt.make_batch(store, p, torch.arange(len(p)), include_geometry=True) for p in parts]
    for sb in sub_batches:
        sb.pos, sb.y = sb.pos.double(), sb.y.double()
    weights = fb2.exact_microbatch_weights([sb.valid_mol for sb in sub_batches])
    for sb, w in zip(sub_batches, weights):
        smask = sb.execution_layout["mask"]
        ssz, sw = smask.shape
        sc = fb2.pair_constants_cached(ssz, sw, device)
        spmask = smask[sc["g"], sc["i"]] & smask[sc["g"], sc["j"]]
        ssp = fb2.shortest_paths_u8(sb.execution_layout, m1.backbone.shortest_path_cap).long()
        sg, ssrc, stgt = sb.execution_layout["edges"]
        with torch.no_grad():
            _, sfr = fb2.pair_core_v2(m1.backbone, sb.x, sb.edge_attr, sb.execution_layout["flat_index"],
                                      smask, sg, ssrc, stgt, ssp, None, "fp32")
            sp = fb2.pair_logits_cl(m1, sfr, sc).softmax(-1)
        sd = fb2.sync_free_expected_rbf_delta_cl(c1.dist_in, sp, spmask, ssz, sw, sc)
        sgap, spair = fb2.pair_core_v2(c1.backbone, sb.x, sb.edge_attr, sb.execution_layout["flat_index"],
                                       smask, sg, ssrc, stgt, ssp, sd, "fp32")
        sl1 = ((sgap.view(-1) - (sb.y - mean) / std).abs() * sb.valid_mol.double()).sum() / sb.valid_mol.double().sum().clamp_min(1)
        _, sbins = fb2.sync_free_true_bins(sidecar.dense_positions(sb), sc, sidecar.DELTA, sidecar.NBINS)
        sce, _ = fb2.sync_free_molecule_ce(fb2.pair_logits_cl(c1, spair, sc), sbins, spmask, sb.valid_mol, sc["g"], ssz)
        ((sl1 + 0.1 * sce) * w).backward()
    grad_mb = grad_vector(c1)
    results["c1_microbatch_2x_f64"] = grad_metrics(grad_mb_ref, grad_mb)
    return results


# ---------------------------------------------------------------- GPU checks (RTX 5060 via local_sched)
def _run_stage_step_v2(stage: str, model, m1, batch, precision_mode: str, m1_precision: str = "fp32",
                       lambda_denoise: float = 0.1):
    layout = batch.execution_layout
    mask = layout["mask"]
    size, width = mask.shape
    device = mask.device
    consts = fb2.pair_constants_cached(size, width, device)
    pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
    spatial = fb2.shortest_paths_u8(layout, model.backbone.shortest_path_cap).long()
    graph, source, target = layout["edges"]
    dense_pos = sidecar.dense_positions(batch)
    _, bins = fb2.sync_free_true_bins(dense_pos, consts, sidecar.DELTA, sidecar.NBINS)
    mean, std = NORM_500K
    amp_dtype = (
        torch.bfloat16 if precision_mode in ("bf16", "bf16_fp32res")
        else (torch.float16 if precision_mode in ("fp16", "fp16_fp32res") else None)
    )

    if stage == "m1":
        _, pair_cl = fb2.pair_core_v2(
            model.backbone, batch.x, batch.edge_attr, layout["flat_index"],
            mask, graph, source, target, spatial, None, precision_mode,
        )
        loss, _ = fb2.sync_free_molecule_ce(
            fb2.pair_logits_cl(model, pair_cl, consts), bins, pmask, batch.valid_mol, consts["g"], size
        )
        return loss

    if stage == "m2":
        dist = torch.cdist(dense_pos, dense_pos) * batch.valid_mol[:, None, None]
        delta_cl = fb2.sync_free_distance_delta_cl(model.dist_in, dist, mask)
        gap, pair_cl = fb2.pair_core_v2(
            model.backbone, batch.x, batch.edge_attr, layout["flat_index"],
            mask, graph, source, target, spatial, delta_cl, precision_mode,
        )
        l1 = ((gap.view(-1) - (batch.y - mean) / std).abs() * batch.valid_mol.float()).sum() / batch.valid_mol.float().sum().clamp_min(1)
        ce, _ = fb2.sync_free_molecule_ce(
            fb2.pair_logits_cl(model, pair_cl, consts), bins, pmask, batch.valid_mol, consts["g"], size
        )
        return l1 + 0.5 * ce

    # C1
    probs = fb2.frozen_m1_probs_v2(m1, batch, consts, precision_mode=m1_precision)
    delta_cl = fb2.sync_free_expected_rbf_delta_cl(
        model.dist_in, probs, pmask, size, width, consts, amp_dtype=amp_dtype
    )
    gap, pair_cl = fb2.pair_core_v2(
        model.backbone, batch.x, batch.edge_attr, layout["flat_index"],
        mask, graph, source, target, spatial, delta_cl, precision_mode,
    )
    l1 = ((gap.view(-1) - (batch.y - mean) / std).abs() * batch.valid_mol.float()).sum() / batch.valid_mol.float().sum().clamp_min(1)
    ce, _ = fb2.sync_free_molecule_ce(
        fb2.pair_logits_cl(model, pair_cl, consts), bins, pmask, batch.valid_mol, consts["g"], size
    )
    return l1 + lambda_denoise * ce


def _run_stage_step_orig(stage: str, model, m1, batch, lambda_denoise: float = 0.1):
    mask = batch.execution_layout["mask"]
    dense_pos = sidecar.dense_positions(batch)
    g, i, j = sidecar.pair_index(batch)
    _, bins = sidecar.true_bins(batch, g, i, j, dense=dense_pos)
    mean, std = NORM_500K
    if stage == "m1":
        _, pair = model(batch)
        loss, _ = models.molecule_mean_ce(model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return loss
    if stage == "m2":
        dist = torch.cdist(dense_pos, dense_pos) * batch.valid_mol[:, None, None]
        gap, pair = model(batch, delta=model.dist_in(dist, mask))
        l1 = ((gap.float() - (batch.y - mean) / std).abs() * batch.valid_mol.float()).sum() / batch.valid_mol.float().sum().clamp_min(1)
        ce, _ = models.molecule_mean_ce(model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return l1 + 0.5 * ce
    idx_all = sidecar.pair_index(batch, only_valid=False)
    probs = full_tgt.m1_logits(m1, batch, idx_all).softmax(-1)
    delta = model.dist_in(probs, mask, idx_all)
    gap, pair = model(batch, delta=delta)
    l1 = ((gap.float() - (batch.y - mean) / std).abs() * batch.valid_mol.float()).sum() / batch.valid_mol.float().sum().clamp_min(1)
    ce, _ = models.molecule_mean_ce(model.logits(pair, g, i, j), bins, g, batch.num_graphs)
    return l1 + lambda_denoise * ce


def run_gpu_suite() -> dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    store = load_polar_store_prefix("cuda", max_rows=16_000)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    order = np.argsort(sizes, kind="stable")

    # Select clean training-only rows around width 18-21 for B=256 timing and widest available for VRAM test.
    idx_w20 = np.where((sizes >= 17) & (sizes <= 21))[0][:256]
    if len(idx_w20) < 256:
        idx_w20 = order[-512:-256]
    rows_256 = np.sort(idx_w20)
    rows_wide = np.sort(order[-512:])  # widest 512 polar-H molecules in [0, 16000)
    assert_train_only(rows_256)
    assert_train_only(rows_wide)

    m1, m2, c1 = build_models(device, load_500k=True)
    m1.requires_grad_(False)
    out = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        bf16_supported=torch.cuda.is_bf16_supported(),
        rows_256_max_width=int(sizes[rows_256].max()),
        rows_wide_max_width=int(sizes[rows_wide].max()),
    )

    # 1. Numerical parity (dropout off, FP32 eager ref vs v2 fp32/bf16/fp16/fp16_fp32res)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parity = {}
    arange64 = torch.arange(64, device=device)
    rows64 = rows_256[:64]
    batch64 = full_tgt.make_batch(store, rows64, arange64, include_geometry=True)
    for stage, net in (("m1", m1), ("m2", m2), ("c1", c1)):
        if stage == "m1":
            m1.requires_grad_(True)
        net.eval()
        m1.eval()
        net.zero_grad(set_to_none=True)
        loss_ref = _run_stage_step_orig(stage, net, m1, batch64)
        loss_ref.backward()
        g_ref = grad_vector(net)

        stage_p = {}
        for mode in ("fp32", "bf16", "fp16", "fp16_fp32res"):
            net.zero_grad(set_to_none=True)
            b = full_tgt.make_batch(store, rows64, arange64, include_geometry=True)
            loss_c = _run_stage_step_v2(stage, net, m1, b, mode, m1_precision="fp32")
            if mode in ("fp16", "fp16_fp32res"):
                scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
                scaler.scale(loss_c).backward()
                scaler.unscale_(torch.optim.SGD(net.parameters(), lr=1e-3))
            else:
                loss_c.backward()
            g_c = grad_vector(net)
            stage_p[mode] = dict(
                loss_ref=round(loss_ref.item(), 6),
                loss_cand=round(loss_c.item(), 6),
                loss_abs=round(abs(loss_c.item() - loss_ref.item()), 6),
                finite=bool(torch.isfinite(g_c).all().item()),
                **{k: round(v, 6) for k, v in grad_metrics(g_ref, g_c).items()},
            )
        if stage == "c1":
            # Also check frozen-M1 BF16 / FP16 probs drift + C1 grad parity
            for m1_mode in ("bf16", "fp16"):
                net.zero_grad(set_to_none=True)
                b = full_tgt.make_batch(store, rows64, arange64, include_geometry=True)
                consts = fb2.pair_constants_cached(64, b.execution_layout["max_nodes"], device)
                p_ref = fb2.frozen_m1_probs_v2(m1, b, consts, precision_mode="fp32")
                p_half = fb2.frozen_m1_probs_v2(m1, b, consts, precision_mode=m1_mode)
                loss_c = _run_stage_step_v2("c1", net, m1, b, "bf16" if m1_mode == "bf16" else "fp32", m1_precision=m1_mode)
                loss_c.backward()
                g_c = grad_vector(net)
                stage_p[f"frozen_m1_{m1_mode}"] = dict(
                    prob_max_abs=round((p_half - p_ref).abs().max().item(), 6),
                    prob_mae=round((p_half - p_ref).abs().mean().item(), 6),
                    **{k: round(v, 6) for k, v in grad_metrics(g_ref, g_c).items()},
                )
        if stage == "m1":
            m1.requires_grad_(False)
        parity[stage] = stage_p
    out["gpu_parity"] = parity

    # 2. Step speed & peak VRAM (B=256, TF32 on for RTX 5060 Ampere+ realistic baseline)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    arange256 = torch.arange(256, device=device)
    timing = {}

    def bench_fn(fn, warmup: int = 8, iters: int = 30) -> dict:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        return dict(
            ms_step=round(ms, 2),
            peak_alloc_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            peak_res_gb=round(torch.cuda.max_memory_reserved(device) / 1e9, 3),
        )

    for stage, net in (("m1", m1), ("m2", m2), ("c1", c1)):
        if stage == "m1":
            m1.requires_grad_(True)
        net.train()
        m1.train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True)
        stage_t = {}

        # Original eager (models.py + per-step check_step_finite sync)
        def step_orig():
            b = full_tgt.make_batch(store, rows_256, arange256, include_geometry=True)
            opt.zero_grad(set_to_none=True)
            loss = _run_stage_step_orig(stage, net, m1, b)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(tuple(net.parameters()), 1.0, foreach=True)
            full_tgt.check_step_finite(loss, gn, 1, 1)
            opt.step()

        stage_t["orig_eager_tf32"] = bench_fn(step_orig)

        # v1 fast_backbone eager FP32 & FP16 (for apples-to-apples vs v2)
        for v1_fp16 in (False, True):
            fast_backbone.enable(None, fp16=False)  # forward only; handle amp manually
            label = "v1_fp16_fp32res" if v1_fp16 else "v1_fp32"
            scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10) if v1_fp16 else None

            def step_v1(use_fp16=v1_fp16, sc=scaler):
                b = full_tgt.make_batch(store, rows_256, arange256, include_geometry=True)
                opt.zero_grad(set_to_none=True)
                fast_backbone._FP16 = use_fp16
                loss = _run_stage_step_orig(stage, net, m1, b)
                if sc is not None:
                    sc.scale(loss).backward()
                    sc.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(tuple(net.parameters()), 1.0, foreach=True)
                    sc.step(opt)
                    sc.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(tuple(net.parameters()), 1.0, foreach=True)
                    opt.step()

            stage_t[label] = bench_fn(step_v1)
            fast_backbone.disable()

        # v2 sync-free modes (FP32, BF16 true-res, FP16 true-res, and C1+frozen-M1 BF16)
        modes = [("v2_fp32_syncfree", "fp32", "fp32"), ("v2_bf16_trueres", "bf16", "fp32"),
                 ("v2_fp16_trueres", "fp16", "fp32")]
        if stage == "c1":
            modes.append(("v2_bf16_trueres_m1bf16", "bf16", "bf16"))
        for label, pmode, m1mode in modes:
            checker = fb2.DeferredFiniteChecker(check_every=50)
            scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10) if pmode == "fp16" else None

            def step_v2(pm=pmode, m1m=m1mode, sc=scaler, chk=checker):
                b = full_tgt.make_batch(store, rows_256, arange256, include_geometry=True)
                opt.zero_grad(set_to_none=True)
                loss = _run_stage_step_v2(stage, net, m1, b, pm, m1_precision=m1m)
                if sc is not None:
                    sc.scale(loss).backward()
                    sc.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(tuple(net.parameters()), 1.0, foreach=True)
                    sc.step(opt)
                    sc.update()
                else:
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(tuple(net.parameters()), 1.0, foreach=True)
                    chk.record(loss, gn)
                    chk.maybe_check(1, 1)
                    opt.step()

            stage_t[label] = bench_fn(step_v2)

        base_ms = stage_t["orig_eager_tf32"]["ms_step"]
        for k, v in stage_t.items():
            v["speedup_vs_orig"] = round(base_ms / max(v["ms_step"], 1e-6), 2)
        if stage == "m1":
            m1.requires_grad_(False)
        timing[stage] = stage_t
    out["gpu_step_bench_b256"] = timing

    # 3. Wide-batch VRAM benchmark (B=512 wide polar-H: single batch vs w>=21 2x micro-batch split)
    arange512 = torch.arange(512, device=device)
    c1.train()
    opt_w = torch.optim.AdamW(c1.parameters(), lr=1e-4, fused=True)
    wide_res = {}
    for pmode in ("fp32", "bf16"):
        def step_full(pm=pmode):
            b = full_tgt.make_batch(store, rows_wide, arange512, include_geometry=True)
            opt_w.zero_grad(set_to_none=True)
            loss = _run_stage_step_v2("c1", c1, m1, b, pm, m1_precision=pm)
            loss.backward()
            opt_w.step()

        def step_micro2(pm=pmode):
            opt_w.zero_grad(set_to_none=True)
            parts = fb2.micro_batch_parts(rows_wide, width=int(sizes[rows_wide].max()), width_threshold=21, micro_splits=2)
            sbs = [full_tgt.make_batch(store, p, arange512[:len(p)], include_geometry=True) for p in parts]
            ws = fb2.exact_microbatch_weights([sb.valid_mol for sb in sbs])
            for sb, w in zip(sbs, ws):
                loss = _run_stage_step_v2("c1", c1, m1, sb, pm, m1_precision=pm)
                (loss * w).backward()
            opt_w.step()

        try:
            wide_res[f"{pmode}_single_b512"] = bench_fn(step_full, warmup=3, iters=10)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            wide_res[f"{pmode}_single_b512"] = {"oom": True}
        wide_res[f"{pmode}_micro2_b256x2"] = bench_fn(step_micro2, warmup=3, iters=10)
    out["wide_batch_vram_b512"] = wide_res

    # 4. Fixed CUDA-graph staged warmup vs old interleaved capture_all (6 buckets, M2 B=128)
    cuda_graph_res = {}
    try:
        # Build lightweight 6-bucket packs from training rows [0, 1536)
        b_size = 128
        rows_list = [order[k * b_size:(k + 1) * b_size] for k in range(12)]
        # Make sure each of 6 distinct widths appears >=2 times
        unique_rows_list = []
        for idx in (0, 2, 4, 6, 8, 10):
            unique_rows_list.append(rows_list[idx])
            unique_rows_list.append(rows_list[idx + 1])

        class MiniRunner:
            def __init__(self, net):
                self.model = net
                self.params = tuple(net.parameters())
                self.optimizer = torch.optim.AdamW(self.params, lr=1e-4, fused=True)
                self.cfg = dict(clip=1.0, ema=0.999, noise_nu=1.0, noise_sigma=0.15, noise_normalize=True, lambda_denoise=0.5)
                self.task = SimpleNamespace(model=net, cfg=self.cfg, norm=NORM_500K)
            def step(self, *a, **kw):
                pass
            def state(self):
                return {}

        # Build Packs directly from Packed325MStore batches (no sidecar Cohort needed)
        caps = {}
        static_map = {}
        batch_objs = {}
        arange128 = torch.arange(b_size, device=device)
        for n, r in enumerate(unique_rows_list):
            b = full_tgt.make_batch(store, r, arange128, include_geometry=True)
            key = (b_size, int(b.execution_layout["max_nodes"]))
            static_map[n] = key
            caps[key] = max(caps.get(key, 1), int(b.edge_index.shape[1]))
            batch_objs[n] = b
        constants = {k: static_step.pair_constants(*k, device) for k in caps}
        pack_dict = {n: static_step.make_pack(batch_objs[n], caps[static_map[n]], constants[static_map[n]], device)
                     for n in static_map}
        packs = SimpleNamespace(static=static_map, caps=caps, constants=constants, packs=pack_dict)

        for mode_name in ("old_interleaved", "v2_staged"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            runner = MiniRunner(m2)
            ss = static_step.StaticStep(runner, "m2", packs, capture=True, compiled=False)
            if mode_name == "old_interleaved":
                ss.capture_all()
            else:
                fb2.capture_all_staged(ss)
            peak_alloc = torch.cuda.max_memory_allocated(device) / 1e9
            peak_res = torch.cuda.max_memory_reserved(device) / 1e9
            # Time 30 graph replays on widest bucket
            widest_b = max(ss.buckets.values(), key=lambda b: b["inputs"]["mask"].shape[1])
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(30):
                widest_b["graph"].replay()
            torch.cuda.synchronize(device)
            replay_ms = (time.perf_counter() - t0) * 1000.0 / 30
            cuda_graph_res[mode_name] = dict(
                buckets=len(ss.buckets),
                capture_s=round(ss.stats["capture_seconds"], 2),
                peak_alloc_gb=round(peak_alloc, 3),
                peak_res_gb=round(peak_res, 3),
                widest_replay_ms=round(replay_ms, 2),
            )
            del ss, runner
    except Exception as exc:
        cuda_graph_res["error"] = repr(exc)
    out["cuda_graph_capture"] = cuda_graph_res

    # 5. Shared-M1 3-member ensemble inference benchmark (2,048 train rows from shard 0)
    x0, e0, b0, xp0, ep0, y0 = load_shard0_packed(2048)
    members = [c1, c1, c1]  # 3 C1 back-end calls sharing 1 frozen M1 (same compute as 3 indep-M2 members)

    # Baseline: 3 separate runs (each re-runs M1 K=8 times = 24 M1 passes + 24 C1 passes)
    t0 = time.perf_counter()
    sep_preds = []
    for _ in range(3):
        pm, _, _ = fpi.shared_m1_ensemble_predict(
            m1, [c1], x0, e0, b0, xp0, ep0, NORM_500K,
            k=8, batch_size=256, device=device, seed=0, precision_mode="fp32", tf32=False,
        )
        sep_preds.append(pm[0])
    torch.cuda.synchronize(device)
    sep_k8_ms = (time.perf_counter() - t0) * 1000.0 / 2048
    sep_ens = torch.stack(sep_preds).mean(0)

    # Shared-M1 K=8 FP32 (8 M1 passes + 24 C1 passes; deterministic seed 0 -> exact match!)
    _, sh_k8_fp32, sh_k8_fp32_ms = fpi.shared_m1_ensemble_predict(
        m1, members, x0, e0, b0, xp0, ep0, NORM_500K,
        k=8, batch_size=256, device=device, seed=0, precision_mode="fp32", tf32=False,
    )
    # Shared-M1 K=8 BF16 + TF32
    _, sh_k8_bf16, sh_k8_bf16_ms = fpi.shared_m1_ensemble_predict(
        m1, members, x0, e0, b0, xp0, ep0, NORM_500K,
        k=8, batch_size=256, device=device, seed=0, precision_mode="bf16", tf32=True,
    )
    # Shared-M1 K=1 FP32 (1 M1 pass + 3 C1 passes)
    _, sh_k1_fp32, sh_k1_fp32_ms = fpi.shared_m1_ensemble_predict(
        m1, members, x0, e0, b0, xp0, ep0, NORM_500K,
        k=1, batch_size=256, device=device, seed=0, precision_mode="fp32", tf32=False,
    )
    # Shared-M1 K=1 BF16 + TF32
    _, sh_k1_bf16, sh_k1_bf16_ms = fpi.shared_m1_ensemble_predict(
        m1, members, x0, e0, b0, xp0, ep0, NORM_500K,
        k=1, batch_size=256, device=device, seed=0, precision_mode="bf16", tf32=True,
    )

    out["inference_3member_2048rows"] = dict(
        separate_k8_fp32=dict(ms_mol=round(sep_k8_ms, 3), speedup=1.0),
        shared_m1_k8_fp32=dict(
            ms_mol=round(sh_k8_fp32_ms, 3),
            speedup=round(sep_k8_ms / max(sh_k8_fp32_ms, 1e-6), 2),
            max_abs_meV=round((sh_k8_fp32 - sep_ens).abs().max().item() * 1000, 6),
        ),
        shared_m1_k8_bf16_tf32=dict(
            ms_mol=round(sh_k8_bf16_ms, 3),
            speedup=round(sep_k8_ms / max(sh_k8_bf16_ms, 1e-6), 2),
            mean_abs_diff_meV=round((sh_k8_bf16 - sh_k8_fp32).abs().mean().item() * 1000, 3),
        ),
        shared_m1_k1_fp32=dict(
            ms_mol=round(sh_k1_fp32_ms, 3),
            speedup=round(sep_k8_ms / max(sh_k1_fp32_ms, 1e-6), 2),
            mean_abs_diff_vs_k8_meV=round((sh_k1_fp32 - sh_k8_fp32).abs().mean().item() * 1000, 3),
        ),
        shared_m1_k1_bf16_tf32=dict(
            ms_mol=round(sh_k1_bf16_ms, 3),
            speedup=round(sep_k8_ms / max(sh_k1_bf16_ms, 1e-6), 2),
            mean_abs_diff_vs_k1_fp32_meV=round((sh_k1_bf16 - sh_k1_fp32).abs().mean().item() * 1000, 3),
        ),
    )
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "cpu":
        report = dict(
            mode="cpu",
            polar_h_vectorized_50k=check_polar_h_vectorized(50_000),
            cpu_f64_parity=check_cpu_f64_parity(),
        )
        atomic_json(args.out / "cpu_report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        assert report["polar_h_vectorized_50k"]["bit_exact"], "polar_h_2d_fast mismatch!"
        for k, v in report["cpu_f64_parity"].items():
            limit = 1e-11 if k == "c1_microbatch_2x_f64" else 1e-6
            assert v["rel_norm"] < limit, f"CPU parity failed on {k}: {v}"
        return 0

    report = dict(mode="gpu", **run_gpu_suite())
    atomic_json(args.out / "gpu_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
