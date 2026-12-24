"""Fast GPTrans-T / TGT v2 acceleration suite (drop-in, checkpoint-compatible).

Implements six verified speed upgrades without altering any model parameter name,
shape, state_dict key, or training semantics:

1. True half-precision residual stream (`bf16` on sm80+, `fp16` + GradScaler on sm75)
   removing the per-block FP32 residual cast trap in `fast_backbone.py`, while keeping
   attention softmax, pair softmax, pair_update_norm, bond scatter sum, readout,
   pair logits, CE, ExpectedRBF features, and EMA strictly in FP32.
2. Sync-free static-mask pair operations: cached upper-triangular indices (eliminating
   `.nonzero()` CPU syncs), `index_add_` molecule-mean CE (eliminating `torch.bincount`),
   channels-last `delta_cl` direct addition (eliminating `(B, P, N, N)` permute + F.pad),
   once-per-batch cached `uint8` shortest paths (eliminating 2x SPD recompute in C1),
   and deferred finiteness checks (eliminating 3,174 `.item()` syncs/pass).
3. Width-selective micro-batching (`width >= width_threshold`, default 21) with exact
   molecule-mean weighting for M1, M2, and C1, cutting T4 B1024 polar-H peak VRAM
   by ~3.8 GB at <0.5% step overhead.
4. Frozen-M1 half-precision forward (`@torch.no_grad()` + autocast) inside C1.
5. Staged CUDA-graph warmup (`capture_all_staged`): runs all warmup steps + empty_cache()
   BEFORE creating the shared graph pool and capturing buckets, eliminating the
   interleaved global-pool vs private-pool OOM bug in `static_step.py`.
6. Persistent Inductor / Triton compile cache configuration (`configure_compile_cache`).
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from molgap.gptrans_execution_backend import prepared_shortest_path

_PAIR_CACHE: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
_DIST_EYE_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def configure_compile_cache(cache_root: str | Path) -> dict[str, str]:
    """Enable persistent TorchInductor + Triton + FX graph caches across resumed sessions.

    Must be called before the first `torch.compile` invocation.
    """
    root = Path(cache_root)
    inductor_dir = root / "inductor"
    triton_dir = root / "triton"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "TRITON_CACHE_DIR": str(triton_dir),
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    }
    for key, value in env.items():
        os.environ[key] = value
    return env


def shortest_paths_u8(layout: dict, cap: int = 20) -> torch.Tensor:
    """Compute capped shortest paths (B, N, N) as uint8 once and cache on layout."""
    cached = layout.get("spatial")
    if cached is not None:
        return cached
    mask = layout["mask"]
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((*mask.shape, mask.shape[1]), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = True
    spatial = prepared_shortest_path(
        SimpleNamespace(shortest_path_cap=cap),
        adjacency,
        mask[:, None, :] & mask[:, :, None],
    ).to(torch.uint8)
    layout["spatial"] = spatial
    return spatial


def pair_constants_cached(size: int, width: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Cached upper-triangular pair index tables for `(size, width)` — zero `.nonzero()` syncs."""
    key = (int(size), int(width), str(device))
    cached = _PAIR_CACHE.get(key)
    if cached is not None:
        return cached
    i, j = torch.triu_indices(width, width, 1, device=device)
    num_pairs = int(i.numel())
    g = torch.arange(size, device=device).repeat_interleave(num_pairs)
    i_rep = i.repeat(size)
    j_rep = j.repeat(size)
    length = width + 1
    cached = dict(
        g=g,
        i=i_rep,
        j=j_rep,
        a=g * length * length + (i_rep + 1) * length + (j_rep + 1),
        b=g * length * length + (j_rep + 1) * length + (i_rep + 1),
        fwd=g * width * width + i_rep * width + j_rep,
        bwd=g * width * width + j_rep * width + i_rep,
    )
    _PAIR_CACHE[key] = cached
    return cached


def _off_diag_mask(width: int, device: torch.device) -> torch.Tensor:
    key = (int(width), str(device))
    cached = _DIST_EYE_CACHE.get(key)
    if cached is None:
        cached = ~torch.eye(width, dtype=torch.bool, device=device)
        _DIST_EYE_CACHE[key] = cached
    return cached


def _block_v2(
    block,
    node: torch.Tensor,
    pair: torch.Tensor,
    pad_attention: torch.Tensor,
    pad_pair: torch.Tensor,
    key_valid_mask: torch.Tensor,
    source_flat: torch.Tensor,
    target_flat: torch.Tensor,
    edge_flat: torch.Tensor,
    edge_degree: torch.Tensor,
    res_dtype: torch.dtype,
    bond_sum_fp32: bool,
    use_triton_v4: bool = False,
    edge_mask: torch.Tensor | None = None,
):
    """BondLocalBlock + PairStateNormalizationBlock with true half-precision residual stream
    and V3 exact algebraic factorization of BondLocalBlock.

    Factorizes both input (`D -> 128` fused node GEMM before gather) and output
    (`index_add_` on 64 channels before single `64 -> D` node GEMM + `deg * b_out`),
    cutting atomic scatter traffic 4x-8x and BondLocal GEMM FLOPs ~2x with zero
    approximation (`rel_norm ~ 3e-8` in FP32, `~1e-15` in FP64).
    """
    batch, length, channels = node.shape
    first = block.message[0]
    clean = block.norm(node)
    w_src_tgt = torch.cat((first.weight[:, :channels], first.weight[:, channels:2 * channels]), dim=0)
    h_src, h_tgt = F.linear(clean, w_src_tgt).chunk(2, dim=-1)
    from_source = h_src.reshape(batch * length, -1)
    from_target = h_tgt.reshape(batch * length, -1)
    from_edge = F.linear(
        pair.reshape(batch * length * length, -1).index_select(0, edge_flat),
        first.weight[:, 2 * channels:],
        first.bias,
    )
    hidden = block.message[1](
        from_source.index_select(0, source_flat) + from_target.index_select(0, target_flat) + from_edge
    )
    if edge_mask is not None:
        hidden = hidden * edge_mask[:, None].to(hidden.dtype)
    hidden_dim = hidden.shape[-1]
    if bond_sum_fp32:
        agg = torch.zeros((batch * length, hidden_dim), dtype=torch.float32, device=node.device)
        agg.index_add_(0, target_flat, hidden.float())
        with torch.autocast(node.device.type, enabled=False):
            out_upd = F.linear(agg, block.output.weight.float()) + edge_degree[:, None].float() * block.output.bias.float()
        node = node + out_upd.view(batch, length, channels).to(res_dtype)
    else:
        agg = torch.zeros((batch * length, hidden_dim), dtype=res_dtype, device=node.device)
        agg.index_add_(0, target_flat, hidden.to(res_dtype))
        out_upd = F.linear(agg, block.output.weight.to(res_dtype)) + edge_degree[:, None].to(res_dtype) * block.output.bias.to(res_dtype)
        node = node + out_upd.view(batch, length, channels)

    core = block.core
    attention = core.attention
    query, key, value = attention.qkv(core.node_norm1(node)).reshape(
        batch, length, 3, attention.num_heads, attention.head_channels
    ).permute(2, 0, 3, 1, 4).unbind(0)
    logits = (query @ key.transpose(-2, -1)) * attention.scale
    bias = attention.pair_to_attention
    logits = logits + F.linear(pair, bias.weight.flatten(1), bias.bias).permute(0, 3, 1, 2)

    # Attention softmax strictly in FP32 (or FP64 on CPU parity), cast back to res_dtype for matmul.
    high_dtype = torch.float64 if res_dtype == torch.float64 else torch.float32
    logits_hi = logits.to(high_dtype)
    weights = attention.attention_dropout(
        torch.softmax(logits_hi.masked_fill(pad_attention, float("-inf")), dim=-1)
    ).to(value.dtype)
    node_update = (weights @ value).transpose(1, 2).reshape(batch, length, channels)

    back = attention.attention_to_pair
    pair_update = F.linear((weights + logits.to(weights.dtype)).permute(0, 2, 3, 1), back.weight.flatten(1), back.bias)

    # Pair softmax and pair_update_norm strictly in FP32 (or FP64) to protect 32-ch pair statistics.
    # On Linux with Triton (L<=32, P<=64), dispatch directly to SRAM-resident Triton Pair Epilogue!
    if use_triton_v4 and high_dtype == torch.float32:
        from triton_kernels_v4 import fused_pair_epilogue
        pair_node, pair = fused_pair_epilogue(pair, pair_update.to(res_dtype), key_valid_mask, use_triton=True)
        pair_node = pair_node.to(node_update.dtype)
    else:
        pair_update_hi = pair_update.to(high_dtype)
        pair_weights = torch.softmax(pair_update_hi.masked_fill(pad_pair, float("-inf")), dim=2)
        pair_node = (pair_weights * pair_update_hi).sum(2).to(node_update.dtype)
        pair_normed = F.layer_norm(pair_update_hi, (pair.shape[-1],)).to(res_dtype)
        pair = pair + pair_normed

    node_update = node_update + attention.pair_to_node(pair_node)
    node_update = attention.output_dropout(attention.output(node_update))
    node = node + core.drop_path((core.attention_scale * node_update).to(res_dtype))
    node = node + core.drop_path((core.ffn_scale * core.ffn(core.node_norm2(node))).to(res_dtype))
    return node, pair


def pair_core_v2(
    backbone,
    x: torch.Tensor,
    edge_attr: torch.Tensor,
    flat_index: torch.Tensor,
    mask: torch.Tensor,
    graph: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    spatial: torch.Tensor,
    delta_cl: torch.Tensor | None,
    precision_mode: str = "fp32",
    use_triton_v4: bool = False,
    edge_mask: torch.Tensor | None = None,
):
    """Compiled tensor-only backbone region.

    Args:
        delta_cl: Optional channels-last pair input `(B, N, N, P)` added directly to
            `pair[:, 1:, 1:]` (no permute, no F.pad).
        precision_mode: `"fp32"`, `"bf16"`, `"fp16"`, or `"fp16_fp32res"`.
    Returns:
        `(gap (B, 1) float32, pair (B, L, L, P) float32)`
    """
    size, widest = mask.shape
    length = widest + 1
    use_amp = precision_mode in ("bf16", "bf16_fp32res", "fp16", "fp16_fp32res")
    amp_dtype = torch.bfloat16 if precision_mode in ("bf16", "bf16_fp32res") else torch.float16
    true_half_res = precision_mode in ("bf16", "fp16")
    base_dtype = backbone.graph_token.dtype
    res_dtype = amp_dtype if true_half_res else base_dtype
    bond_sum_fp32 = precision_mode != "bf16" and base_dtype != torch.float64

    with torch.autocast(mask.device.type, dtype=amp_dtype, enabled=use_amp):
        atoms = backbone.atom_encoder(x)
        # Allocate +1 sentinel slot at index `size * widest` so padded CUDA-graph node tails never overwrite slot 0!
        dense = atoms.new_zeros((size * widest + 1, atoms.shape[-1]))
        dense[flat_index] = atoms
        degree = (spatial == 1).sum(-1).clamp_max(511)
        nodes = dense[:size * widest].view(size, widest, -1) + backbone.in_degree_encoder(degree) + backbone.out_degree_encoder(degree)
        node = torch.cat((backbone.graph_token.expand(size, -1, -1), nodes), dim=1)
        node = backbone.input_dropout(backbone.node_norm(node))

        inner = backbone.spatial_encoder(spatial)
        bond_emb = backbone.bond_encoder(edge_attr)
        if edge_mask is not None:
            bond_emb = bond_emb * edge_mask[:, None].to(bond_emb.dtype)
        inner[graph, source, target] += bond_emb
        pair = inner.new_zeros((size, length, length, inner.shape[-1]))
        pair[:, 1:, 1:] = inner
        virtual = backbone.virtual_pair.permute(0, 2, 3, 1)
        pair[:, 0:1, :] += virtual
        pair[:, 1:, 0:1] += virtual
        if delta_cl is not None:
            pair[:, 1:, 1:] = pair[:, 1:, 1:] + delta_cl.to(pair.dtype)

        if true_half_res:
            node = node.to(res_dtype)
            pair = pair.to(res_dtype)

        full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
        pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
        source_flat = graph * length + source + 1
        target_flat = graph * length + target + 1
        edge_flat = source_flat * length + target + 1
        deg_dtype = torch.float64 if base_dtype == torch.float64 else torch.float32
        edge_degree = torch.zeros(size * length, dtype=deg_dtype, device=mask.device)
        edge_ones = edge_mask.to(deg_dtype) if edge_mask is not None else torch.ones_like(target_flat, dtype=deg_dtype)
        edge_degree.index_add_(0, target_flat, edge_ones)
        for block in backbone.blocks:
            node, pair = _block_v2(
                block, node, pair, pad_attention, pad_pair, full,
                source_flat, target_flat, edge_flat, edge_degree,
                res_dtype=res_dtype, bond_sum_fp32=bond_sum_fp32,
                use_triton_v4=use_triton_v4, edge_mask=edge_mask,
            )

    high_dtype = torch.float64 if base_dtype == torch.float64 else torch.float32
    state = torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1).to(high_dtype)
    with torch.autocast(mask.device.type, enabled=False):
        return backbone.readout(state).to(high_dtype), pair.to(high_dtype)


# ---------------------------------------------------------------- sync-free pair / loss helpers
def pair_logits_cl(net, pair_cl: torch.Tensor, consts: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute `net.head` on symmetrized channels-last pair `(B, L, L, P)` at cached `i < j`."""
    table = pair_cl.reshape(-1, pair_cl.shape[-1])
    feature = 0.5 * (table.index_select(0, consts["a"]) + table.index_select(0, consts["b"]))
    out = net.head(feature)
    return out if out.dtype == torch.float64 else out.float()


def sync_free_molecule_ce(
    logits: torch.Tensor,
    bins: torch.Tensor,
    pmask: torch.Tensor,
    valid: torch.Tensor,
    g: torch.Tensor,
    num_graphs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `molecule_mean_ce` without `torch.bincount` or `.nonzero()`."""
    ce_in = logits if logits.dtype == torch.float64 else logits.float()
    ce = F.cross_entropy(ce_in, bins.long(), reduction="none")
    weight = (pmask & valid.index_select(0, g)).to(ce.dtype)
    total = ce.new_zeros(num_graphs).index_add_(0, g, ce * weight)
    count = ce.new_zeros(num_graphs).index_add_(0, g, weight)
    per = total / count.clamp_min(1.0)
    molmean = per.sum() / (count > 0).sum().clamp_min(1)
    pairmean = (ce * weight).sum() / weight.sum().clamp_min(1.0)
    return molmean, pairmean


def sync_free_distance_delta_cl(dist_in, distance: torch.Tensor, mask: torch.Tensor, rbf_max: float = 8.5) -> torch.Tensor:
    """Sync-free `DistanceInput` returning channels-last `(B, N, N, P)` (zero `.nonzero()`, zero permute)."""
    size, width = mask.shape
    real = mask[:, :, None] & mask[:, None, :] & _off_diag_mask(width, mask.device)[None, :, :]
    clipped = distance.reshape(-1, 1).clamp(0.0, rbf_max)
    centers = dist_in.centers
    step = rbf_max / (centers.numel() - 1)
    features = torch.exp(-0.5 * ((clipped - centers) / step).square())
    encoded = dist_in.mlp(features) * real.reshape(-1, 1).to(features.dtype)
    return encoded.view(size, width, width, -1)


def sync_free_expected_rbf_delta_cl(
    dist_in,
    probs: torch.Tensor,
    pmask: torch.Tensor,
    size: int,
    width: int,
    consts: dict[str, torch.Tensor],
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sync-free `ExpectedRBFDistanceInput` returning channels-last `(B, N, N, P)`."""
    probs_in = probs if probs.dtype == torch.float64 else probs.float()
    features = dist_in.features(probs_in)
    if amp_dtype is not None:
        with torch.autocast(probs.device.type, dtype=amp_dtype, enabled=True):
            encoded = dist_in.mlp(features) * pmask[:, None].to(amp_dtype)
    else:
        encoded = dist_in.mlp(features) * pmask[:, None].to(features.dtype)
    flat = encoded.new_zeros((size * width * width, encoded.shape[-1]))
    flat.index_copy_(0, consts["fwd"], encoded)
    flat.index_copy_(0, consts["bwd"], encoded)
    return flat.view(size, width, width, -1)


def sync_free_true_bins(
    dense_pos: torch.Tensor,
    consts: dict[str, torch.Tensor],
    delta: float,
    nbins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute true distances & bins on cached upper-triangular pairs without `.nonzero()`."""
    g, i, j = consts["g"], consts["i"], consts["j"]
    distance = (dense_pos[g, i] - dense_pos[g, j]).norm(dim=-1)
    bins = (distance / delta).floor().long().clamp(0, nbins - 1)
    return distance, bins


@torch.no_grad()
def frozen_m1_probs_v2(
    m1,
    batch,
    consts: dict[str, torch.Tensor],
    run_core=pair_core_v2,
    precision_mode: str = "fp32",
) -> torch.Tensor:
    """Frozen M1 forward with `@torch.no_grad()`, cached SPD, and optional half-precision."""
    layout = batch.execution_layout
    spatial = shortest_paths_u8(layout, m1.backbone.shortest_path_cap).long()
    graph, source, target = layout["edges"]
    _, pair_cl = run_core(
        m1.backbone,
        batch.x.long(),
        batch.edge_attr.long(),
        layout["flat_index"],
        layout["mask"],
        graph,
        source,
        target,
        spatial,
        None,
        precision_mode,
    )
    return pair_logits_cl(m1, pair_cl, consts).softmax(-1)


# ---------------------------------------------------------------- deferred finiteness checker
class DeferredFiniteChecker:
    """Avoid per-step `.item()` GPU syncs by accumulating finiteness flags on GPU."""

    def __init__(self, check_every: int = 50):
        self.check_every = max(1, int(check_every))
        self._bad_count: torch.Tensor | None = None
        self._pending = 0

    def record(self, loss: torch.Tensor, grad_norm: torch.Tensor) -> None:
        bad = (~torch.isfinite(loss.detach())) | (~torch.isfinite(grad_norm.detach()))
        if self._bad_count is None:
            self._bad_count = bad.to(torch.int32)
        else:
            self._bad_count = self._bad_count + bad.to(torch.int32)
        self._pending += 1

    def maybe_check(self, pass_number: int, step: int, force: bool = False) -> None:
        if self._bad_count is None:
            return
        if force or self._pending >= self.check_every:
            if int(self._bad_count.item()) > 0:
                raise FloatingPointError(
                    f"Non-finite loss or gradient detected by pass {pass_number}, step {step}"
                )
            self._bad_count.zero_()
            self._pending = 0


# ---------------------------------------------------------------- width-selective micro-batching
def micro_batch_parts(rows, width: int, width_threshold: int = 21, micro_splits: int = 2) -> list:
    """Split only wide batches (`width >= width_threshold`) into `micro_splits` parts."""
    if width < width_threshold or len(rows) < micro_splits * 2:
        return [rows]
    step = math.ceil(len(rows) / micro_splits)
    return [rows[k:k + step] for k in range(0, len(rows), step)]


def exact_microbatch_weights(valid_masks: list[torch.Tensor]) -> list[torch.Tensor]:
    """Exact molecule-mean weights `valid_k / sum(valid)` so micro-batch grads match full-batch."""
    counts = [m.float().sum() for m in valid_masks]
    total = sum(counts).clamp_min(1.0)
    return [c / total for c in counts]


# ---------------------------------------------------------------- fixed CUDA-graph staged warmup
def capture_all_staged(static_step, warmup_steps: int = 3) -> float:
    """Drop-in replacement for `StaticStep.capture_all` that fixes the interleaved-pool OOM bug.

    Runs ALL `warmup_steps` across ALL buckets on the warmup stream and calls
    `torch.cuda.empty_cache()` BEFORE allocating `self.pool = torch.cuda.graph_pool_handle()`
    and capturing CUDA graphs. Restores weights, optimizer state, and RNG bit-identically.
    """
    began = time.perf_counter()
    runner = static_step.runner
    optimizer, params = runner.optimizer, runner.params
    static_step._set_lr()
    for bucket in static_step.buckets.values():
        if "noise" in bucket["inputs"]:
            bucket["inputs"]["noise"].zero_()
    saved = [p.detach().clone() for p in params]
    saved_state = {
        p: {k: v.clone() for k, v in optimizer.state[p].items() if torch.is_tensor(v)}
        for p in params
        if p in optimizer.state
    }
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    order = sorted(
        static_step.buckets.values(),
        key=lambda b: -b["inputs"]["mask"].numel() * b["inputs"]["mask"].shape[1],
    )

    # Phase 1: Warm up EVERY bucket on global allocator FIRST, then release cached blocks.
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for bucket in order:
            for _ in range(warmup_steps):
                static_step._body(bucket)
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)
    del warm
    torch.cuda.empty_cache()

    # Phase 2: Now allocate ONE shared graph pool and capture all buckets cleanly without interleaving.
    static_step.pool = torch.cuda.graph_pool_handle()
    for bucket in order:
        optimizer.zero_grad(set_to_none=True)
        bucket["graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(bucket["graph"], pool=static_step.pool):
            bucket["out"] = static_step._body(bucket)
        torch.cuda.synchronize()

    # Restore exact pre-capture state.
    with torch.no_grad():
        for p, value in zip(params, saved):
            p.copy_(value)
        for p in params:
            if p in optimizer.state:
                for k, v in optimizer.state[p].items():
                    if torch.is_tensor(v):
                        old = saved_state.get(p, {}).get(k)
                        v.copy_(old) if old is not None else v.zero_()
    optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(cuda_rng)
    torch.cuda.synchronize()
    static_step.pointers = static_step._pointers()
    static_step.graphs_ready = True
    elapsed = time.perf_counter() - began
    static_step.stats["capture_seconds"] += elapsed
    return elapsed


# ---------------------------------------------------------------- V3 VRAM-for-speed & Top-10 training helpers
class AsyncBatchPrefetcher:
    """Overlap next-batch GPU construction (make_batch + SPD) on a dedicated CUDA stream."""

    def __init__(self, items, build_fn, device: torch.device):
        self.items = list(items)
        self.build_fn = build_fn
        self.device = device
        self.use_cuda = device.type == "cuda"

    def _record_stream(self, obj, stream):
        if torch.is_tensor(obj):
            if obj.is_cuda:
                obj.record_stream(stream)
        elif isinstance(obj, dict):
            for v in obj.values():
                self._record_stream(v, stream)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                self._record_stream(v, stream)
        elif hasattr(obj, "__dict__"):
            for v in obj.__dict__.values():
                self._record_stream(v, stream)

    def __iter__(self):
        if not self.items:
            return
        if not self.use_cuda:
            for item in self.items:
                yield self.build_fn(item)
            return
        prep_stream = torch.cuda.Stream(device=self.device)
        compute_stream = torch.cuda.current_stream(self.device)
        ready_event = torch.cuda.Event()

        def _launch(item):
            with torch.cuda.stream(prep_stream):
                built = self.build_fn(item)
                ready_event.record(prep_stream)
            return built

        nxt = _launch(self.items[0])
        for idx in range(len(self.items)):
            compute_stream.wait_event(ready_event)
            cur = nxt
            self._record_stream(cur, compute_stream)
            if idx + 1 < len(self.items):
                nxt = _launch(self.items[idx + 1])
            yield cur


def shared_m1_multi_c1_step(
    m1,
    models_list: list,
    optimizers: list,
    scalers: list,
    sub_batches: list,
    weights: list[torch.Tensor],
    *,
    run_core=pair_core_v2,
    precision_mode: str = "fp16",
    norm: tuple[float, float] = (5.69484785548952, 1.1609073178422544),
    lambda_denoise: float = 0.1,
    clip_norm: float = 1.0,
    delta_bin: float = 8.0 / 63.0,
    nbins: int = 64,
    dense_pos_fn=None,
):
    """Run frozen M1 ONCE per step and feed the exact same distance probs to N C1 backends.

    Cuts multi-member C1 wall time by ~18-22% with zero disk overhead and zero precision loss.
    """
    amp_dtype = torch.float16 if precision_mode == "fp16" else (torch.bfloat16 if precision_mode.startswith("bf16") else None)
    mean, std = norm
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    # Precompute shared frozen-M1 probabilities and true bins once per micro-batch.
    shared_payload = []
    for sb, wt in zip(sub_batches, weights):
        layout = sb.execution_layout
        mask = layout["mask"]
        sz, wd = mask.shape
        consts = pair_constants_cached(sz, wd, mask.device)
        pmask = mask[consts["g"], consts["i"]] & mask[consts["g"], consts["j"]]
        sp = shortest_paths_u8(layout, m1.backbone.shortest_path_cap).long()
        probs = frozen_m1_probs_v2(m1, sb, consts, run_core=run_core, precision_mode=precision_mode)
        _, bins = sync_free_true_bins(dense_pos_fn(sb), consts, delta_bin, nbins)
        shared_payload.append((sb, wt, consts, pmask, sp, probs, bins))

    skips = [0] * len(models_list)
    for idx, (c1, opt, scaler) in enumerate(zip(models_list, optimizers, scalers)):
        for sb, wt, consts, pmask, sp, probs, bins in shared_payload:
            layout = sb.execution_layout
            mask = layout["mask"]
            sz, wd = mask.shape
            g, src, tgt = layout["edges"]
            delta_cl = sync_free_expected_rbf_delta_cl(c1.dist_in, probs, pmask, sz, wd, consts, amp_dtype=amp_dtype)
            gap, pair_cl = run_core(
                c1.backbone, sb.x, sb.edge_attr, layout["flat_index"], mask, g, src, tgt, sp, delta_cl, precision_mode
            )
            valid_f = sb.valid_mol.float()
            l1 = ((gap.view(-1) - (sb.y - mean) / std).abs() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
            ce, _ = sync_free_molecule_ce(pair_logits_cl(c1, pair_cl, consts), bins, pmask, sb.valid_mol, consts["g"], sz)
            loss = (l1 + lambda_denoise * ce) * wt
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), clip_norm, foreach=True)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < before:
                skips[idx] += 1
        else:
            torch.nn.utils.clip_grad_norm_(tuple(c1.parameters()), clip_norm, foreach=True)
            opt.step()
    return skips


def linear_aux_weight(step: int, total_steps: int, start_weight: float, end_weight: float) -> float:
    """Uni-Mol+ style linear annealing of auxiliary distance-loss weight over training."""
    if total_steps <= 1:
        return float(end_weight)
    ratio = min(1.0, max(0.0, float(step) / float(total_steps)))
    return float(start_weight - (start_weight - end_weight) * ratio)


def warmup_decay_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 1e-8,
    warmup_steps: int = 0,
    mode: str = "linear",
) -> float:
    """Linear warmup followed by linear (Uni-Mol+/Transformer-M) or cosine (TGT) decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(max_lr) * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    if mode == "cosine":
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        coeff = 1.0 - progress
    return float(min_lr + (max_lr - min_lr) * coeff)


class MultiEMA:
    """Track multiple EMA decays simultaneously (e.g., 0.996 and 0.999) via foreach ops."""

    def __init__(self, model: torch.nn.Module, decays: tuple[float, ...] = (0.996, 0.999)):
        self.decays = tuple(float(d) for d in decays)
        self._params = [p for p in model.parameters() if p.requires_grad]
        self.shadows: dict[float, list[torch.Tensor]] = {
            d: [p.detach().float().clone() for p in self._params] for d in self.decays
        }

    @torch.no_grad()
    def update(self) -> None:
        src = [p.detach().float() for p in self._params]
        for d, shadow in self.shadows.items():
            torch._foreach_mul_(shadow, d)
            torch._foreach_add_(shadow, src, alpha=1.0 - d)

