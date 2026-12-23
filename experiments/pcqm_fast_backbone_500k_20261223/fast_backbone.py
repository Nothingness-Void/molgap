"""Opt-in fast forward of the accepted GPTrans-T PairNorm backbone inside TGTNet (FastGPTransV2's transforms).

Only the forward changes. Modules, parameters, state_dict keys and optimizer/EMA order stay the native ones: the two
1x1 convs and virtual_pair are viewed channels-last at call time. So stored M1/M2/C1 checkpoints load unchanged, and
checkpoints written in fast mode load in the original code.

enable(compile_backend=None, fp16=False) switches every TGTNet to this forward; disable() restores the original.
Import after `engine` (CUBLAS setting) with the neural-dist and exrbf experiment folders on sys.path (runtime.py).
"""
from types import SimpleNamespace

import engine
import models
import sidecar
import torch
from torch.nn import functional as F

from molgap.gptrans_execution_backend import prepared_shortest_path

_ORIGINAL = dict(forward=models.TGTNet.forward, make_batch=sidecar.Cohort.make_batch, step=engine.Engine.step,
                 state=engine.Engine.state, resume=engine.Engine.resume)
_RUN, _FP16 = None, False


def supply_registered_seed():
    """Since U6 (3d2333038) models.bare_backbone()'s recipe=None call raises, so the registered trainers cannot build a
    model. Supply the registered seed 42 (documented bit-identical to the old backbone) when no recipe is given;
    launchers that replace bare_backbone (polar_chain, seeded members) still override it."""
    original = models.construct_family_model
    models.construct_family_model = lambda recipe, state: original(recipe or SimpleNamespace(seed=42), state)


def shortest_paths(layout, cap=20):
    """Capped shortest paths (B, N, N) of a prepared layout, by the accepted bounded-reachability code."""
    mask = layout["mask"]
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((*mask.shape, mask.shape[1]), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = True
    return prepared_shortest_path(SimpleNamespace(shortest_path_cap=cap), adjacency, mask[:, None, :] & mask[:, :, None])


def _block(block, node, pair, pad_attention, pad_pair, source_flat, target_flat, edge_flat):
    """BondLocalBlock + PairStateNormalizationBlock("pair_update_norm") with node (B, L, C), pair (B, L, L, P)."""
    batch, length, channels = node.shape
    first = block.message[0]
    clean = block.norm(node)
    # Factored bond projection: project nodes once, then gather 64-wide rows instead of concatenating 2C + P.
    from_source = F.linear(clean, first.weight[:, :channels], first.bias).reshape(batch * length, -1)
    from_target = F.linear(clean, first.weight[:, channels:2 * channels]).reshape(batch * length, -1)
    from_edge = F.linear(pair.reshape(batch * length * length, -1).index_select(0, edge_flat),
                         first.weight[:, 2 * channels:])
    hidden = block.message[1](from_source.index_select(0, source_flat) + from_target.index_select(0, target_flat)
                              + from_edge)
    message = block.output(hidden).to(node.dtype)  # the bond sum stays FP32 under FP16
    update = node.new_zeros((batch * length, channels)).index_add_(0, target_flat, message)
    node = node + update.view(batch, length, channels)

    core = block.core
    attention = core.attention
    query, key, value = attention.qkv(core.node_norm1(node)).reshape(
        batch, length, 3, attention.num_heads, attention.head_channels).permute(2, 0, 3, 1, 4).unbind(0)
    logits = (query @ key.transpose(-2, -1)) * attention.scale
    bias = attention.pair_to_attention
    logits = logits + F.linear(pair, bias.weight.flatten(1), bias.bias).permute(0, 3, 1, 2)
    weights = attention.attention_dropout(torch.softmax(logits.masked_fill(pad_attention, float("-inf")), dim=-1))
    node_update = (weights @ value).transpose(1, 2).reshape(batch, length, channels)
    back = attention.attention_to_pair
    pair_update = F.linear((weights + logits).permute(0, 2, 3, 1), back.weight.flatten(1), back.bias)
    pair_weights = torch.softmax(pair_update.masked_fill(pad_pair, float("-inf")), dim=2)
    node_update = node_update + attention.pair_to_node((pair_weights * pair_update).sum(2))
    node_update = attention.output_dropout(attention.output(node_update))
    pair = pair + F.layer_norm(pair_update.to(pair.dtype), (pair.shape[-1],))
    node = node + core.drop_path(core.attention_scale * node_update.to(node.dtype))
    node = node + core.drop_path(core.ffn_scale * core.ffn(core.node_norm2(node)).to(node.dtype))
    return node, pair


def pair_core(backbone, x, edge_attr, flat_index, mask, graph, source, target, spatial, delta, fp16):
    """Tensor-only part of the backbone (the compiled region). Returns (gap (B, 1), final pair (B, L, L, P))."""
    size, widest = mask.shape
    length = widest + 1
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        atoms = backbone.atom_encoder(x)
        dense = atoms.new_zeros((size * widest, atoms.shape[-1]))
        dense[flat_index] = atoms
        degree = (spatial == 1).sum(-1).clamp_max(511)  # equals adjacency.sum(-1): these graphs have no self-loops
        nodes = dense.view(size, widest, -1) + backbone.in_degree_encoder(degree) + backbone.out_degree_encoder(degree)
        node = torch.cat((backbone.graph_token.expand(size, -1, -1), nodes), dim=1)
        node = backbone.input_dropout(backbone.node_norm(node))

        inner = backbone.spatial_encoder(spatial)
        inner[graph, source, target] += backbone.bond_encoder(edge_attr)
        pair = inner.new_zeros((size, length, length, inner.shape[-1]))
        pair[:, 1:, 1:] = inner
        virtual = backbone.virtual_pair.permute(0, 2, 3, 1)
        pair[:, 0:1, :] += virtual
        pair[:, 1:, 0:1] += virtual
        if delta is not None:  # the original adds it to the pair entering block 0, bond message included
            pair = pair + F.pad(delta.permute(0, 2, 3, 1), (0, 0, 1, 0, 1, 0))

        full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
        pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
        source_flat, target_flat = graph * length + source + 1, graph * length + target + 1
        edge_flat = source_flat * length + target + 1
        for block in backbone.blocks:
            node, pair = _block(block, node, pair, pad_attention, pad_pair, source_flat, target_flat, edge_flat)
    state = torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1)
    with torch.autocast("cuda", enabled=False):
        return backbone.readout(state), pair


def _drop_grad(parameter):
    parameter.grad = None


def _keep_unused_grads_none(net):
    """M1 trains only its pair logits. Eager autograd leaves the readout and the last block's node path at grad None;
    a compiled region fills zeros instead, which AdamW would weight-decay. Drop them as they accumulate."""
    last = net.backbone.blocks[-1].core
    for module in (net.backbone.readout, last.attention.output, last.attention.pair_to_node, last.node_norm2, last.ffn):
        for parameter in module.parameters():
            parameter.register_post_accumulate_grad_hook(_drop_grad)
    for parameter in (last.attention_scale, last.ffn_scale):
        parameter.register_post_accumulate_grad_hook(_drop_grad)
    net.__dict__["_unused_dropped"] = True


def forward(net, batch, delta=None):
    """TGTNet.forward: same returns, (gap (B,), pair (B, P, L, L)). `delta` is (B, P, N, N) as before."""
    if (_RUN is not pair_core and net.role == "m1" and "_unused_dropped" not in net.__dict__
            and net.backbone.readout[0].weight.requires_grad):  # a frozen front has no gradients to drop
        _keep_unused_grads_none(net)
    layout = batch.execution_layout
    spatial = layout.get("spatial")
    spatial = shortest_paths(layout, net.backbone.shortest_path_cap) if spatial is None else spatial.long()
    graph, source, target = layout["edges"]
    gap, pair = _RUN(net.backbone, batch.x.long(), batch.edge_attr.long(), layout["flat_index"], layout["mask"],
                     graph, source, target, spatial, delta, _FP16 and torch.is_grad_enabled())  # dev metrics stay FP32
    return gap.view(-1), pair.permute(0, 3, 1, 2)  # a view: TGTNet.logits permutes it back


def make_batch_with_paths(cohort, rows):
    """Cohort.make_batch plus uint8 shortest paths, computed once per fixed batch and kept on the cohort."""
    batch = _ORIGINAL["make_batch"](cohort, rows)
    memo = cohort.__dict__.setdefault("_paths", {})
    key = rows.tobytes()
    if key not in memo:
        memo[key] = shortest_paths(batch.execution_layout).to(torch.uint8)
    batch.execution_layout["spatial"] = memo[key]
    return batch


# ---------------------------------------------------------------- FP16: GradScaler around the owner's step
def _scaled_step(self, batch, rows, epoch, index, global_step):
    if "scaler" not in self.__dict__:  # created lazily: ExpectedEngine never calls Engine.__init__
        self.scaler, self.skipped, self.scaled_steps = torch.amp.GradScaler("cuda", init_scale=2 ** 10), 0, 0
    scaler = self.scaler
    self.optimizer.zero_grad(set_to_none=True)
    loss, metrics = self.task.loss(batch, rows, epoch * 1_000_000 + index)
    scaler.scale(loss).backward()
    scaler.unscale_(self.optimizer)
    norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
    scaler.step(self.optimizer)  # skips the update on overflow
    scaler.update()
    finite = bool(torch.isfinite(norm))  # one host sync per step, so that a skipped step leaves the EMA alone too
    self.scaled_steps += 1
    if finite:
        with torch.no_grad():
            self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
            self.ema.update(self.model)
    else:
        self.skipped += 1
        norm = torch.zeros_like(norm)  # normal under FP16; must not trip run()'s non-finite abort (loss check stays)
    return loss.detach(), norm, metrics


def _scaled_state(self):
    skipped, steps = self.skipped, self.scaled_steps
    if skipped > max(20, steps // 50):
        raise RuntimeError(f"FP16 skipped {skipped} of {steps} optimizer steps; the run is not training normally")
    print(f"FP16_SCALER skipped={skipped} steps={steps} scale={self.scaler.get_scale()}", flush=True)
    return dict(_ORIGINAL["state"](self), scaler=self.scaler.state_dict(), scaler_skipped=skipped, scaler_steps=steps)


def _scaled_resume(self):
    _ORIGINAL["resume"](self)
    saved = torch.load(self.last, map_location="cpu", weights_only=False)
    self.scaler = torch.amp.GradScaler("cuda")
    self.scaler.load_state_dict(saved["scaler"])
    self.skipped, self.scaled_steps = saved["scaler_skipped"], saved["scaler_steps"]


# ---------------------------------------------------------------- switches
def compile_count():
    return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])


def enable(compile_backend=None, fp16=False):
    """compile_backend: None (eager), "inductor" (Linux/Triton) or "aot_eager" (tracing check without codegen)."""
    global _RUN, _FP16
    disable()
    for block in models.bare_backbone().blocks:  # the ported block is exactly this one
        if block.core.variant != "pair_update_norm":
            raise ValueError("Fast forward implements only the PairNorm (pair_update_norm) block")
        break
    _RUN, _FP16 = pair_core, bool(fp16)
    if compile_backend:
        torch._dynamo.reset()
        if compile_backend == "inductor":
            from torch._inductor import config as inductor_config
            # torch 2.11 (Kaggle T4) asserts in this tiling heuristic on dynamic shapes (get_pw_red_splits). It only
            # chooses tile sizes; 2.7 has no such option.
            if hasattr(inductor_config.triton, "coalesce_tiling_analysis"):
                inductor_config.triton.coalesce_tiling_analysis = False
        # M1 and M2/C1 backbones in train, no-grad and eval modes all specialize one code object; past the limit
        # dynamo silently runs eager.
        for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit",
                     "accumulated_recompile_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 256)
        _RUN = torch.compile(pair_core, dynamic=True, backend=compile_backend)
    models.TGTNet.forward = forward
    sidecar.Cohort.make_batch = make_batch_with_paths
    if fp16:
        engine.Engine.step, engine.Engine.state = _scaled_step, _scaled_state
        engine.Engine.resume = _scaled_resume


def disable():
    models.TGTNet.forward = _ORIGINAL["forward"]
    sidecar.Cohort.make_batch = _ORIGINAL["make_batch"]
    for name in ("step", "state", "resume"):
        setattr(engine.Engine, name, _ORIGINAL[name])
