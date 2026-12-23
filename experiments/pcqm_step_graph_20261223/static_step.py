"""Static-shape training step for M2 pretraining, the C1 finetune and the half front, replayable as one CUDA graph.

One padded step for all three stages. Buckets are exact (batch size, dense width), so every dropout, DropPath and noise
draw keeps its original shape. Only the edge list is padded (padded bonds land in one extra "dump" row, read by
nobody); pairs are the fixed i < j list of the dense width with a weight mask. The collated batch of each fixed batch
is kept on the GPU. Models, parameters, optimizer, EMA, schedule, noise seeds, evaluation and checkpoints are the
owners'. Full batches of a bucket seen at least twice use this step; all others (the tail batch) use the owner's step.

Run through t4.py (timing, parity) or verify_cpu.py (float64 loss and gradient equality); neither changes a default.
"""
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.with_name(name)) for name in ("pcqm_fast_backbone_500k_20261223",
                                                      "pcqm_tgt_stage3_exrbf_500k_20261206",
                                                      "pcqm_stage1_ceiling_push_20261211")]

import runtime as rt  # noqa: E402,F401  # engine before torch; adds the neural-dist folder and this checkout's src

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import engine  # noqa: E402
import fast_backbone  # noqa: E402
from models import RBF_CENTERS, RBF_MAX  # noqa: E402
from sidecar import DELTA, NBINS, Cohort  # noqa: E402,F401

WARMUP_STEPS = 3


# ---------------------------------------------------------------- static inputs
def pair_constants(size, width, device):
    """All i < j of the dense width for every molecule, in the order of nonzero() on (graph, i, j)."""
    i, j = torch.triu_indices(width, width, 1, device=device)
    g = torch.arange(size, device=device).repeat_interleave(len(i))
    i, j, length = i.repeat(size), j.repeat(size), width + 1
    return dict(g=g, i=i, j=j, a=g * length * length + (i + 1) * length + (j + 1),
                b=g * length * length + (j + 1) * length + (i + 1),
                fwd=g * width * width + i * width + j, bwd=g * width * width + j * width + i)


def make_pack(batch, edge_cap, pairs, device):
    """Compact tensors of one collated CPU batch, edges padded to edge_cap."""
    layout = batch.execution_layout
    mask = layout["mask"].to(device)
    size, width = mask.shape
    length = width + 1
    graph, source, target = (t.to(device) for t in layout["edges"])
    flat = layout["flat_index"].to(device)
    if len(graph) > edge_cap:
        raise ValueError(f"edge cap {edge_cap} is below the batch's {len(graph)} edges")
    spatial = fast_backbone.shortest_paths(dict(mask=mask, edges=(graph, source, target))).to(torch.uint8)
    x = batch.x.to(device)
    atoms = x.new_zeros((size * width, x.shape[1]), dtype=torch.int16)
    atoms[flat] = x.to(torch.int16)
    pos = batch.pos.to(device)
    dense = pos.new_zeros((size * width, 3))
    dense[flat] = pos
    dense = dense.view(size, width, 3)

    def pad(value, fill):
        out = value.new_full((edge_cap, *value.shape[1:]), fill)
        out[:len(value)] = value
        return out

    source_flat, target_flat = graph * length + source + 1, graph * length + target + 1
    g, i, j = pairs["g"], pairs["i"], pairs["j"]
    distance = (dense[g, i] - dense[g, j]).norm(dim=-1)  # sidecar.true_bins on the static pair list
    return dict(
        atoms=atoms, mask=mask, spatial=spatial, pos=dense,
        source_flat=pad(source_flat.to(torch.int32), 0), target_read=pad(target_flat.to(torch.int32), 0),
        target_write=pad(target_flat.to(torch.int32), size * length),
        edge_flat=pad((source_flat * length + target + 1).to(torch.int32), 0),
        inner_flat=pad(((graph * width + source) * width + target).to(torch.int32), size * width * width),
        edge_attr=pad(batch.edge_attr.to(device, torch.int16), 0),
        y=batch.y.to(device).clone(), valid=batch.valid_mol.to(device).clone(),
        bins=(distance / DELTA).floor().long().clamp(0, NBINS - 1).to(torch.uint8),
        pmask=mask[g, i] & mask[g, j])


# ---------------------------------------------------------------- the model on static inputs
def _block(block, node, pair, pad_attention, pad_pair, source_flat, target_read, target_write, edge_flat):
    """fast_backbone._block with a dump row for the messages of padded bonds."""
    batch, length, channels = node.shape
    first = block.message[0]
    clean = block.norm(node)
    from_source = F.linear(clean, first.weight[:, :channels], first.bias).reshape(batch * length, -1)
    from_target = F.linear(clean, first.weight[:, channels:2 * channels]).reshape(batch * length, -1)
    from_edge = F.linear(pair.reshape(batch * length * length, -1).index_select(0, edge_flat),
                         first.weight[:, 2 * channels:])
    hidden = block.message[1](from_source.index_select(0, source_flat) + from_target.index_select(0, target_read)
                              + from_edge)
    message = block.output(hidden).to(node.dtype)
    update = node.new_zeros((batch * length + 1, channels)).index_add_(0, target_write, message)
    node = node + update[:-1].view(batch, length, channels)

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


def static_core(backbone, atoms, mask, spatial, source_flat, target_read, target_write, edge_flat, inner_flat,
                edge_attr, delta):
    """fast_backbone.pair_core on static shapes (the compiled region). Returns (gap (B, 1), pair (B, L+1, L+1, P))."""
    size, widest = mask.shape
    length = widest + 1
    encoded = backbone.atom_encoder(atoms).view(size, widest, -1) * mask[..., None]
    degree = (spatial == 1).sum(-1).clamp_max(511)
    nodes = encoded + backbone.in_degree_encoder(degree) + backbone.out_degree_encoder(degree)
    node = torch.cat((backbone.graph_token.expand(size, -1, -1), nodes), dim=1)
    node = backbone.input_dropout(backbone.node_norm(node))

    inner = backbone.spatial_encoder(spatial)
    channels = inner.shape[-1]
    bonds = backbone.bond_encoder(edge_attr)
    flat = torch.cat((inner.reshape(size * widest * widest, channels), inner.new_zeros((1, channels))), 0)
    inner = flat.index_add(0, inner_flat, bonds.to(flat.dtype))[:-1].view(size, widest, widest, channels)
    pair = inner.new_zeros((size, length, length, channels))
    pair[:, 1:, 1:] = inner
    virtual = backbone.virtual_pair.permute(0, 2, 3, 1)
    pair[:, 0:1, :] += virtual
    pair[:, 1:, 0:1] += virtual
    if delta is not None:
        pair = pair + F.pad(delta.permute(0, 2, 3, 1), (0, 0, 1, 0, 1, 0))

    full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
    pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
    for block in backbone.blocks:
        node, pair = _block(block, node, pair, pad_attention, pad_pair, source_flat, target_read, target_write,
                            edge_flat)
    state = torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1)
    return backbone.readout(state), pair


def run_core(core, backbone, x, delta=None):
    return core(backbone, x["atoms"].long(), x["mask"], x["spatial"].long(), x["source_flat"].long(),
                x["target_read"].long(), x["target_write"].long(), x["edge_flat"].long(), x["inner_flat"].long(),
                x["edge_attr"].long(), delta)


def pair_logits(net, pair, x):
    """TGTNet.logits at every static pair; `pair` is channels-last."""
    table = pair.reshape(-1, pair.shape[-1])
    return net.head(0.5 * (table.index_select(0, x["a"]) + table.index_select(0, x["b"]))).float()


def molecule_ce(logits, x):
    """models.molecule_mean_ce over the real pairs of DFT-valid molecules, without bincount."""
    ce = F.cross_entropy(logits, x["bins"].long(), reduction="none")
    size = x["y"].shape[0]
    weight = (x["pmask"] & x["valid"][x["g"]]).to(ce.dtype)
    total = ce.new_zeros(size).index_add_(0, x["g"], ce * weight)
    count = ce.new_zeros(size).index_add_(0, x["g"], weight)
    per = total / count.clamp_min(1)
    return per.sum() / (count > 0).sum().clamp_min(1), (ce * weight).sum() / weight.sum().clamp_min(1)


def gap_l1(gap, x, norm):
    mean, std = norm
    valid = x["valid"].float()
    return (F.l1_loss(gap.view(-1).float(), (x["y"] - mean) / std, reduction="none") * valid).sum() \
        / valid.sum().clamp_min(1.0)


def m2_loss(task, core, x):
    """stage2_train.Stage2Task.loss; x["noise"] holds the unit normals the owner would draw."""
    cfg = task.cfg
    dense, mask = x["pos"], x["mask"]
    real_atoms = mask.float()
    weight = torch.exp(-torch.cdist(dense, dense) / cfg["noise_nu"]) * real_atoms[:, None, :]
    shift = weight @ (x["noise"] * cfg["noise_sigma"] * real_atoms[..., None])
    if cfg["noise_normalize"]:
        shift = shift / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    moved = dense + shift * real_atoms[..., None]
    distance = torch.cdist(moved, moved) * x["valid"][:, None, None]

    size, width = mask.shape  # models.DistanceInput on the dense grid, then masked to off-diagonal real pairs
    net = task.model
    real = mask[:, :, None] & mask[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=mask.device)
    clipped = distance.reshape(-1, 1).clamp(0.0, RBF_MAX)
    features = torch.exp(-0.5 * ((clipped - net.dist_in.centers) / (RBF_MAX / (RBF_CENTERS - 1))).square())
    encoded = net.dist_in.mlp(features) * real.reshape(-1, 1)
    delta = encoded.view(size, width, width, -1).permute(0, 3, 1, 2)

    gap, pair = run_core(core, net.backbone, x, delta)
    l1 = gap_l1(gap, x, task.norm)
    denoise, _ = molecule_ce(pair_logits(net, pair, x), x)
    return l1 + cfg["lambda_denoise"] * denoise, dict(gap_l1=l1.detach(), denoise_ce=denoise.detach())


def c1_loss(task, core, x):
    """exrbf_train.ExpectedTask.loss for the frozen-M1 arm (KL is zero there)."""
    if task.anchor is not None:
        raise ValueError("Only the frozen-M1 arm has a static step")
    task.m1.train()
    size, width = x["mask"].shape
    _, front = run_core(core, task.m1.backbone, x)
    probs = pair_logits(task.m1, front, x).log_softmax(-1).exp()
    encoded = task.model.dist_in.mlp(task.model.dist_in.features(probs)) * x["pmask"][:, None]
    flat = encoded.new_zeros((size * width * width, encoded.shape[-1]))
    flat[x["fwd"]] = encoded
    flat[x["bwd"]] = encoded
    delta = flat.view(size, width, width, -1).permute(0, 3, 1, 2)
    gap, pair = run_core(core, task.model.backbone, x, delta)
    l1 = gap_l1(gap, x, task.norm)
    denoise, _ = molecule_ce(pair_logits(task.model, pair, x), x)
    kl = l1.new_zeros(())
    loss = l1 + task.cfg["lambda_denoise"] * denoise + task.cfg["beta_kl"] * kl
    return loss, dict(gap_l1=l1.detach(), denoise_ce=denoise.detach(), kl=kl)


def front_loss(task, core, x):
    """arms.loss_fn for the half / third front (no recycling, no value head)."""
    net = task.model.core
    _, pair = run_core(core, net.backbone, x)
    molmean, pairmean = molecule_ce(pair_logits(net, pair, x), x)
    return molmean, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach())


LOSSES = dict(m2=m2_loss, c1=c1_loss, half=front_loss)


def trained_nets(stage, task):
    return [task.model.core] if stage == "half" else [task.model]


# ---------------------------------------------------------------- buckets, capture, step
def plan_buckets(cohort, rows_list, batch_size, minimum=2):
    """Static batch index -> (B, L), and the edge cap of each key. Host arithmetic only."""
    sizes, edges = np.diff(cohort.xptr), np.diff(cohort.eptr)
    keys = [(len(rows), int(sizes[rows].max())) for rows in rows_list]
    count = Counter(keys)
    static = {n: key for n, key in enumerate(keys)
              if key[0] == batch_size and count[key] >= minimum and key[1] >= 2}
    caps = {}
    for n, key in static.items():
        caps[key] = max(caps.get(key, 1), int(edges[rows_list[n]].sum()))
    return static, caps


class Packs:
    """The GPU-resident pack of every static batch; shared by all modes of one stage."""

    def __init__(self, cohort, rows_list, batch_size, *, batches=None, device="cuda", minimum=2):
        began = time.perf_counter()
        self.static, self.caps = plan_buckets(cohort, rows_list, batch_size, minimum)
        self.constants = {key: pair_constants(*key, device) for key in self.caps}
        self.packs, build = {}, 0.0
        for n, key in self.static.items():
            if batches is None:
                start = time.perf_counter()
                cpu = fast_backbone._ORIGINAL["make_batch"](cohort, rows_list[n])
                build += time.perf_counter() - start
            else:
                cpu = batches[n]
            self.packs[n] = make_pack(cpu, self.caps[key], self.constants[key], device)
        if device != "cpu":
            torch.cuda.synchronize()
        self.collate_seconds = build
        self.seconds = time.perf_counter() - began
        self.bytes = sum(t.nbytes for pack in self.packs.values() for t in pack.values())


class StaticStep:
    """Installed over runner.step. run()/the timing loop passes an int for a static batch, else the CPU-collated one."""

    def __init__(self, runner, stage, packs, *, capture=True, compiled=False):
        self.runner, self.stage, self.packs, self.capture = runner, stage, packs, capture
        self.task = runner.task
        self.core = torch.compile(static_core, dynamic=True) if compiled else static_core
        if compiled:  # M1-role nets must keep the parameters their loss does not reach at grad None
            for net in trained_nets(stage, self.task):
                if net.role == "m1" and "_unused_dropped" not in net.__dict__:
                    fast_backbone._keep_unused_grads_none(net)
        self.buckets, self.graphs_ready, self.pointers = {}, False, None
        self.lr, self.pool = {}, None
        self.stats = dict(replays=0, static_eager=0, owner_steps=0, capture_seconds=0.0, buckets=len(packs.caps),
                          static_batches=len(packs.static))
        for n, key in packs.static.items():
            if key not in self.buckets:
                inputs = {name: value.clone() for name, value in packs.packs[n].items()}
                inputs.update(packs.constants[key])
                if stage == "m2":
                    inputs["noise"] = inputs["pos"].new_zeros((*inputs["mask"].shape, 3))
                self.buckets[key] = dict(inputs=inputs, graph=None, out=None, first=n)
        self.original_step, self.original_state = runner.step, runner.state
        runner.step, runner.state = self.step, self.state

    # -- optimizer, capture
    def _body(self, bucket):
        runner = self.runner
        runner.optimizer.zero_grad(set_to_none=True)
        loss, metrics = LOSSES[self.stage](self.task, self.core, bucket["inputs"])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(runner.params, runner.cfg["clip"])
        runner.optimizer.step()
        return loss.detach(), norm, metrics

    def _set_lr(self):
        """Engine.run writes a float at each pass; move it into the tensor the graphs read."""
        for k, group in enumerate(self.runner.optimizer.param_groups):
            if k not in self.lr:
                self.lr[k] = torch.tensor(float(group["lr"]), device=self.runner.params[0].device)
                group["capturable"] = True
            if group["lr"] is not self.lr[k]:
                self.lr[k].fill_(float(group["lr"]))
                group["lr"] = self.lr[k]

    def _pointers(self):
        optimizer = self.runner.optimizer
        return ([p.data_ptr() for p in self.runner.params]
                + [v.data_ptr() for p in self.runner.params if p in optimizer.state
                   for v in optimizer.state[p].values() if torch.is_tensor(v)])

    def capture_all(self):
        """Capture every bucket, largest first, one shared pool. Weights, optimizer state and RNG are restored."""
        began = time.perf_counter()
        optimizer, params = self.runner.optimizer, self.runner.params
        self._set_lr()
        for bucket in self.buckets.values():  # valid noise for the warm-up steps
            if "noise" in bucket["inputs"]:
                bucket["inputs"]["noise"].zero_()
        saved = [p.detach().clone() for p in params]
        saved_state = {p: {k: v.clone() for k, v in optimizer.state[p].items() if torch.is_tensor(v)}
                       for p in params if p in optimizer.state}
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        warm = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        order = sorted(self.buckets.values(), key=lambda b: -b["inputs"]["mask"].numel() * b["inputs"]["mask"].shape[1])
        for bucket in order:
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(WARMUP_STEPS):
                    self._body(bucket)
            torch.cuda.current_stream().wait_stream(warm)
            torch.cuda.synchronize()
            optimizer.zero_grad(set_to_none=True)
            bucket["graph"] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket["graph"], pool=self.pool):
                bucket["out"] = self._body(bucket)
            torch.cuda.synchronize()
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)
            for p in params:
                if p in optimizer.state:  # indexing would create entries for parameters without a gradient
                    for k, v in optimizer.state[p].items():
                        if torch.is_tensor(v):
                            old = saved_state.get(p, {}).get(k)
                            v.copy_(old) if old is not None else v.zero_()
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        torch.cuda.synchronize()
        self.pointers, self.graphs_ready = self._pointers(), True
        self.stats["capture_seconds"] += time.perf_counter() - began

    # -- the runner's interface
    def step(self, batch, rows, epoch, index, global_step):
        if self.capture:
            if not self.graphs_ready:
                self.capture_all()
            elif index == 0 and self._pointers()[:len(self.pointers)] != self.pointers:
                raise RuntimeError("Weights or optimizer state moved after capture; the graphs write elsewhere")
            self._set_lr()
        if not isinstance(batch, int):
            self.stats["owner_steps"] += 1
            return self.original_step(batch, rows, epoch, index, global_step)
        runner = self.runner
        bucket = self.buckets[self.packs.static[batch]]
        inputs = bucket["inputs"]
        for name, value in self.packs.packs[batch].items():
            inputs[name].copy_(value)
        if self.stage == "m2":  # the draw stage2_train.Stage2Task.distances makes, outside the graph
            generator = self.task.generator
            generator.manual_seed(runner.cfg["seed"] * 1_000_003 + epoch * 1_000_000 + index)
            inputs["noise"].normal_(generator=generator)
        if self.capture:
            bucket["graph"].replay()
            loss, norm, metrics = bucket["out"]
            loss, norm = loss.clone(), norm.clone()  # the graphs share one pool
            metrics = {k: v.clone() for k, v in metrics.items()}
            self.stats["replays"] += 1
        else:
            loss, norm, metrics = self._body(bucket)
            self.stats["static_eager"] += 1
        with torch.no_grad():
            runner.ema.decay = min(runner.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
            runner.ema.update(runner.model)
        return loss, norm, metrics

    def state(self):
        """A checkpoint the owner's code loads unchanged: float lr, capturable off."""
        state = self.original_state()
        for group in state["optimizer"]["param_groups"]:
            if torch.is_tensor(group["lr"]):
                group["lr"] = float(group["lr"])
                group["capturable"] = False
        return state


_to_device = engine.to_device
# Engine.run moves every batch to the GPU; a static batch is only an index into the resident packs.
engine.to_device = lambda batch, device="cuda": batch if isinstance(batch, int) else _to_device(batch, device)
