"""Static-shape, GPU-resident DeMol / DeMol3D training step that can be captured as one CUDA graph.

Same models, same weights, same arithmetic on real elements. What changes:
- the 500K topology, cells and DFT positions live in VRAM; a batch is collated on the GPU from row ids;
- every level (atom, bond, line edge, ring, incidence, pair) is padded to a per-bucket cap. Padding only
  links to padding: pad atoms sit in extra "sink" rows of the dense layout, so no real output sees them;
- because no shape depends on the data, the whole step (collate, forward, backward, clip, AdamW) is
  captured once per bucket and replayed, which removes the host dispatch cost.
"""
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "pcqm_tgt_demol_3d_500k_20261205"
if str(REFERENCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE))

from molgap.demol_cin import BatchContext  # noqa: E402
from molgap.gptrans_execution_backend import prepared_shortest_path  # noqa: E402

import m1_models  # noqa: E402
from molgap.gptrans_bond_pair_norm import construct_family_model  # noqa: E402
from molgap.gptrans_execution_backend import bind_model_layout  # noqa: E402
from sidecar import BIN_CENTERS, DELTA, NBINS  # noqa: E402

# The blocks share one code object and differ in DropPath probability, so the default limit of 8 specializations
# silently leaves later blocks uncompiled (correct output, slower).
for _name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit", "accumulated_cache_size_limit"):
    if hasattr(torch._dynamo.config, _name):
        setattr(torch._dynamo.config, _name, 1024)


def _m1_backbone():
    """m1_models.bare_backbone calls construct_family_model(None, None), which current source rejects;
    seed 42 builds the identical architecture and the frozen checkpoint overwrites every tensor."""
    model = bind_model_layout(construct_family_model(SimpleNamespace(seed=42), None))
    m1_models.assert_no_batchnorm(model)
    return model


m1_models.bare_backbone = _m1_backbone

# cap name -> per-row pointer used to gather it
LEVELS = ("atom", "bond", "lg", "ring", "ra", "rb", "edge", "pair")


class Store:
    """Flat per-level tensors of one Cohort (with cells), resident on `device`. All indices are row-local."""

    def __init__(self, cohort, device="cuda"):
        rows = cohort.num_rows
        parts = {name: [] for name in ("atom_spse", "bond_attr", "bond_spse", "bond_to_atom", "lg_edge_index",
                                       "lg_center_atom", "ring_size", "ring_to_atom", "ring_to_bond")}
        counts = {name: [] for name in ("atom", "bond", "lg", "ring", "ra", "rb")}
        level_of = dict(atom="x", bond="bond_attr", lg="lg_center_atom", ring="ring_size",
                        ra="ring_to_atom", rb="ring_to_bond")
        left = rows
        for shard in cohort.cells:
            take = min(left, len(shard.offsets["x"]) - 1)
            left -= take
            for level, key in level_of.items():
                counts[level].append(np.diff(shard.offsets[key][:take + 1]))
            for name, out in parts.items():
                value = shard.values[name]
                key = {"atom_spse": "x", "bond_spse": "bond_attr"}.get(name, name)
                stop = int(shard.offsets[key][take])
                if name in ("bond_to_atom", "lg_edge_index", "ring_to_atom", "ring_to_bond"):
                    out.append(np.ascontiguousarray(value[:, :stop].T))
                else:
                    out.append(np.array(value[:stop]))
        xp, ep = cohort.xptr[:rows + 1], cohort.eptr[:rows + 1]
        if left or not np.array_equal(np.diff(xp), np.concatenate(counts["atom"])):
            raise ValueError("Cell cache and topology disagree on atom counts")
        n = np.diff(xp)
        counts["edge"] = [np.diff(ep)]
        counts["pair"] = [n * (n - 1) // 2]
        self.device, self.num_rows = device, rows
        self.ptr_cpu = {level: np.r_[0, np.concatenate(value).cumsum()].astype(np.int64)
                        for level, value in counts.items()}
        self.ptr = {level: torch.from_numpy(value).to(device) for level, value in self.ptr_cpu.items()}
        put = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
        self.atom = dict(x=put(cohort.x[:xp[-1]].astype(np.int16)),
                         atom_spse=put(np.concatenate(parts["atom_spse"])),
                         pos=put(cohort.pos[:xp[-1]]))
        self.bond = {k: put(np.concatenate(parts[k])) for k in ("bond_attr", "bond_spse", "bond_to_atom")}
        self.lg = {k: put(np.concatenate(parts[k])) for k in ("lg_edge_index", "lg_center_atom")}
        self.ring = dict(ring_size=put(np.concatenate(parts["ring_size"])))
        self.ra = put(np.concatenate(parts["ring_to_atom"]))
        self.rb = put(np.concatenate(parts["ring_to_bond"]))
        edges = cohort.edge[:, :ep[-1]].T.astype(np.int16)  # already local to each molecule
        self.edge = dict(index=put(edges.copy()), attr=put(cohort.bond[:ep[-1]].astype(np.int16)))
        self.y = put(cohort.labels[:rows].copy())
        self.valid = put(cohort.valid[:rows].copy())

    def bytes(self):
        tensors = [self.ra, self.rb, self.y, self.valid, *self.ptr.values()]
        for group in (self.atom, self.bond, self.lg, self.ring, self.edge):
            tensors += list(group.values())
        return sum(t.nbytes for t in tensors)

    def totals(self, rows):
        """Host-side per-level totals and dense width of one batch (no device access)."""
        out = {level: int((ptr[rows + 1] - ptr[rows]).sum()) for level, ptr in self.ptr_cpu.items()}
        atom = self.ptr_cpu["atom"]
        out["L"] = int((atom[rows + 1] - atom[rows]).max())
        return out


def shape_of(totals):
    """Caps for a bucket from the totals of all its batches. Every pad entity needs one pad target."""
    caps = {level: max(1, max(t[level] for t in totals)) for level in LEVELS}
    for level in ("atom", "bond", "ring"):
        caps[level] = max(t[level] for t in totals) + 1
    caps["L"] = max(t["L"] for t in totals)
    caps["sink"] = max(1, -(-(caps["atom"] - min(t["atom"] for t in totals)) // caps["L"]))
    return caps


def _take(store, level, rows, cap):
    """Positions [0, cap) of one level: source index, batch graph, position inside the graph, pad flag, total."""
    ptr = store.ptr[level]
    start = ptr[rows]
    count = ptr[rows + 1] - start
    end = count.cumsum(0)
    position = torch.arange(cap, device=rows.device)
    graph = torch.searchsorted(end, position, right=True)
    pad = graph >= len(rows)
    safe = graph.clamp(max=len(rows) - 1)
    offset = end - count
    local = position - offset[safe]
    source = torch.where(pad, 0, start[safe] + local)
    return source, safe, local, pad, end[-1], offset


def _gather(table, source, pad):
    value = table.index_select(0, source)
    return value.masked_fill(pad.view(-1, *([1] * (value.ndim - 1))), 0)


def collate(store, rows, caps, *, dense, pairs, edges):
    """Build the padded batch for device row ids `rows`. Shapes depend only on `caps` and len(rows)."""
    device, size = rows.device, len(rows)
    width, sink = caps["L"], caps["sink"] if dense else 1
    graphs = size + sink
    out = SimpleNamespace(size=size, num_graphs=graphs)

    a_src, a_graph, a_local, a_pad, a_total, a_off = _take(store, "atom", rows, caps["atom"])
    extra = torch.arange(caps["atom"], device=device) - a_total
    if dense:
        a_graph = torch.where(a_pad, size + extra.clamp(min=0) // width, a_graph)
        flat = torch.where(a_pad, size * width + extra, a_graph * width + a_local)
    else:
        a_graph = torch.where(a_pad, size, a_graph)
        flat = None
    out.x = _gather(store.atom["x"], a_src, a_pad)
    out.atom_spse = _gather(store.atom["atom_spse"], a_src, a_pad)
    out.batch = a_graph
    pad_atom = caps["atom"] - 1

    b_src, b_graph, _, b_pad, _, b_off = _take(store, "bond", rows, caps["bond"])
    out.bond_attr = _gather(store.bond["bond_attr"], b_src, b_pad).long()
    out.bond_spse = _gather(store.bond["bond_spse"], b_src, b_pad)
    ends = store.bond["bond_to_atom"].index_select(0, b_src).long() + a_off[b_graph, None]
    out.bond_to_atom = torch.where(b_pad[:, None], pad_atom, ends).t()
    out.bond_batch = torch.where(b_pad, size, b_graph)
    pad_bond = caps["bond"] - 1

    l_src, l_graph, _, l_pad, _, _ = _take(store, "lg", rows, caps["lg"])
    line = store.lg["lg_edge_index"].index_select(0, l_src).long() + b_off[l_graph, None]
    out.lg_edge_index = torch.where(l_pad[:, None], pad_bond, line).t()
    center = store.lg["lg_center_atom"].index_select(0, l_src).long() + a_off[l_graph]
    out.lg_center_atom = torch.where(l_pad, pad_atom, center)

    r_src, r_graph, _, r_pad, _, r_off = _take(store, "ring", rows, caps["ring"])
    out.ring_size = _gather(store.ring["ring_size"], r_src, r_pad).long()
    out.ring_batch = torch.where(r_pad, size, r_graph)
    pad_ring = caps["ring"] - 1

    for name, table, level, base, pad_base in (("ring_to_atom", store.ra, "ra", a_off, pad_atom),
                                               ("ring_to_bond", store.rb, "rb", b_off, pad_bond)):
        src, graph, _, pad, _, _ = _take(store, level, rows, caps[level])
        value = table.index_select(0, src).long()
        first = torch.where(pad, pad_base, value[:, 0] + base[graph])
        second = torch.where(pad, pad_ring, value[:, 1] + r_off[graph])
        setattr(out, name, torch.stack((first, second)))

    out.y = store.y.index_select(0, rows)
    out.valid_mol = store.valid.index_select(0, rows)
    if dense:
        start = store.ptr["atom"][rows]
        nodes = store.ptr["atom"][rows + 1] - start
        mask = torch.arange(width, device=device)[None, :] < nodes[:, None]
        out.mask = mask
        layout_mask = torch.cat((mask, torch.ones(sink, width, dtype=torch.bool, device=device)), 0)
        out.execution_layout = dict(mask=layout_mask, flat_index=flat, max_nodes=width, batch_size=graphs)
        positions = store.atom["pos"].new_zeros((size * width + caps["atom"], 3))
        positions[flat] = _gather(store.atom["pos"], a_src, a_pad)
        out.dense_pos = positions[:size * width].view(size, width, 3)
    out.cell_ctx = BatchContext(out, graphs, out.atom_spse)

    if pairs:
        count = store.ptr["pair"][rows + 1] - store.ptr["pair"][rows]
        end = count.cumsum(0)
        position = torch.arange(caps["pair"], device=device)
        graph = torch.searchsorted(end, position, right=True)
        pad = graph >= size
        graph = graph.clamp(max=size - 1)
        nodes = store.ptr["atom"][rows + 1] - store.ptr["atom"][rows]
        # Invert the row-major enumeration of i < j pairs (as in the 325M packed collation).
        reverse = (end[graph] - 1 - position).clamp(min=0)
        diagonal = ((torch.sqrt(8.0 * reverse.double() + 1) - 1) * 0.5).long()
        n = nodes[graph]
        i = torch.where(pad, 0, n - 2 - diagonal)
        j = torch.where(pad, 0, n - 1 - reverse + diagonal * (diagonal + 1) // 2)
        out.pairs = (graph, i, j)
        out.pair_weight = (~pad).float()

    if edges:
        src, graph, _, pad, _, _ = _take(store, "edge", rows, caps["edge"])
        index = store.edge["index"].index_select(0, src).long()
        graph = torch.where(pad, size, graph)
        source = torch.where(pad, 0, index[:, 0])
        target = torch.where(pad, 0, index[:, 1])
        out.edges = (graph, source, target)
        out.edge_attr = _gather(store.edge["attr"], src, pad).long()
        dense_x = store.atom["x"].new_zeros((size * width + caps["atom"], store.atom["x"].shape[1]))
        dense_x[flat] = out.x
        out.dense_x = dense_x[:size * width].view(size, width, -1).long()
    return out


def m1_pair(model, batch):
    """Frozen M1 backbone on the static batch: same tensors as gptrans_execution_backend.dense_inputs and
    BondLocalGPTrans.forward. One extra row (all atoms masked) receives the padded edges."""
    core = model.backbone
    size, width = batch.size + 1, batch.mask.shape[1]
    mask = torch.cat((batch.mask, batch.mask.new_zeros((1, width))), 0)
    dense_x = torch.cat((batch.dense_x, batch.dense_x.new_zeros((1, width, batch.dense_x.shape[2]))), 0)
    embedded = core.atom_encoder(dense_x.reshape(size * width, -1)).view(size, width, -1)
    embedded = embedded * mask[..., None]
    graph, source, target = batch.edges
    real = graph < batch.size
    adjacency = torch.zeros((size, width, width), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = real  # a tensor value: a Python scalar cannot be captured
    degree = adjacency.sum(-1).clamp_max(511)
    embedded = embedded + core.in_degree_encoder(degree) + core.out_degree_encoder(degree)
    token = core.graph_token.expand(size, -1, -1)
    node = core.input_dropout(core.node_norm(torch.cat((token, embedded), dim=1)))
    spatial = prepared_shortest_path(core, adjacency, mask[:, None, :] & mask[:, :, None])
    pair = core.spatial_encoder(spatial).permute(0, 3, 1, 2)
    bonds = batch.edge_attr.new_zeros((size, width, width, batch.edge_attr.shape[1]))
    bonds[graph, source, target] = batch.edge_attr
    bond = core.bond_encoder(bonds.reshape(-1, bonds.shape[-1])).view(size, width, width, -1)
    pair = pair + bond.permute(0, 3, 1, 2) * adjacency[:, None]
    full = pair.new_zeros(size, core.pair_channels, width + 1, width + 1)
    full[:, :, 1:, 1:] = pair
    full[:, :, 0:1, :] += core.virtual_pair
    full[:, :, 1:, 0:1] += core.virtual_pair
    full_mask = torch.cat((torch.ones(size, 1, dtype=torch.bool, device=mask.device), mask), 1)
    padding = ~full_mask[:, None, None, :]
    edges = (graph, source + 1, target + 1)
    flat_target = graph * node.shape[1] + target + 1
    for block in core.blocks:  # BondLocalBlock.forward, with the message cast so that autocast can run it
        clean = block.norm(node)
        message = block.output(block.message(torch.cat((clean[graph, edges[1]], clean[graph, edges[2]],
                                                        full[graph, :, edges[1], edges[2]]), -1)))
        update = node.new_zeros(size * node.shape[1], node.shape[-1])
        update.index_add_(0, flat_target, message.to(update.dtype))
        node, full = block.core(node + update.view_as(node), full, padding)
    return full


def dense_distances(batch, values):
    """(B, L, L) symmetric matrix from one value per padded pair (pad entries contribute zero)."""
    graph, i, j = batch.pairs
    width = batch.mask.shape[1]
    values = values * batch.pair_weight
    flat = values.new_zeros(batch.size * width * width)
    base = graph * width * width
    flat.index_add_(0, base + i * width + j, values)
    flat.index_add_(0, base + j * width + i, values)
    return flat.view(batch.size, width, width)


def sample_bins(logits):
    """Categorical(logits).sample() as Gumbel-max: same distribution, no host-side check, capturable."""
    uniform = torch.rand_like(logits).clamp_min(torch.finfo(logits.dtype).tiny)
    return (logits - (-uniform.log()).clamp_min(torch.finfo(logits.dtype).tiny).log()).argmax(-1)


class PureTask:
    dense = pairs = edges = False
    noise = False

    def __init__(self, model, norm):
        self.model, self.norm = model, norm

    def loss(self, batch, noise):
        gap = self.model(batch)[:batch.size]
        mean, std = self.norm
        loss = F.l1_loss(gap, (batch.y - mean) / std)
        return loss, dict(gap_l1=loss.detach())


class Stage2Fast:
    """Noisy-DFT objective of stage2_train.Stage2Task. `noise` holds the unit normals the baseline would draw."""
    dense = pairs = True
    edges = False
    noise = True

    def __init__(self, model, norm, cfg):
        self.model, self.norm, self.cfg = model, norm, cfg

    def distances(self, batch, noise):
        dense, mask = batch.dense_pos, batch.mask.float()
        sigma, nu = self.cfg["noise_sigma"], self.cfg["noise_nu"]
        weight = torch.exp(-torch.cdist(dense, dense) / nu) * mask[:, None, :]
        shift = weight @ (noise * sigma * mask[..., None])
        if self.cfg["noise_normalize"]:
            shift = shift / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
        moved = dense + shift * mask[..., None]
        return torch.cdist(moved, moved)

    def loss(self, batch, noise):
        with torch.no_grad():
            distance = self.distances(batch, noise) * batch.valid_mol[:, None, None]
        width = distance.shape[1]
        distance = torch.cat((distance, distance.new_zeros(batch.num_graphs - batch.size, width, width)), 0)
        gap, atoms = self.model(batch, distance)
        mean, std = self.norm
        valid = batch.valid_mol.float()
        error = F.l1_loss(gap[:batch.size], (batch.y - mean) / std, reduction="none")
        gap_l1 = (error * valid).sum() / valid.sum().clamp_min(1)
        graph, i, j = batch.pairs
        positions = batch.dense_pos
        true = (positions[graph, i] - positions[graph, j]).norm(dim=-1)
        bins = (true / DELTA).floor().long().clamp(0, NBINS - 1)
        ce = F.cross_entropy(self.model.logits(atoms, graph, i, j), bins, reduction="none")
        weight = (batch.pair_weight * valid[graph]).to(ce.dtype)
        count = ce.new_zeros(batch.size).index_add_(0, graph, weight)
        per = ce.new_zeros(batch.size).index_add_(0, graph, ce * weight) / count.clamp_min(1)
        denoise = per.sum() / (count > 0).sum().clamp_min(1)
        total = gap_l1 + self.cfg["lambda_denoise"] * denoise
        return total, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())


class Stage3Fast(Stage2Fast):
    """Frozen stochastic M1 distances (dropout on, one categorical draw per pair), then the Stage 2 objective."""
    edges = True
    noise = False
    sample = True  # False: M1 in eval mode and argmax bins (parity checks only)

    def __init__(self, model, norm, cfg, m1, m1_amp=None):
        super().__init__(model, norm, cfg)
        self.m1, self.m1_amp = m1, m1_amp
        self.centers = BIN_CENTERS.to(next(m1.parameters()).device)

    def distances(self, batch, noise):
        self.m1.train(self.sample)
        amp = torch.autocast("cuda", dtype=self.m1_amp, cache_enabled=False) if self.m1_amp else nullcontext()
        with amp:
            pair = m1_pair(self.m1, batch)
            graph, i, j = batch.pairs
            logits = self.m1.logits(pair, graph, i, j)
        return dense_distances(batch, self.centers[sample_bins(logits) if self.sample else logits.argmax(-1)])


class GraphStep:
    """One optimizer step per (batch size, caps) bucket, captured once and replayed. EMA stays outside."""

    def __init__(self, task, store, optimizer, params, clip, *, graph=True, amp=None, scale=1.0):
        self.task, self.store, self.optimizer = task, store, optimizer
        self.params, self.clip, self.graph = params, clip, graph
        self.amp, self.scale = amp, scale
        self.buckets = {}
        self.pool = None
        device = store.device
        self.lr = torch.tensor(float(optimizer.param_groups[0]["lr"]), device=device)
        if graph:
            for group in optimizer.param_groups:
                group["capturable"] = True
                group["lr"] = self.lr

    def body(self, bucket):
        self.optimizer.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda", dtype=self.amp, cache_enabled=False) if self.amp else nullcontext()
        with amp:
            batch = collate(self.store, bucket["rows"], bucket["caps"], dense=self.task.dense,
                            pairs=self.task.pairs, edges=self.task.edges)
            loss, metrics = self.task.loss(batch, bucket["noise"])
        (loss * self.scale).backward()
        if self.scale != 1.0:
            torch._foreach_mul_([p.grad for p in self.params if p.grad is not None], 1.0 / self.scale)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.optimizer.step()
        return dict(loss=loss.detach(), norm=norm, **metrics)

    def _bucket(self, key, caps, rows):
        device = self.store.device
        noise = None
        if self.task.noise:
            noise = torch.zeros((len(rows), caps["L"], 3), device=device)
        return dict(rows=rows.clone(), caps=caps, noise=noise, graph=None, out=None)

    def capture(self, plan):
        """plan: {key: (caps, device rows of one representative batch)}. Model, optimizer and RNG are restored."""
        for key, (caps, rows) in plan.items():
            self.buckets[key] = self._bucket(key, caps, rows)
        if not self.graph:
            return
        saved_params = [p.detach().clone() for p in self.params]
        saved_state = [{k: v.clone() for k, v in self.optimizer.state[p].items() if torch.is_tensor(v)}
                       if p in self.optimizer.state else {} for p in self.params]
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        warm = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        # Largest first, so the shared pool is sized once.
        for bucket in sorted(self.buckets.values(), key=lambda b: -b["caps"]["atom"] * b["caps"]["L"]):
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):
                    self.body(bucket)
            torch.cuda.current_stream().wait_stream(warm)
            torch.cuda.synchronize()
            self.optimizer.zero_grad(set_to_none=True)
            bucket["graph"] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bucket["graph"], pool=self.pool):
                bucket["out"] = self.body(bucket)
            torch.cuda.synchronize()
        with torch.no_grad():
            for p, value, state in zip(self.params, saved_params, saved_state):
                p.copy_(value)
                for k, v in self.optimizer.state[p].items():
                    if torch.is_tensor(v):
                        v.copy_(state[k]) if k in state else v.zero_()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)

    def set_lr(self):
        for group in self.optimizer.param_groups:
            if group["lr"] is not self.lr:  # the schedule wrote a float
                self.lr.fill_(float(group["lr"]))
                group["lr"] = self.lr

    def __call__(self, key, rows, noise_generator=None):
        bucket = self.buckets[key]
        bucket["rows"].copy_(rows)
        if bucket["noise"] is not None:
            bucket["noise"].normal_(generator=noise_generator)
        if not self.graph:
            return self.body(bucket)
        self.set_lr()
        bucket["graph"].replay()
        return bucket["out"]
