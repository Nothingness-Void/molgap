"""Static-shape (padded) inputs for the front trainer, so a whole training step can be captured in one CUDA graph.

Only the lists that vary in length per batch are padded (edges E, atom pairs P); the dense (B, L) shape is exact, so no real
number changes: padded edges add exactly 0 and are routed to a dump row, padded pairs go to a dump molecule slot.
`FrontGraphStep` captures forward + backward + clip + fused AdamW per exact (B, L); EMA stays eager (python-float decay).
"""
import types

import torch
from torch.nn import functional as F

import fast_cache

fast_cache.setup_paths()
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans  # noqa: E402
import arms  # noqa: E402

_block_forward, _model_forward = BondLocalBlock.forward, BondLocalGPTrans.forward


def block_forward(self, node, pair, padding, edges, *, flat_target=None, dump=False):
    if not dump:
        return _block_forward(self, node, pair, padding, edges, flat_target=flat_target)
    graph, source, target = edges
    clean = self.norm(node)
    message = self.output(self.message(torch.cat((clean[graph, source], clean[graph, target],
                                                  pair[graph, :, source, target]), -1)))
    update = node.new_zeros(node.shape[0] * node.shape[1] + 1, node.shape[-1])  # last row = dump for padded edges
    update.index_add_(0, flat_target, message)
    return self.core(node + update[:-1].view_as(node), pair, padding)


def model_forward(self, x, edge_index, edge_attr, batch, random_walk_pe=None):
    layout = getattr(self, "_execution_layout", None)
    pack = None if layout is None else layout.get("pack")
    if pack is None:
        return _model_forward(self, x, edge_index, edge_attr, batch, random_walk_pe)
    node, pair, padding = self._dense_inputs(x, edge_index, edge_attr, batch)
    edges = (pack["eg"], pack["es"] + 1, pack["et"] + 1)
    for block in self.blocks:
        node, pair = block(node, pair, padding, edges, flat_target=pack["flat_target"], dump=True)
    return self.readout(torch.cat((node[:, 0], pair[:, :, 0, 0]), -1))


BondLocalBlock.forward, BondLocalGPTrans.forward = block_forward, model_forward


def pair_counts(cpu):
    """(edges E, pairs of valid molecules, pairs of all molecules) of a CPU batch; exact, no GPU."""
    n = (cpu.ptr[1:] - cpu.ptr[:-1]).long()
    per = n * (n - 1) // 2
    return int(cpu.edge_index.shape[1]), int(per[cpu.valid_mol.bool()].sum()), int(per.sum())


def pack_arrays(batch, caps, backbone):
    """Unpadded (name, tensor, pad value, length) fields of one cached device batch, in the pack's naming."""
    from sidecar import pair_index, true_bins
    layout = batch.execution_layout
    static = fast_cache.build_static(backbone, layout, batch.x.device)
    size, maximum = layout["batch_size"], layout["max_nodes"]
    graph, source, target = layout["edges"]
    atoms = batch.x.new_zeros((size * maximum, batch.x.shape[1]))
    atoms[layout["flat_index"]] = batch.x
    atom_mask = layout["mask"].reshape(-1)
    g, i, j = pair_index(batch)
    distance, bins = true_bins(batch, g, i, j)
    flat_target = graph * (maximum + 1) + (target + 1)
    return {
        "atoms": (atoms, 0, None), "atom_mask": (atom_mask, False, None),
        "degree": (static["degree"], 0, None), "spatial": (static["spatial"], 0, None), "padding": (static["padding"], False, None),
        "eg": (graph, 0, caps["E"]), "es": (source, 0, caps["E"]), "et": (target, 0, caps["E"]),
        "edge_attr": (batch.edge_attr, 0, caps["E"]), "emask": (torch.ones_like(graph, dtype=torch.bool), False, caps["E"]),
        "flat_target": (flat_target, size * (maximum + 1), caps["E"]),
        "pg": (g, size, caps["P"]), "pi": (i, 0, caps["P"]), "pj": (j, 1, caps["P"]),
        "distance": (distance, 0, caps["P"]), "bins": (bins, 0, caps["P"]),
        "pmask": (torch.ones_like(g, dtype=torch.bool), False, caps["P"]),
        "count": (torch.bincount(g, minlength=size), 0, None),
    }


def fill(pack, arrays):
    """Write the arrays into the pack's tensors (allocating them on first use); padded lists get their pad value."""
    for name, (value, pad, cap) in arrays.items():
        if cap is None:
            target = pack.get(name)
            if target is None:
                pack[name] = value.clone()
            else:
                target.copy_(value)
            continue
        target = pack.get(name)
        if target is None:
            target = pack[name] = value.new_empty((cap, *value.shape[1:]))
        target.fill_(pad)
        target[: len(value)].copy_(value)
    return pack


def static_batch(batch, pack):
    """A stand-in batch whose layout carries the pack; every field the padded path reads is in the pack."""
    layout = dict(batch_size=batch.execution_layout["batch_size"], max_nodes=batch.execution_layout["max_nodes"],
                  mask=batch.execution_layout["mask"], pack=pack)
    dummy = batch.x.new_zeros(1)
    return types.SimpleNamespace(execution_layout=layout, x=dummy, edge_index=dummy, edge_attr=dummy, batch=dummy,
                                 num_graphs=layout["batch_size"])


def front_loss(model, batch):
    """arms.loss_fn for the base / fine arms on padded pairs (value-identical to arms.loss_fn + molecule_mean_ce)."""
    pack = batch.execution_layout["pack"]
    size = batch.num_graphs
    feature = model.feature(model.pair_state(batch, None), pack["pg"].clamp_max(size - 1), pack["pi"], pack["pj"])
    logits = model.core.head(feature).float()
    bins = arms.fine_bins(pack["distance"]) if logits.shape[1] == arms.FINE_CLASSES else pack["bins"]
    ce = F.cross_entropy(logits, bins, reduction="none")
    per = torch.zeros(size + 1, device=ce.device).index_add_(0, pack["pg"], ce)[:size] / pack["count"].clamp_min(1)
    loss = per.sum() / (pack["count"] > 0).sum().clamp_min(1)
    weight = pack["pmask"].float()
    return loss, dict(ce_molmean=loss.detach(), ce_pairmean=(ce * weight).sum().detach() / weight.sum())


class FrontGraphStep:
    """Replaces Engine.step for the front trainer (arms base / fine): forward + backward + clip + fused AdamW in one CUDA graph per
    exact (B, L); everything else (EMA, schedule, logging) is the engine's own code. Batches that cannot be captured (partial
    batch, rare L, other arms) run the engine's original step; the optimizer is capturable with a tensor lr in both cases."""

    MIN_BATCHES_PER_KEY = 4

    def __init__(self, engine, batches):
        self.eng, self.model = engine, engine.model
        self.original = engine.step
        self.supported = getattr(self.model, "arch", None) in ("base", "fine")
        self.caps, counts = {}, {}
        for cpu, _ in batches:
            key = (int(cpu.num_graphs), int(cpu.execution_layout["max_nodes"]))
            e, p, _ = pair_counts(cpu)
            cap = self.caps.setdefault(key, dict(E=0, P=0))
            cap["E"], cap["P"] = max(cap["E"], e), max(cap["P"], p)
            counts[key] = counts.get(key, 0) + 1
        full = engine.cfg["batch_size"]
        self.keys = {k for k, n in counts.items() if k[0] == full and n >= self.MIN_BATCHES_PER_KEY}
        self.graphs, self.lr, self.pool = {}, None, None
        self.stats = dict(replays=0, eager=0, captures=0, capture_seconds=0.0)

    def _prepare_optimizer(self):
        opt = self.eng.optimizer
        device = next(self.model.parameters()).device
        self.lr = torch.tensor(float(opt.param_groups[0]["lr"]), device=device)
        for group in opt.param_groups:
            group["capturable"] = True
            group["lr"] = self.lr
        for state in opt.state.values():
            if "step" in state:
                state["step"] = state["step"].to(device=device, dtype=torch.float32)

    def _body(self, sb):
        eng = self.eng
        eng.optimizer.zero_grad(set_to_none=True)
        loss, metrics = front_loss(self.model, sb)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(eng.params, eng.cfg["clip"])
        eng.optimizer.step()
        return loss.detach(), norm, metrics

    def _arrays(self, batch, key):
        layout = batch.execution_layout
        if "_pack_arrays" not in layout:
            layout["_pack_arrays"] = pack_arrays(batch, self.caps[key], self.model.core.backbone)
        return layout["_pack_arrays"]

    def _capture(self, key, batch):
        import time
        started = time.perf_counter()
        eng, opt = self.eng, self.eng.optimizer
        pack = fill({}, self._arrays(batch, key))
        sb = static_batch(batch, pack)
        params = list(self.model.parameters())
        snap_p = [p.detach().clone() for p in params]
        snap_state = {id(p): {k: v.clone() for k, v in opt.state[p].items() if torch.is_tensor(v)} for p in params if p in opt.state}
        rng = torch.cuda.get_rng_state()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body(sb)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph, pool=self.pool):
            out = self._body(sb)
        torch.cuda.synchronize()
        with torch.no_grad():  # warm-up and capture moved the weights and Adam state: put them back
            for p, v in zip(params, snap_p):
                p.copy_(v)
            for p in params:
                for k, v in opt.state[p].items():
                    if torch.is_tensor(v):
                        old = snap_state.get(id(p), {}).get(k)
                        v.copy_(old) if old is not None else v.zero_()
        torch.cuda.set_rng_state(rng)
        torch.cuda.synchronize()
        self.stats["captures"] += 1
        self.stats["capture_seconds"] += time.perf_counter() - started
        entry = self.graphs[key] = dict(graph=graph, pack=pack, out=out)
        return entry

    def step(self, batch, rows, epoch, index, global_step):
        layout = batch.execution_layout
        key = (int(batch.num_graphs), int(layout["max_nodes"]))
        if not self.supported or key not in self.keys:
            self.stats["eager"] += 1
            if self.lr is not None:
                self._sync_lr()
            return self.original(batch, rows, epoch, index, global_step)
        if self.lr is None:
            self._prepare_optimizer()
        self._sync_lr()
        entry = self.graphs.get(key) or self._capture(key, batch)
        fill(entry["pack"], self._arrays(batch, key))
        entry["graph"].replay()
        self.stats["replays"] += 1
        eng = self.eng
        with torch.no_grad():
            eng.ema.decay = min(eng.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))  # Engine.step's schedule
            eng.ema.update(self.model)
        loss, norm, metrics = entry["out"]
        return loss.clone(), norm.clone(), {k: v.clone() for k, v in metrics.items()}

    def _sync_lr(self):
        groups = self.eng.optimizer.param_groups
        if groups[0]["lr"] is not self.lr:  # Engine.run wrote a float at the start of the pass
            self.lr.fill_(float(groups[0]["lr"]))
            for group in groups:
                group["lr"] = self.lr


def attach(engine, batches):
    graph_step = FrontGraphStep(engine, batches)
    engine.step = graph_step.step
    return graph_step
