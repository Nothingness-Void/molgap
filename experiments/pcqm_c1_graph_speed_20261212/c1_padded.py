"""Static-shape C1 training step (frozen M1 -> expected-RBF delta -> M3), so one step can be a single CUDA graph.

Same math as ExpectedTask.terms. Only the lists whose length changes per batch are padded: edges E and atom pairs P. The dense
(B, L) shape stays exact. One all-pairs list (g, i, j) feeds M1, dist_in and the denoise CE; a valid-pair flag and per-molecule
valid-pair counts (both built on the CPU from ptr + valid_mol) replace the GPU nonzero and the bincount host sync.
Padded pair entries scatter into an extra dump slot of delta / of the CE accumulator and are sliced off, never to a real position.

Step modes (C1GraphStep): orig | eager_nosync (original math, cached counts) | padded_eager | graph.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pcqm_stage1_speedup_20261212")]
import fast_cache  # noqa: E402

fast_cache.setup_paths()
import padded  # noqa: E402  (patches the BondLocal forwards; import after fast_cache.install)
import sidecar  # noqa: E402

MODES = ("orig", "eager_nosync", "padded_eager", "graph")
NEEDS_CUDA = "C1GraphStep capture needs CUDA; use mode='padded_eager' on CPU"
PAIR_DTYPE = torch.int16  # g, i, j of the resident pair list; widened inside the step (bins: uint8)


def cpu_pairs(cpu):
    """(g, i, j) of every real atom pair i < j in torch.nonzero order, and valid-pair count per molecule. CPU only, no sync."""
    layout = cpu.execution_layout
    mask, maximum = layout["mask"], layout["max_nodes"]
    keep = mask[:, :, None] & mask[:, None, :] & torch.triu(torch.ones(maximum, maximum, dtype=torch.bool), 1)
    g, i, j = keep.nonzero(as_tuple=True)
    n = (cpu.ptr[1:] - cpu.ptr[:-1]).long()
    return g, i, j, torch.where(cpu.valid_mol.bool(), n * (n - 1) // 2, torch.zeros_like(n))


def _pad(value, cap, fill):
    out = value.new_full((cap, *value.shape[1:]), fill)
    out[: len(value)] = value
    return out


def build_arrays(batch, cpu, caps, backbone):
    """Resident per-batch pack (device tensors already padded to caps). `batch` is the device batch of `cpu`."""
    layout, device = batch.execution_layout, batch.x.device
    size, maximum = layout["batch_size"], layout["max_nodes"]
    static = fast_cache.build_static(backbone, layout, device)
    graph, source, target = layout["edges"]
    atoms = batch.x.new_zeros((size * maximum, batch.x.shape[1]))
    atoms[layout["flat_index"]] = batch.x
    g, i, j, vcount = cpu_pairs(cpu)
    dense = sidecar.dense_positions(batch)
    _, bins = sidecar.true_bins(batch, g.to(device), i.to(device), j.to(device), dense)  # explicit dense -> the original function
    cap_e, cap_p = caps["E"], caps["P"]
    if len(graph) > cap_e or len(g) > cap_p:
        raise ValueError(f"caps {caps} too small for E={len(graph)} P={len(g)}")
    to_pair = lambda v, fill: _pad(v.to(device, PAIR_DTYPE), cap_p, fill)  # noqa: E731
    return {
        "atoms": atoms, "atom_mask": layout["mask"].reshape(-1), "degree": static["degree"], "spatial": static["spatial"],
        "padding": static["padding"],
        "eg": _pad(graph, cap_e, 0), "es": _pad(source, cap_e, 0), "et": _pad(target, cap_e, 0),
        "edge_attr": _pad(batch.edge_attr, cap_e, 0), "emask": _pad(torch.ones_like(graph, dtype=torch.bool), cap_e, False),
        "flat_target": _pad(graph * (maximum + 1) + (target + 1), cap_e, size * (maximum + 1)),
        "pg": to_pair(g, size), "pi": to_pair(i, 0), "pj": to_pair(j, 1), "bins": _pad(bins.to(torch.uint8), cap_p, 0),
        "pvalid": _pad(cpu.valid_mol.bool()[g].to(device), cap_p, False),
        "y": batch.y, "valid_mol": batch.valid_mol, "vcount": vcount.to(device),
    }


def pack_bytes(size, maximum, caps, atom_cols, edge_cols, graph_itemsize=np.arange(1).itemsize):
    """Bytes the pack keeps per batch: (owned, referenced). Must match build_arrays dtypes (checked by the CPU test).
    graph_itemsize: dtype of batch.batch (np.arange default: int32 on Windows, int64 on Linux)."""
    e, p = caps["E"], caps["P"]
    owned = (size * maximum * atom_cols * 4 + e * (graph_itemsize + 2 * 8 + edge_cols * 4 + 1 + 8) + p * (3 * 2 + 1 + 1) + size * 8)
    referenced = size * maximum + size * maximum * 8 + size * maximum * maximum * 8 + size * (maximum + 1) + size * 5
    return owned, referenced


def static_batch(batch, pack):
    """Stand-in batch whose layout carries the pack; the mask is a view of the pack's, never of the representative batch."""
    sb = padded.static_batch(batch, pack)
    size, maximum = batch.execution_layout["batch_size"], batch.execution_layout["max_nodes"]
    sb.execution_layout["mask"] = pack["atom_mask"].view(size, maximum)
    sb.max_nodes = maximum
    return sb


def derive(pack, size, maximum):
    """Gather indices (clamped), scatter indices into delta (dump = last row) and CE segment ids, from the compact lists."""
    g, i, j = pack["pg"].long(), pack["pi"].long(), pack["pj"].long()
    real, dump = g < size, size * maximum * maximum
    base = g * (maximum * maximum)
    f1 = torch.where(real, base + i * maximum + j, torch.full_like(g, dump))
    f2 = torch.where(real, base + j * maximum + i, torch.full_like(g, dump))
    return g.clamp_max(size - 1), i, j, f1, f2, torch.where(pack["pvalid"], g, torch.full_like(g, size))


def padded_delta(dist_in, probs, f1, f2, size, maximum):
    """ExpectedRBFDistanceInput.forward on the padded pair list; padded entries land in the extra last row."""
    encoded = dist_in.mlp(dist_in.features(probs))
    flat = encoded.new_zeros((size * maximum * maximum + 1, encoded.shape[-1]))
    flat[f1] = encoded
    flat[f2] = encoded
    return flat[:-1].view(size, maximum, maximum, -1).permute(0, 3, 1, 2)


def padded_terms(task, sb):
    """ExpectedTask.terms for arm C1 (no anchor, KL = 0) on a padded pack."""
    import c1_cf
    pack, size, maximum = sb.execution_layout["pack"], sb.num_graphs, sb.max_nodes
    task.m1.train()
    gc, i, j, f1, f2, vg = derive(pack, size, maximum)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=task.cfg["precision"] == "bf16"):
        probs = c1_cf.pair_log_probs(task.m1, sb, (gc, i, j)).exp()
        gap, pair = task.model(sb, delta=padded_delta(task.model.dist_in, probs, f1, f2, size, maximum))
        mean, std = task.norm
        valid = pack["valid_mol"].float()
        errors = (gap.float() - (pack["y"] - mean) / std).abs()
        gap_l1 = (errors * valid).sum() / valid.sum().clamp_min(1)
        ce = F.cross_entropy(task.model.logits(pair, gc, i, j), pack["bins"].long(), reduction="none")
        count = pack["vcount"]
        per_molecule = ce.new_zeros(size + 1).index_add_(0, vg, ce)[:size] / count.clamp_min(1)
        denoise = per_molecule.sum() / (count > 0).sum().clamp_min(1)
    return gap_l1, denoise, gap_l1.new_zeros(())


def padded_loss(task, sb):
    gap, denoise, kl = padded_terms(task, sb)
    loss = gap + task.cfg["lambda_denoise"] * denoise + task.cfg["beta_kl"] * kl
    return loss, dict(gap_l1=gap.detach(), denoise_ce=denoise.detach(), kl=kl.detach())


class C1GraphStep:
    """Replaces ExpectedEngine.step. Modes: orig (pass-through), eager_nosync (original ExpectedTask.terms, bincount replaced by the
    cached count), padded_eager (padded body, every batch), graph (padded body in one CUDA graph per exact (B, L) with >=
    MIN_BATCHES_PER_KEY full batches; everything else runs the original step). EMA stays outside the graph, as in Engine.step."""

    MIN_BATCHES_PER_KEY = 4

    def __init__(self, engine, batches, mode="graph", capturable=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.eng, self.task, self.mode, self.original = engine, engine.task, mode, engine.step
        self.model = self.task.model
        self.supported = self.task.anchor is None  # arm C1 only
        self.capturable = (mode == "graph" or (mode == "padded_eager" and torch.cuda.is_available())) if capturable is None else capturable
        self.cpus, self.caps, counts = {}, {}, {}
        for cpu, rows in batches:
            self.cpus[id(rows)] = cpu
            key = self.key(cpu.num_graphs, cpu.execution_layout["max_nodes"])
            e, _, p = padded.pair_counts(cpu)
            cap = self.caps.setdefault(key, dict(E=0, P=0))
            cap["E"], cap["P"] = max(cap["E"], e), max(cap["P"], p)
            counts[key] = counts.get(key, 0) + 1
        self.counts, full = counts, engine.cfg["batch_size"]
        usable = lambda k: k[1] >= 2 and self.caps[k]["P"] > 0  # noqa: E731
        self.keys = {k for k, n in counts.items() if k[0] == full and n >= self.MIN_BATCHES_PER_KEY and usable(k)}
        self.padded_keys = {k for k in counts if usable(k)}
        self.graphs, self.lr, self.pool, self.count = {}, None, None, None
        self.stats = dict(replays=0, eager=0, captures=0, capture_seconds=0.0, padded_eager=0, counted=0)
        if mode == "eager_nosync":
            self._patch_count()

    @staticmethod
    def key(size, maximum):
        return int(size), int(maximum)

    # ---- eager_nosync: the original terms with the bincount replaced by the cached per-molecule count
    def _patch_count(self):
        import exrbf_train as X
        original = X.molecule_mean_ce

        def counted(logits, bins, graph, size, soft=None):
            if self.count is None:
                return original(logits, bins, graph, size, soft)
            ce = F.cross_entropy(logits, bins, reduction="none") if soft is None else -(soft * F.log_softmax(logits, -1)).sum(-1)
            count = self.count
            self.stats["counted"] += 1
            per_molecule = torch.zeros(size, device=ce.device).index_add_(0, graph, ce) / count.clamp_min(1)
            return per_molecule.sum() / (count > 0).sum().clamp_min(1), ce.mean()

        X.molecule_mean_ce = counted

    def arrays(self, batch, cpu, key):
        layout = cpu.execution_layout
        cached = layout.get("_c1_arrays")
        caps = self.caps[key]
        if cached is None or cached[0] != (caps["E"], caps["P"]):
            cached = layout["_c1_arrays"] = ((caps["E"], caps["P"]), build_arrays(batch, cpu, caps, self.model.backbone))
        return cached[1]

    def vcount(self, batch, cpu):
        layout = cpu.execution_layout
        if "_c1_vcount" not in layout:
            layout["_c1_vcount"] = cpu_pairs(cpu)[3].to(batch.x.device)
        return layout["_c1_vcount"]

    # ---- capturable optimizer with a tensor lr (graph and GPU padded_eager)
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

    def _sync_lr(self):
        if self.lr is None:
            return
        groups = self.eng.optimizer.param_groups
        if groups[0]["lr"] is not self.lr:  # Engine.run wrote a float at the start of the pass
            self.lr.fill_(float(groups[0]["lr"]))
            for group in groups:
                group["lr"] = self.lr

    def _body(self, sb):
        eng = self.eng
        eng.optimizer.zero_grad(set_to_none=True)
        loss, metrics = padded_loss(self.task, sb)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(eng.params, eng.cfg["clip"])
        eng.optimizer.step()
        return loss.detach(), norm, metrics

    def _ema(self, global_step):
        eng = self.eng
        with torch.no_grad():
            eng.ema.decay = min(eng.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))  # Engine.step's schedule
            eng.ema.update(self.model)

    def _capture(self, key, batch, cpu):
        if not torch.cuda.is_available():
            raise RuntimeError(NEEDS_CUDA)
        started = time.perf_counter()
        opt, params = self.eng.optimizer, list(self.model.parameters())
        pack = {}
        for name, value in self.arrays(batch, cpu, key).items():
            pack[name] = value.clone()
        sb = static_batch(batch, pack)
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

    def capture_all(self, to_device):
        """Capture every graph key in descending L (largest memory first, one shared pool); weights/optimizer/RNG are restored."""
        first = {}
        for cpu in self.cpus.values():
            first.setdefault(self.key(cpu.num_graphs, cpu.execution_layout["max_nodes"]), cpu)
        for key in sorted(self.keys, key=lambda k: -k[1]):
            if key not in self.graphs:
                self._capture(key, to_device(first[key]), first[key])

    def step(self, batch, rows, epoch, index, global_step):
        cpu = self.cpus.get(id(rows))
        layout = batch.execution_layout
        key = self.key(batch.num_graphs, layout["max_nodes"])
        mode = self.mode
        if cpu is None or not self.supported or mode == "orig" or (mode != "eager_nosync" and key not in self.padded_keys):
            return self._eager(batch, rows, epoch, index, global_step)
        if mode == "eager_nosync":
            self.count = self.vcount(batch, cpu)
            try:
                return self._eager(batch, rows, epoch, index, global_step)
            finally:
                self.count = None
        if mode == "graph" and key not in self.keys:
            return self._eager(batch, rows, epoch, index, global_step)
        if mode == "graph" and not torch.cuda.is_available():
            raise RuntimeError(NEEDS_CUDA)
        if self.capturable and self.lr is None:
            self._prepare_optimizer()
        self._sync_lr()
        if mode == "padded_eager":
            sb = static_batch(batch, self.arrays(batch, cpu, key))
            loss, norm, metrics = self._body(sb)
            self.stats["padded_eager"] += 1
            self._ema(global_step)
            return loss, norm, metrics
        if not self.graphs:
            self.capture_all(lambda c: sidecar.to_device(c))
        entry = self.graphs[key]
        for name, value in self.arrays(batch, cpu, key).items():
            entry["pack"][name].copy_(value)
        entry["graph"].replay()
        self.stats["replays"] += 1
        self._ema(global_step)
        loss, norm, metrics = entry["out"]
        return loss.clone(), norm.clone(), {k: v.clone() for k, v in metrics.items()}

    def _eager(self, batch, rows, epoch, index, global_step):
        self.stats["eager"] += 1
        self._sync_lr()
        return self.original(batch, rows, epoch, index, global_step)


def attach(engine, batches, mode="graph", **options):
    """Install C1GraphStep on an ExpectedEngine. `batches` is a list of (cpu batch, rows) with the engine's own `rows` objects."""
    step = C1GraphStep(engine, batches, mode, **options)
    engine.step = step.step
    return step
