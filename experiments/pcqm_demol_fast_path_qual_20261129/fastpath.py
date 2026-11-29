"""Measurement code for the DeMol-CIN fast paths: padding, whole-step CUDA graph, and runner patches.

`launch.py` calls the combined arm G. Item 1 calls it NG and reserves G for
the whole-step graph with deterministic algorithms enabled.
"""
from __future__ import annotations

from copy import copy

import torch

LEVELS = ("node", "bond", "lg", "ring", "ra", "rb")
PTRS = {"node": "node_ptr", "bond": "bond_ptr", "lg": "lg_ptr", "ring": "ring_ptr", "ra": "ra_ptr", "rb": "rb_ptr"}
BSZ = 128
FIELDS = ("x", "atom_spse", "batch", "bond_attr", "bond_spse", "bond_to_atom", "bond_batch", "lg_edge_index",
          "lg_center_atom", "ring_size", "ring_batch", "ring_to_atom", "ring_to_bond")


def real_counts(b) -> dict:
    return {"node": int(b.x.shape[0]), "bond": int(b.bond_attr.shape[0]), "lg": int(b.lg_center_atom.numel()),
            "ring": int(b.ring_size.shape[0]), "ra": int(b.ring_to_atom.shape[1]), "rb": int(b.ring_to_bond.shape[1])}


def pad_batch(batch, caps: dict, n: dict):
    """Pad every entity level to its (exclusive) cap with one extra pad graph (index bsz) that links only to itself."""
    bsz, dev = int(batch.num_graphs), batch.x.device
    pad = {k: caps[k] - n[k] for k in LEVELS}
    p, pb, pr = n["node"], n["bond"], n["ring"]
    full = lambda rows, v, like: torch.full((rows,), v, dtype=like.dtype, device=dev)
    z = lambda like, rows: like.new_zeros((rows, *like.shape[1:]))
    out = copy(batch)
    out.x = torch.cat((batch.x, z(batch.x, pad["node"])))
    out.atom_spse = torch.cat((batch.atom_spse, z(batch.atom_spse, pad["node"])))
    out.batch = torch.cat((batch.batch, full(pad["node"], bsz, batch.batch)))
    out.bond_attr = torch.cat((batch.bond_attr, z(batch.bond_attr, pad["bond"])))
    out.bond_spse = torch.cat((batch.bond_spse, z(batch.bond_spse, pad["bond"])))
    out.bond_to_atom = torch.cat((batch.bond_to_atom, torch.full((2, pad["bond"]), p, dtype=batch.bond_to_atom.dtype, device=dev)), 1)
    out.bond_batch = torch.cat((batch.bond_batch, full(pad["bond"], bsz, batch.bond_batch)))
    out.lg_edge_index = torch.cat((batch.lg_edge_index, torch.full((2, pad["lg"]), pb, dtype=batch.lg_edge_index.dtype, device=dev)), 1)
    out.lg_center_atom = torch.cat((batch.lg_center_atom, full(pad["lg"], p, batch.lg_center_atom)))
    out.ring_size = torch.cat((batch.ring_size, batch.ring_size.new_zeros(pad["ring"])))
    out.ring_batch = torch.cat((batch.ring_batch, full(pad["ring"], bsz, batch.ring_batch)))
    out.ring_to_atom = torch.cat((batch.ring_to_atom, torch.stack((full(pad["ra"], p, batch.ring_to_atom), full(pad["ra"], pr, batch.ring_to_atom)))), 1)
    out.ring_to_bond = torch.cat((batch.ring_to_bond, torch.stack((full(pad["rb"], pb, batch.ring_to_bond), full(pad["rb"], pr, batch.ring_to_bond)))), 1)
    out._num_graphs = bsz + 1
    out._real_graphs = bsz
    return out


def compute_caps(dataset, rows: int, passes: int = 60, q: float = 0.99995):
    """Caps from per-row counts: simulate random passes of B128 batches; cap = quantile + 2 (caps are exclusive)."""
    g = torch.Generator().manual_seed(12345)
    caps, stats = {}, {}
    for k in LEVELS:
        ptr = getattr(dataset, PTRS[k])
        counts = (ptr[1:] - ptr[:-1]).double()
        sums = torch.cat([counts[torch.randperm(rows, generator=g)[: rows // BSZ * BSZ]].view(-1, BSZ).sum(1) for _ in range(passes)])
        caps[k] = int(torch.quantile(sums[torch.randperm(len(sums), generator=g)[:1_000_000]], q).item()) + 2
        stats[k] = {"mean": round(float(sums.mean()), 1), "max": int(sums.max()), "cap": caps[k],
                    "over_cap_frac": float((sums >= caps[k]).double().mean())}
    return caps, stats


class GraphStep:
    """Whole-step CUDA graph for FamilyKernel.step; batches over the caps run through the original eager step."""

    def __init__(self, kernel, eager_step, caps):
        self.k, self.eager, self.caps = kernel, eager_step, caps
        self.graph = None
        self.replays = self.fallbacks = 0
        self.lr = None

    def _emas(self):
        st = self.k.training_state
        return [st.raw_ema, *st.auxiliary_emas.values()]

    def _body(self):
        import torch.nn.functional as F
        k = self.k
        k.optimizer.zero_grad(set_to_none=True)
        pred = k.model(self.static)[:BSZ]
        self.loss = F.l1_loss(pred, (self.static_y - k.recipe.target_mean_eV) / k.recipe.target_std_eV)
        self.loss.backward()
        self.gnorm = torch.nn.utils.clip_grad_norm_(k._clip_parameters, k.recipe.gradient_clip)
        k.optimizer.step()
        for ema in self._emas():
            ema.update(k.model)

    def _prepare_optimizer(self):
        opt = self.k.optimizer
        dev = next(self.k.model.parameters()).device
        self.lr = torch.tensor(float(opt.param_groups[0]["lr"]), device=dev)
        for group in opt.param_groups:
            group["capturable"] = True
            group["lr"] = self.lr
        for state in opt.state.values():
            if "step" in state:
                state["step"] = state["step"].to(device=dev, dtype=torch.float32)

    def _capture(self, device_batch):
        k = self.k
        self._prepare_optimizer()
        self.static = pad_batch(device_batch, self.caps, real_counts(device_batch))
        self.static_y = device_batch.y.view(-1).float().clone()
        params = list(k.model.parameters())
        snap_p = [p.detach().clone() for p in params]
        snap_state = {id(p): {kk: v.clone() for kk, v in k.optimizer.state[p].items() if torch.is_tensor(v)}
                      for p in params if p in k.optimizer.state}
        emas = self._emas()
        snap_ema = [{n: t.clone() for n, t in e.state.items()} for e in emas]
        stats = [dict(e.statistics) for e in emas]
        revision = k.training_state.raw_revision
        rng = torch.cuda.get_rng_state()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        k.optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph):
            self._body()
        torch.cuda.synchronize()
        with torch.no_grad():
            for p, v in zip(params, snap_p):
                p.copy_(v)
            for p in params:
                for kk, v in k.optimizer.state[p].items():
                    if torch.is_tensor(v):
                        old = snap_state.get(id(p), {}).get(kk)
                        v.copy_(old) if old is not None else v.zero_()
            for e, snap, st in zip(emas, snap_ema, stats):
                for n, t in e.state.items():
                    t.copy_(snap[n])
                e.statistics.update(st)
        k.training_state.raw_revision = revision
        torch.cuda.set_rng_state(rng)
        torch.cuda.synchronize()

    def __call__(self, cpu_batch, *, check_finite, observer=None):
        k = self.k
        batch = k._gptrans_batch(cpu_batch, training=True)
        n = real_counts(batch)
        if int(batch.num_graphs) != BSZ or any(n[l] >= self.caps[l] for l in LEVELS):
            self.fallbacks += 1
            return self.eager(cpu_batch, check_finite=check_finite, observer=observer)
        if self.graph is None:
            self._capture(batch)
        padded = pad_batch(batch, self.caps, n)
        with torch.no_grad():
            for f in FIELDS:
                getattr(self.static, f).copy_(getattr(padded, f))
            self.static_y.copy_(batch.y.view(-1).float())
            if k.optimizer.param_groups[0]["lr"] is not self.lr:  # the schedule wrote a float
                self.lr.fill_(float(k.optimizer.param_groups[0]["lr"]))
                for g in k.optimizer.param_groups:
                    g["lr"] = self.lr
        self.graph.replay()
        self.replays += 1
        k.training_state.raw_revision += 1
        for e in self._emas():
            e.statistics["update_calls"] += 1
        if check_finite and not (bool(torch.isfinite(self.loss)) and bool(torch.isfinite(self.gnorm))):
            raise RuntimeError("Training loss or gradient became non-finite")
        loss = self.loss.detach().clone()
        return loss, loss * BSZ, BSZ


def isolate(cpus=(8, 10, 12, 14)):
    """The workstation is shared with CPU-heavy probes of other agents: pin to one SMT thread of four cores at high priority."""
    import psutil
    p = psutil.Process()
    p.cpu_affinity(list(cpus))
    p.nice(psutil.HIGH_PRIORITY_CLASS)
    return {"affinity": p.cpu_affinity(), "priority": "HIGH"}
