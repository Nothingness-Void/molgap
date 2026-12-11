"""Gate 2A: zero-RDKit, pure-2D graph -> 3D heavy-atom coordinates (reflection/E(3)-invariant training).

Encoder  : GPTrans-T BondLocal + pair-update-norm blocks (reviewed pure-2D components, LayerNorm only, no BatchNorm),
           100% permutation-equivariant: no atom-index input anywhere, so permuting atoms permutes `dstar` exactly.
           Trained under fp16 autocast (SafeBondLocalBlock, same state_dict); inference/eval are strict FP32.
Init     : x0 = detach(classical MDS(dstar)) in float64 (double-centred eigh over real atoms). Orthonormal eigenvectors
           separate even automorphic atoms, and `||x_i - x_j||` of the embedding is invariant to atom order and eigenvector sign
           whenever the top-3 eigenvalues are simple. Detached, so degenerate spectra never reach backward.
Refinement: `steps` unrolled Guttman/SMACOF-like float32 steps against the learned pair target distance d*, with learned
           per-pair gates, trained end to end (no RDKit, no ETKDG, no 3D input at inference).
Latent   : optional global z_g (16-d). Training uses best-of-K over z; inference uses z = 0 (deterministic).
Training uses only O(3)-invariant targets: pair distances, bond-angle cosines, squared-distance matrix, steric hinge.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TGT = Path(__file__).resolve().parents[1] / "pcqm_tgt_neural_dist_500k_20261204"
if str(TGT) not in sys.path:
    sys.path.insert(0, str(TGT))

from molgap.gptrans import OGBGPTransTiny  # noqa: E402
from molgap.gptrans_bond_local import BondLocalBlock  # noqa: E402
from molgap.gptrans_execution_backend import bind_model_layout  # noqa: E402
from molgap.gptrans_variants import normalized_pair_block  # noqa: E402

from sidecar import dense_positions, pair_index, shortest_paths  # noqa: E402

SPD_BUCKETS = (1, 2, 3, 4, 5)
M1_REFERENCE_A = {"1": 0.0354, "2": 0.0315, "3": 0.1310, "4": 0.2059, "5": 0.4808, "all": 0.2210}  # M1_molmean, near pairs (d < 8 A)
DEFAULT = dict(layers=9, channels=256, pair_channels=32, heads=8, steps=5, hidden=32, rbf=24, latent=16,
               dropout=0.1, drop_path=0.1, init="mds", seed=20261210, random_scale=1.5)
LOSS_WEIGHTS = dict(bucket=(3.0, 3.0, 2.0, 2.0, 1.0), angle=0.5, sqdist=0.25, clash=2.0, dstar=0.5, beta=0.02)


class SafeBondLocalBlock(BondLocalBlock):
    """Stock BondLocalBlock with `message.to(update.dtype)`: index_add_ fails under fp16 autocast otherwise (same state_dict)."""

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        graph, source, target = edges
        clean = self.norm(node)
        message = self.output(self.message(torch.cat((clean[graph, source], clean[graph, target],
                                                      pair[graph, :, source, target]), -1)))
        if flat_target is None:
            flat_target = graph * node.shape[1] + target
        update = node.new_zeros(node.shape[0] * node.shape[1], node.shape[-1])
        update.index_add_(0, flat_target, message.to(update.dtype))
        return self.core(node + update.view_as(node), pair, padding)


def classical_mds(dstar, mask):
    """Batched float64 classical MDS over real atoms: top-3 eigenpairs of -1/2 J D^2 J (padding rows/cols are zero)."""
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        m = mask.double()
        pm = m[:, :, None] * m[:, None, :] * (1 - torch.eye(mask.shape[1], dtype=torch.float64, device=mask.device))[None]
        d2 = torch.nan_to_num(dstar.double()).square() * pm
        n = m.sum(1).clamp_min(1)
        row = d2.sum(2, keepdim=True) / n[:, None, None]
        col = d2.sum(1, keepdim=True) / n[:, None, None]
        tot = d2.sum((1, 2), keepdim=True) / n[:, None, None] ** 2
        gram = -0.5 * (d2 - row - col + tot) * (m[:, :, None] * m[:, None, :])
        vals, vecs = torch.linalg.eigh(gram)
        x = vecs[..., -3:] * vals[..., -3:].clamp_min(0).sqrt()[:, None, :]
        return (x * m[..., None]).float()


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class CoordGen(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        c = {**DEFAULT, **kw}
        self.cfg = c
        ch, pc, hid = c["channels"], c["pair_channels"], c["hidden"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(c["seed"])
            bb = OGBGPTransTiny(node_channels=ch, pair_channels=pc, num_layers=c["layers"], num_heads=c["heads"],
                                dropout=c["dropout"], drop_path=c["drop_path"])
            with torch.no_grad():
                bb.in_degree_encoder.weight.mul_(.0897)
                bb.out_degree_encoder.weight.mul_(.0897)
            del bb.readout
            bb.blocks = nn.ModuleList(SafeBondLocalBlock(normalized_pair_block(b, "pair_update_norm"), ch, pc) for b in bb.blocks)
        self.backbone = bind_model_layout(bb)
        self.latent = c["latent"]
        self.z_proj = nn.Linear(c["latent"], ch) if c["latent"] else None
        self.node_proj = nn.Linear(ch, hid)
        self.pair_proj = nn.Linear(pc, hid)
        self.dstar_head = nn.Sequential(nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, 1))
        self.register_buffer("mu", torch.linspace(0.0, 8.0, c["rbf"]), persistent=False)
        self.steps = nn.ModuleList(_Step(hid, c["rbf"]) for _ in range(c["steps"]))

    # --------------------------------------------------------------------------------------------- encoder
    def encode(self, batch):
        layout = batch.execution_layout
        bb = self.backbone
        bb._execution_layout = layout
        try:
            node, pair, pad = bb._dense_inputs(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        finally:
            del bb._execution_layout
        width = layout["max_nodes"]
        graph, source, target = layout["edges"]
        edges = (graph, source + 1, target + 1)
        flat_target = graph * (width + 1) + target + 1
        for block in bb.blocks:
            node, pair = block(node, pair, pad, edges, flat_target=flat_target)
        h = node[:, 1:]
        p = pair[:, :, 1:, 1:].permute(0, 2, 3, 1)
        return h, 0.5 * (p + p.transpose(1, 2)), layout["mask"]

    # --------------------------------------------------------------------------------------------- decoder
    def decode(self, h, p, mask, z=None):
        """float32 throughout (autocast disabled): d* head, float64 MDS init, unrolled refinement."""
        with torch.autocast("cuda", enabled=False):
            h, p = h.float(), p.float()
            width = h.shape[1]
            if self.z_proj is not None:
                z = h.new_zeros(h.shape[0], self.latent) if z is None else z
                h = h + self.z_proj(z)[:, None, :]
            hi, pe = self.node_proj(h), self.pair_proj(p)
            pair_mask = mask[:, :, None] & mask[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=mask.device)
            dstar = F.softplus(self.dstar_head(F.silu(hi[:, :, None] + hi[:, None, :] + pe)).squeeze(-1))
            if self.cfg["init"] == "mds":
                x = classical_mds(dstar.detach(), mask)
            else:  # candidate B: fixed-seed Gaussian start (index dependent, kept only for the initializer comparison)
                gen = torch.Generator(device=h.device).manual_seed(self.cfg["seed"])
                x = torch.randn(mask.shape + (3,), generator=gen, device=h.device) * self.cfg["random_scale"] * mask[..., None]
            count = mask.sum(1).clamp_min(1).to(x.dtype)[:, None, None]
            pm = pair_mask.to(x.dtype)
            for step in self.steps:
                diff = x[:, :, None] - x[:, None, :]
                d = (diff.square().sum(-1) + 1e-8).sqrt()
                x = x + step(hi, pe, d, dstar, diff / d[..., None], pm, self.mu) / count
        return x, dstar

    def forward(self, batch, z=None):
        h, p, mask = self.encode(batch)
        x, dstar = self.decode(h, p, mask, z)
        return x, dstar, mask


class _Step(nn.Module):
    def __init__(self, hid, rbf):
        super().__init__()
        self.node = nn.Linear(hid, hid)
        self.rbf = nn.Linear(rbf, hid)
        self.gap = nn.Linear(1, hid, bias=False)
        self.gate = nn.Linear(hid, 2)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([1.0, 0.0]))

    def forward(self, hi, pe, d, dstar, unit, pm, mu):
        h = self.node(hi)
        rbf = torch.exp(-0.5 * ((d[..., None] - mu) / 0.35).square())
        m = F.silu(h[:, :, None] + h[:, None, :] + pe + self.rbf(rbf) + self.gap((dstar - d)[..., None]))
        g = self.gate(m)
        radial = (g[..., 0] * (dstar - d) + g[..., 1]) * pm
        return (radial[..., None] * unit).sum(2)


# ------------------------------------------------------------------------------------------------- losses
def _pair_geometry(batch, x, dense_true, spd_dense=None):
    g, i, j = pair_index(batch)  # real i < j pairs of DFT-valid molecules
    d = (dense_true[g, i] - dense_true[g, j]).norm(dim=-1)
    dh = ((x[g, i] - x[g, j]).square().sum(-1) + 1e-8).sqrt()
    spd = (spd_dense if spd_dense is not None else shortest_paths(batch))[g, i, j]
    return g, i, j, d, dh, spd


def _bucket_mean(per_pair, g, spd, size, weights):
    bucket = (spd.clamp(1, 5) - 1)
    flat = g * 5 + bucket
    total = torch.zeros(size * 5, device=per_pair.device).index_add_(0, flat, per_pair).view(size, 5)
    count = torch.zeros(size * 5, device=per_pair.device).index_add_(0, flat, torch.ones_like(per_pair)).view(size, 5)
    w = torch.tensor(weights, device=per_pair.device)[None] * (count > 0)
    return ((total / count.clamp_min(1)) * w).sum(1) / w.sum(1).clamp_min(1e-9)


def _angle_cosines(batch, x, dense_true):
    layout = batch.execution_layout
    size, width = layout["mask"].shape
    graph, src, dst = layout["edges"]
    adj = torch.zeros((size, width, width), dtype=torch.bool, device=graph.device)
    adj[graph, src, dst] = True
    tri = adj[:, :, :, None] & adj[:, :, None, :] & torch.triu(torch.ones(width, width, dtype=torch.bool, device=graph.device), 1)[None, None]
    tri = tri & batch.valid_mol[:, None, None, None]
    b, k, i, j = tri.nonzero(as_tuple=True)

    def cos(pos):
        u, v = pos[b, i] - pos[b, k], pos[b, j] - pos[b, k]
        return (u * v).sum(-1) / ((u.square().sum(-1) + 1e-8).sqrt() * (v.square().sum(-1) + 1e-8).sqrt())

    return b, cos(x), cos(dense_true)


def molecule_losses(batch, x, dstar, dense_true, spd_dense=None, w=LOSS_WEIGHTS):
    """Per-molecule loss (B,); molecules without DFT coordinates get 0 and are excluded by the caller via valid_mol."""
    size = batch.num_graphs
    g, i, j, d, dh, spd = _pair_geometry(batch, x, dense_true, spd_dense)
    dist = _bucket_mean(F.smooth_l1_loss(dh, d, beta=w["beta"], reduction="none"), g, spd, size, w["bucket"])
    dstar_loss = _bucket_mean((dstar[g, i, j] - d).abs(), g, spd, size, w["bucket"])
    count = torch.bincount(g, minlength=size).clamp_min(1)
    sq = torch.zeros(size, device=d.device).index_add_(0, g, ((dh.square() - d.square()).abs() / 16.0).clamp(max=4.0)) / count
    far = (spd >= 3) & (d >= 2.0)
    clash_pair = F.relu(1.8 - dh).square() * far
    clash = torch.zeros(size, device=d.device).index_add_(0, g, clash_pair) / torch.bincount(g, weights=far.float(), minlength=size).clamp_min(1)
    ab, ch, ct = _angle_cosines(batch, x, dense_true)
    n_ang = torch.bincount(ab, minlength=size).clamp_min(1)
    angle = torch.zeros(size, device=d.device).index_add_(0, ab, (ch - ct).abs()) / n_ang
    terms = dict(dist=dist, angle=angle, sqdist=sq, clash=clash, dstar=dstar_loss)
    total = dist + w["angle"] * angle + w["sqdist"] * sq + w["clash"] * clash + w["dstar"] * dstar_loss
    return total, terms


def training_loss(model, batch, best_of=1):
    """Mean over DFT-valid molecules of the best-of-K per-molecule loss. Encoder may run under fp16 autocast;
    decoder, MDS, refinement and every geometric loss run in float32."""
    h, p, mask = model.encode(batch)
    with torch.autocast("cuda", enabled=False):
        dense_true = dense_positions(batch)
        spd = shortest_paths(batch)
        totals, term_list = [], []
        for k in range(best_of if model.latent else 1):
            z = torch.randn(h.shape[0], model.latent, device=h.device) if model.latent and best_of > 1 else None
            x, dstar = model.decode(h, p, mask, z)
            total, terms = molecule_losses(batch, x, dstar, dense_true, spd)
            totals.append(total)
            term_list.append(terms)
        stacked = torch.stack(totals)
        best = stacked.argmin(0)
        chosen = stacked.gather(0, best[None])[0]
        valid = batch.valid_mol.float()
        denom = valid.sum().clamp_min(1.0)
        loss = (chosen * valid).sum() / denom
        metrics = {name: (torch.stack([t[name] for t in term_list]).gather(0, best[None])[0] * valid).sum() / denom for name in term_list[0]}
    return loss, {k: v.detach() for k, v in metrics.items()}


# ------------------------------------------------------------------------------------------------- evaluation
def reflection_kabsch_rmsd(x, y, mask):
    """O(3) Procrustes RMSD per molecule (reflections allowed, det(R) = +-1). Metric only: never differentiated."""
    with torch.no_grad():
        x, y, m = x.double(), y.double(), mask.double()[..., None]
        n = m.sum(1).clamp_min(1)
        x = (x - (x * m).sum(1, keepdim=True) / n[:, None]) * m
        y = (y - (y * m).sum(1, keepdim=True) / n[:, None]) * m
        sigma = torch.linalg.svdvals(x.transpose(1, 2) @ y).sum(-1)
        rmsd2 = ((x.square().sum((1, 2)) + y.square().sum((1, 2)) - 2 * sigma) / n[:, 0]).clamp_min(0)
        return rmsd2.sqrt().float()


@torch.no_grad()
def batch_geometry(model, batch, pure2d_forward=True):
    """Return per-batch accumulators for one device batch (z = 0)."""
    x, _, mask = model(batch)
    dense_true = dense_positions(batch)
    spd_dense = shortest_paths(batch)
    g, i, j, d, dh, spd = _pair_geometry(batch, x, dense_true, spd_dense)
    size = batch.num_graphs
    near = d < 8.0
    err = (dh - d).abs()
    acc = dict(buckets={b: (float(err[near & ((spd == b) if b < 5 else (spd >= 5))].sum()), int((near & ((spd == b) if b < 5 else (spd >= 5))).sum()))
                        for b in SPD_BUCKETS},
               all=(float(err[near].sum()), int(near.sum())))
    far = spd >= 3
    acc["clash12"] = (int((far & (dh < 1.2)).sum()), int(far.sum()))
    acc["clash15"] = (int((far & (dh < 1.5)).sum()), int(far.sum()))
    # per-molecule minimum over ALL real pairs (overlap / collapse detector), DFT-valid molecules only
    min_pair = torch.full((size,), 1e9, device=d.device).scatter_reduce(0, g, dh, "amin", include_self=True)
    has = torch.bincount(g, minlength=size) > 0
    acc["overlap03"] = (int(((min_pair < 0.3) & has).sum()), int(has.sum()))
    rmsd = reflection_kabsch_rmsd(x, dense_true, mask)
    acc["rmsd_sum"] = float((rmsd * has).sum())
    acc["rmsd_n"] = int(has.sum())
    per_mol_err = torch.zeros(size, device=d.device).index_add_(0, g, err * near) / torch.bincount(g, weights=near.float(), minlength=size).clamp_min(1)
    return acc, x, rmsd, per_mol_err, has


def merge_geometry(accs):
    out = dict(buckets={b: [0.0, 0] for b in SPD_BUCKETS}, all=[0.0, 0], clash12=[0, 0], clash15=[0, 0], overlap03=[0, 0], rmsd=[0.0, 0])
    for a in accs:
        for b in SPD_BUCKETS:
            out["buckets"][b][0] += a["buckets"][b][0]
            out["buckets"][b][1] += a["buckets"][b][1]
        for key in ("all", "clash12", "clash15", "overlap03"):
            out[key][0] += a[key][0]
            out[key][1] += a[key][1]
        out["rmsd"][0] += a["rmsd_sum"]
        out["rmsd"][1] += a["rmsd_n"]
    res = {f"mae_spd{b}" if b < 5 else "mae_spd5plus": out["buckets"][b][0] / max(out["buckets"][b][1], 1) for b in SPD_BUCKETS}
    res["mae_all_near"] = out["all"][0] / max(out["all"][1], 1)
    res["clash_lt1.2_rate"] = out["clash12"][0] / max(out["clash12"][1], 1)
    res["clash_lt1.5_rate"] = out["clash15"][0] / max(out["clash15"][1], 1)
    res["overlap_lt0.3_mol_rate"] = out["overlap03"][0] / max(out["overlap03"][1], 1)
    res["rmsd_o3_mean"] = out["rmsd"][0] / max(out["rmsd"][1], 1)
    res["pairs_near"] = out["all"][1]
    res["pairs_spd_ge3"] = out["clash12"][1]
    res["molecules"] = out["rmsd"][1]
    return res


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
