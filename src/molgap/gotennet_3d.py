"""GotenNet-3D: CG-free E(3)-equivariant scalar/vector/traceless-tensor network."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import nn

from .training_reproducibility import sha256_file

CUTOFF = 5.0
RBF_BINS = 32
NUM_LAYERS = 7
EXPECTED_POS_MANIFEST_SHA256 = "81c445a0d8aaeba27f94c3df6d42c3989f292b789edc6458a64a20381f2e4526"


class _PosDataset:
    """Static indexable dataset attaching cached 3D coordinates by source_idx."""

    transform = None

    def __init__(self, base, tables: list[tuple[int, int, dict]]) -> None:
        self.base = base
        self.tables = tables

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        g = self.base[idx].clone()
        sid = int(g.source_idx.item())
        for start, stop, tbl in self.tables:
            if start <= sid < stop:
                row = sid - start
                s, e = int(tbl["node_ptr"][row].item()), int(tbl["node_ptr"][row + 1].item())
                pos = tbl["pos"][s:e]
                if pos.shape[0] != int(g.num_nodes):
                    raise ValueError(f"pos node mismatch at source_idx={sid}: {pos.shape[0]} vs {g.num_nodes}")
                pos_valid = bool(tbl["pos_valid"][row].item())
                g.pos = pos.clone()
                g.geometry_valid = torch.tensor(bool(getattr(g, "geometry_valid", True)) and pos_valid, dtype=torch.bool)
                return g
        raise KeyError(f"source_idx={sid} outside pos_manifest bounds")


def attach_inputs(input_root: Path, sidecar, data):
    """Locate pos_manifest.json, verify sha256_file digests, and wrap datasets."""
    root = Path(input_root)
    candidates = sorted(root.rglob("pos_manifest.json"))
    if not candidates:
        alt = root.parent / "pcqm_fixed_100k_pos_v1" / "pos_manifest.json"
        if alt.is_file():
            candidates = [alt]
    if not candidates:
        raise FileNotFoundError(f"pos_manifest.json not found under {root}")
    manifest_path = candidates[0]
    if sha256_file(manifest_path) != EXPECTED_POS_MANIFEST_SHA256:
        raise ValueError(f"pos_manifest.json SHA256 mismatch: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pos_dir = manifest_path.parent
    loaded_tables: list[tuple[int, int, dict]] = []
    for role_name, meta in manifest["roles"].items():
        pt_path = pos_dir / meta["file"]
        if sha256_file(pt_path) != meta["sha256"]:
            raise ValueError(f"SHA256 mismatch for {pt_path}")
        tbl = torch.load(pt_path, weights_only=False)
        loaded_tables.append((int(meta["source_idx_start"]), int(meta["source_idx_stop"]), tbl))

    train_ds = _PosDataset(data.train, loaded_tables)
    dev_ds = _PosDataset(data.development, loaded_tables) if data.development is not None else None
    return type(data)(train=train_ds, development=dev_ds)


def _to_dense(x, edge_index, edge_attr, batch_idx, pos, geom_valid):
    bsz = int(batch_idx.max().item()) + 1 if batch_idx.numel() > 0 else 1
    counts = torch.bincount(batch_idx, minlength=bsz)
    n_max = max(int(counts.max().item()), 1)
    offsets = counts.cumsum(0) - counts
    local_idx = torch.arange(batch_idx.numel(), device=x.device) - offsets[batch_idx]

    x_d = x.new_zeros((bsz, n_max, x.shape[-1]))
    pos_d = pos.new_zeros((bsz, n_max, 3))
    mask_d = torch.zeros((bsz, n_max), dtype=torch.bool, device=x.device)
    x_d[batch_idx, local_idx] = x
    pos_d[batch_idx, local_idx] = pos
    mask_d[batch_idx, local_idx] = True

    e_d = edge_attr.new_zeros((bsz, n_max, n_max, edge_attr.shape[-1]))
    b_mask = torch.zeros((bsz, n_max, n_max), dtype=torch.bool, device=x.device)
    if edge_index.numel() > 0:
        u, v = edge_index[0], edge_index[1]
        eg = batch_idx[u]
        lu, lv = local_idx[u], local_idx[v]
        e_d[eg, lu, lv] = edge_attr
        b_mask[eg, lu, lv] = True

    gv = geom_valid.view(-1).bool() if geom_valid is not None else torch.ones((bsz,), dtype=torch.bool, device=x.device)
    return x_d, pos_d, mask_d, e_d, b_mask, gv


class GotenBlock(nn.Module):
    """CG-free E(3)-equivariant block updating scalar s, vector V, and traceless T."""

    def __init__(self, d_s: int = 256, d_v: int = 128, d_t: int = 64, d_e: int = 64, *, has_vt_in: bool = True) -> None:
        super().__init__()
        self.norm_s = nn.LayerNorm(d_s)
        self.v_in = nn.Linear(d_v, d_v, bias=False) if has_vt_in else None
        self.t_in = nn.Linear(d_t, d_t, bias=False) if has_vt_in else None
        in_edge = 2 * d_s + d_e + RBF_BINS + (64 if has_vt_in else 0)
        self.edge_mlp = nn.Sequential(nn.Linear(in_edge, d_s), nn.SiLU(), nn.Linear(d_s, d_s))
        self.gate_v = nn.Linear(d_s, 2 * d_v)
        self.gate_t = nn.Linear(d_s, 2 * d_t)
        self.v_mix = nn.Linear(d_v, 2 * d_v, bias=False)
        self.t_mix = nn.Linear(d_t, 2 * d_t, bias=False)
        self.norm_ffn = nn.LayerNorm(d_s)
        self.ffn = nn.Sequential(nn.Linear(d_s, 384), nn.SiLU(), nn.Linear(384, d_s))
        self.s_geom_proj = nn.Linear(d_v + d_t, d_s)
        self.v_gate_s = nn.Linear(d_s + d_v, d_v)
        self.t_gate_s = nn.Linear(d_s + d_t, d_t)

    def forward(self, s, V, T, pair_2d, active_edge, valid_3d, u_3d, rbf, tt_basis, atom_mask, geom_mask):
        sn = self.norm_s(s)
        bsz, n, _ = sn.shape
        si = sn.unsqueeze(2).expand(bsz, n, n, -1)
        sj = sn.unsqueeze(1).expand(bsz, n, n, -1)
        if self.v_in is not None and self.t_in is not None:
            vp = self.v_in(V)
            tp = self.t_in(T)
            v_proj_i = (vp[:, :, None, :, :32] * u_3d[:, :, :, :, None]).sum(dim=3)
            t_u = torch.einsum("bijpqk,bijq->bijpk", tp[:, :, None, :, :, :32], u_3d)
            t_proj_i = (t_u * u_3d.unsqueeze(-1)).sum(dim=3)
            geom_edge = torch.cat((v_proj_i, t_proj_i), dim=-1) * valid_3d.unsqueeze(-1).to(s.dtype)
            edge_in = torch.cat((si, sj, pair_2d, rbf, geom_edge), dim=-1)
        else:
            vp, tp = V, T
            edge_in = torch.cat((si, sj, pair_2d, rbf), dim=-1)

        m_ij = self.edge_mlp(edge_in)
        m_ij = m_ij * active_edge.unsqueeze(-1).to(s.dtype)

        s = s + m_ij.sum(dim=2) * 0.1
        m_3d = m_ij * valid_3d.unsqueeze(-1).to(s.dtype)

        gv_self, gv_edge = self.gate_v(m_3d).chunk(2, dim=-1)
        gt_self, gt_edge = self.gate_t(m_3d).chunk(2, dim=-1)

        dV = torch.einsum("bijd,bjpd->bipd", gv_self, vp) + torch.einsum("bijd,bijp->bipd", gv_edge, u_3d)
        dT = torch.einsum("bijd,bjpqd->bipqd", gt_self, tp) + torch.einsum("bijd,bijpq->bipqd", gt_edge, tt_basis)

        V = (V + dV * 0.1) * geom_mask[:, :, None, None].to(s.dtype)
        T = (T + dT * 0.1) * geom_mask[:, :, None, None, None].to(s.dtype)

        # Equivariant self-mixing
        vm1, vm2 = self.v_mix(V).chunk(2, dim=-1)
        vm2_norm = torch.sqrt((vm2 * vm2).sum(dim=-2) + 1e-12)
        V = V + vm1 * torch.sigmoid(self.v_gate_s(torch.cat((sn, vm2_norm), dim=-1))).unsqueeze(-2)

        tm1, tm2 = self.t_mix(T).chunk(2, dim=-1)
        tm2_norm = torch.sqrt((tm2 * tm2).sum(dim=(-3, -2)) + 1e-12)
        T = T + tm1 * torch.sigmoid(self.t_gate_s(torch.cat((sn, tm2_norm), dim=-1)))[:, :, None, None, :]

        V = V * geom_mask[:, :, None, None].to(s.dtype)
        T = T * geom_mask[:, :, None, None, None].to(s.dtype)

        v_norm = torch.sqrt((V * V).sum(dim=-2) + 1e-12)
        t_norm = torch.sqrt((T * T).sum(dim=(-3, -2)) + 1e-12)
        s = s + self.ffn(self.norm_ffn(s + self.s_geom_proj(torch.cat((v_norm, t_norm), dim=-1))))
        s = s * atom_mask.unsqueeze(-1).to(s.dtype)
        return s, V, T


class GotenNet3D(nn.Module):
    """Standalone E(3)-equivariant 3D molecular graph network with 2D fallback."""

    accepts_prepared_batch = True

    def __init__(self, d_s: int = 256, d_v: int = 128, d_t: int = 64, d_e: int = 64) -> None:
        super().__init__()
        self.d_s, self.d_v, self.d_t = d_s, d_v, d_t
        self.atom_encoder = AtomEncoder(d_s)
        self.bond_encoder = BondEncoder(d_e - 1)
        self.register_buffer("rbf_centers", torch.linspace(0.0, CUTOFF, RBF_BINS))
        self.rbf_gamma = 1.0 / (2.0 * (CUTOFF / RBF_BINS) ** 2)
        self.blocks = nn.ModuleList([GotenBlock(d_s, d_v, d_t, d_e, has_vt_in=(i > 0)) for i in range(NUM_LAYERS)])
        self.s_norm = nn.LayerNorm(d_s)
        self.readout = nn.Sequential(
            nn.Linear(2 * d_s + d_v + d_t, d_s),
            nn.SiLU(),
            nn.Linear(d_s, 1),
        )

    def forward(self, batch) -> torch.Tensor:
        x_emb = self.atom_encoder(batch.x.long())
        e_emb = self.bond_encoder(batch.edge_attr.long()) if batch.edge_attr.numel() > 0 else x_emb.new_zeros((0, self.bond_encoder.bond_embedding_list[0].embedding_dim))
        pos_in = batch.pos.float() if hasattr(batch, "pos") else x_emb.new_zeros((batch.x.shape[0], 3))
        gv = getattr(batch, "geometry_valid", None)

        s, pos_d, atom_mask, e_d, b_mask, geom_ok = _to_dense(x_emb, batch.edge_index, e_emb, batch.batch, pos_in, gv)
        geom_atom = atom_mask & geom_ok.unsqueeze(1)
        if self.training:
            pos_d = pos_d + torch.randn_like(pos_d) * (0.02 * geom_atom.unsqueeze(-1).to(pos_d.dtype))

        bsz, n, _ = s.shape
        eye = torch.eye(n, dtype=torch.bool, device=s.device).unsqueeze(0)
        pair_ok = atom_mask.unsqueeze(2) & atom_mask.unsqueeze(1) & (~eye)
        pair_2d = torch.cat((e_d, b_mask.unsqueeze(-1).to(s.dtype)), dim=-1) * pair_ok.unsqueeze(-1).to(s.dtype)

        diff = pos_d.unsqueeze(2) - pos_d.unsqueeze(1)
        dist_sq = (diff * diff).sum(dim=-1)
        valid_3d = geom_ok[:, None, None] & pair_ok & (dist_sq < CUTOFF * CUTOFF)
        dist = torch.sqrt(dist_sq + 1e-12)
        u_3d = (diff / dist.unsqueeze(-1)) * valid_3d.unsqueeze(-1).to(s.dtype)

        cutoff_w = 0.5 * (1.0 + torch.cos(math.pi * (dist.clamp(max=CUTOFF) / CUTOFF)))
        rbf = torch.exp(-self.rbf_gamma * (dist.unsqueeze(-1) - self.rbf_centers) ** 2) * (cutoff_w * valid_3d.to(s.dtype)).unsqueeze(-1)
        eye3 = torch.eye(3, dtype=s.dtype, device=s.device).view(1, 1, 1, 3, 3)
        tt_basis = (u_3d.unsqueeze(-1) * u_3d.unsqueeze(-2) - (1.0 / 3.0) * eye3) * valid_3d[:, :, :, None, None].to(s.dtype)

        active_edge = b_mask | valid_3d
        V = s.new_zeros((bsz, n, 3, self.d_v))
        T = s.new_zeros((bsz, n, 3, 3, self.d_t))
        for blk in self.blocks:
            s, V, T = blk(s, V, T, pair_2d, active_edge, valid_3d, u_3d, rbf, tt_basis, atom_mask, geom_atom)

        s = self.s_norm(s) * atom_mask.unsqueeze(-1).to(s.dtype)
        v_norm = torch.sqrt((V * V).sum(dim=-2) + 1e-12) * geom_atom.unsqueeze(-1).to(s.dtype)
        t_norm = torch.sqrt((T * T).sum(dim=(-3, -2)) + 1e-12) * geom_atom.unsqueeze(-1).to(s.dtype)
        denom = atom_mask.sum(dim=1, keepdim=True).clamp_min(1).to(s.dtype)
        g_feat = torch.cat((s.sum(dim=1), s.sum(dim=1) / denom, v_norm.sum(dim=1) / denom, t_norm.sum(dim=1) / denom), dim=-1)
        return self.readout(g_feat).squeeze(-1)


def construct_family_model(recipe, state):
    return GotenNet3D()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "gotennet_3d":
        raise ValueError("Unknown GotenNet-3D mode")
    return FamilyModePolicy(
        standalone_model=True,
        keep_geometry=True,
        construct=construct_family_model,
        attach_inputs=attach_inputs,
        objective_name="degree_bond_local_ema999",
    )
