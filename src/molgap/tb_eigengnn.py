"""Pure-2D Differentiable Tight-Binding MO Hamiltonian + FermiScope Readout."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import nn

from .gptrans_execution_backend import prepare_layout

ORBS_PER_ATOM = 5


def _valence_table() -> torch.Tensor:
    val = torch.full((120,), 4, dtype=torch.long)
    groups = {
        1: (1, 3, 11, 19, 37, 55, 87), 2: (2, 4, 12, 20, 38, 56, 88),
        3: (5, 13, 31, 49, 81), 4: (6, 14, 32, 50, 82),
        5: (7, 15, 33, 51, 83), 6: (8, 16, 34, 52, 84),
        7: (9, 17, 35, 53, 85), 8: (10, 18, 36, 54, 86),
    }
    for v, zs in groups.items():
        for z in zs:
            val[z] = v
    return val


class TBEigenLayer(nn.Module):
    """2D node-pair interaction layer with gated attention and SwiGLU FFN."""

    def __init__(self, d_node: int = 256, d_pair: int = 64, heads: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d_node // heads
        self.scale = self.head_dim**-0.5
        self.node_norm = nn.LayerNorm(d_node)
        self.pair_norm = nn.LayerNorm(d_pair)
        self.qkv = nn.Linear(d_node, 3 * d_node)
        self.pair_bias = nn.Linear(d_pair, heads)
        self.pair_msg = nn.Linear(d_pair, d_node)
        self.node_gate = nn.Linear(d_node, d_node)
        self.node_out = nn.Linear(d_node, d_node)
        self.ffn_norm = nn.LayerNorm(d_node)
        self.ffn_in = nn.Linear(d_node, 4 * d_node)
        self.ffn_out = nn.Linear(2 * d_node, d_node)
        self.p_in = nn.Linear(d_node, d_pair)
        self.p_out = nn.Linear(d_pair, d_pair)
        self.p_ffn_norm = nn.LayerNorm(d_pair)
        self.p_ffn_in = nn.Linear(d_pair, 2 * d_pair)
        self.p_ffn_out = nn.Linear(d_pair, d_pair)

    def forward(self, node: torch.Tensor, pair: torch.Tensor, node_valid: torch.Tensor, pair_valid: torch.Tensor):
        bsz, n_max, d_node = node.shape
        hn = self.node_norm(node)
        hp = self.pair_norm(pair)
        qkv = self.qkv(hn).view(bsz, n_max, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        logits = (q @ k.transpose(-2, -1)) * self.scale + self.pair_bias(hp).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~node_valid[:, None, None, :], torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1)
        agg = (attn @ v).transpose(1, 2).reshape(bsz, n_max, d_node)
        msg = (attn.mean(dim=1).unsqueeze(-1) * self.pair_msg(hp)).sum(dim=2)
        node = node + self.node_out((agg + msg) * torch.sigmoid(self.node_gate(hn)))
        node = node * node_valid.unsqueeze(-1).to(node.dtype)

        fn = self.ffn_in(self.ffn_norm(node))
        a, b = fn.chunk(2, dim=-1)
        node = node + self.ffn_out(a * F.silu(b))
        node = node * node_valid.unsqueeze(-1).to(node.dtype)

        pn = self.p_in(self.node_norm(node))
        pair = pair + self.p_out(pn.unsqueeze(2) + pn.unsqueeze(1))
        pa, pb = self.p_ffn_in(self.p_ffn_norm(pair)).chunk(2, dim=-1)
        pair = pair + self.p_ffn_out(pa * F.silu(pb))
        pair = pair * pair_valid.unsqueeze(-1).to(pair.dtype)
        return node, pair


class TBEigenGNN(nn.Module):
    """Differentiable 5-orbital tight-binding Hamiltonian GNN with FermiScope readout."""

    accepts_prepared_batch = True

    def __init__(self, d_node: int = 256, d_pair: int = 64, n_layers: int = 6) -> None:
        super().__init__()
        self.d_node = d_node
        self.d_pair = d_pair
        self.atom_encoder = AtomEncoder(d_node)
        self.bond_encoder = BondEncoder(d_pair)
        self.dist_emb = nn.Embedding(5, d_pair)
        self.layers = nn.ModuleList([TBEigenLayer(d_node, d_pair) for _ in range(n_layers)])

        self.register_buffer("valence_table", _valence_table(), persistent=False)
        self.register_buffer("orb_prior", torch.tensor([-2.0, -0.5, -0.45, -0.40, 1.5]), persistent=False)
        self.z_onsite = nn.Embedding(120, ORBS_PER_ATOM)
        self.nh_onsite = nn.Embedding(10, ORBS_PER_ATOM)
        self.bond_beta = nn.Embedding(6, ORBS_PER_ATOM)
        self.h_diag_head = nn.Sequential(nn.LayerNorm(d_node), nn.Linear(d_node, 128), nn.SiLU(), nn.Linear(128, 25))
        self.h_hop_head = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, 64), nn.SiLU(), nn.Linear(64, 25))

        self.register_buffer("dos_grid", torch.linspace(-6.0, 6.0, 25), persistent=False)
        self.register_buffer("dos_gammas", torch.tensor([0.15, 0.50]), persistent=False)
        self.trm_fb = nn.Sequential(nn.LayerNorm(66), nn.Linear(66, d_node), nn.SiLU(), nn.Linear(d_node, d_node))
        self.readout_norm = nn.LayerNorm(66 + d_node + d_pair)
        self.readout = nn.Sequential(
            nn.Linear(66 + d_node + d_pair, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def _valence_electrons(self, x: torch.Tensor, batch_idx: torch.Tensor, bsz: int) -> torch.Tensor:
        z = x[:, 0].clamp(0, 117) + 1
        fc_raw = x[:, 3].clamp(0, 11)
        fc = torch.where(fc_raw < 11, fc_raw - 5, torch.zeros_like(fc_raw))
        nh_raw = x[:, 4].clamp(0, 9)
        nh = torch.where(nh_raw < 9, nh_raw, torch.zeros_like(nh_raw))
        atom_ne = self.valence_table[z] - fc + nh
        n_e = torch.zeros(bsz, dtype=torch.long, device=x.device)
        n_e.scatter_add_(0, batch_idx, atom_ne)
        return n_e.clamp_min(2)

    def forward(self, batch) -> torch.Tensor:
        if not hasattr(batch, "execution_layout"):
            batch = prepare_layout(batch)
        x = batch.x.long()
        batch_idx = batch.batch.long()
        bsz = int(batch.num_graphs) if hasattr(batch, "num_graphs") else int(batch_idx.max().item()) + 1
        counts = torch.bincount(batch_idx, minlength=bsz)
        n_max = max(int(counts.max().item()), 1)

        node_emb = self.atom_encoder(x)
        offsets = counts.cumsum(0) - counts
        local_idx = torch.arange(x.shape[0], device=x.device) - offsets[batch_idx]

        node = node_emb.new_zeros((bsz, n_max, self.d_node))
        node[batch_idx, local_idx] = node_emb
        node_valid = torch.arange(n_max, device=x.device).unsqueeze(0) < counts.unsqueeze(1)
        pair_valid = node_valid.unsqueeze(1) & node_valid.unsqueeze(2)

        adj = torch.zeros((bsz, n_max, n_max), dtype=torch.bool, device=x.device)
        bond_beta_dense = node.new_zeros((bsz, n_max, n_max, ORBS_PER_ATOM))
        bond_pair = node.new_zeros((bsz, n_max, n_max, self.d_pair))
        if batch.edge_index.numel() > 0:
            src, dst = batch.edge_index[0].long(), batch.edge_index[1].long()
            eb = batch_idx[src]
            es, ed = local_idx[src], local_idx[dst]
            adj[eb, es, ed] = True
            eattr = batch.edge_attr.long()
            bond_pair[eb, es, ed] = self.bond_encoder(eattr)
            btype = eattr[:, 0].clamp(0, 5)
            bond_beta_dense[eb, es, ed] = -F.softplus(self.bond_beta(btype))
        adj_f = adj.float()
        adj2 = (adj_f @ adj_f) > 0.5
        adj3 = (adj2.float() @ adj_f) > 0.5
        eye_n = torch.eye(n_max, dtype=torch.bool, device=x.device).unsqueeze(0)
        rel = torch.full((bsz, n_max, n_max), 4, dtype=torch.long, device=x.device)
        rel = torch.where(adj3, 3, rel)
        rel = torch.where(adj2, 2, rel)
        rel = torch.where(adj, 1, rel)
        rel = torch.where(eye_n, 0, rel)
        pair = (self.dist_emb(rel) + bond_pair) * pair_valid.unsqueeze(-1).to(node.dtype)

        for layer in self.layers:
            node, pair = layer(node, pair, node_valid, pair_valid)

        # On-site 5x5 blocks + prior
        z_dense = torch.ones((bsz, n_max), dtype=torch.long, device=x.device)
        nh_dense = torch.zeros((bsz, n_max), dtype=torch.long, device=x.device)
        z_dense[batch_idx, local_idx] = x[:, 0].clamp(0, 117) + 1
        nh_raw = x[:, 4].clamp(0, 9)
        nh_dense[batch_idx, local_idx] = torch.where(nh_raw < 9, nh_raw, torch.zeros_like(nh_raw))
        diag_prior = self.orb_prior.view(1, 1, ORBS_PER_ATOM) + self.z_onsite(z_dense) + self.nh_onsite(nh_dense)
        n_e = self._valence_electrons(x, batch_idx, bsz)

        spec_1 = self._solve_hamiltonian(node, pair, diag_prior, bond_beta_dense, node_valid, counts, n_e)
        node = node + self.trm_fb(spec_1).unsqueeze(1) * node_valid.unsqueeze(-1).to(node.dtype)
        node, pair = self.layers[-1](node, pair, node_valid, pair_valid)
        spec_2 = self._solve_hamiltonian(node, pair, diag_prior, bond_beta_dense, node_valid, counts, n_e)

        n_sum = node.sum(dim=1) / counts.clamp_min(1).unsqueeze(-1).to(node.dtype)
        p_sum = pair.sum(dim=(1, 2)) / pair_valid.sum(dim=(1, 2)).clamp_min(1).unsqueeze(-1).to(pair.dtype)
        feats = torch.cat([spec_2, n_sum, p_sum], dim=-1)
        return self.readout(self.readout_norm(feats)).squeeze(-1)

    def _solve_hamiltonian(self, node, pair, diag_prior, bond_beta_dense, node_valid, counts, n_e) -> torch.Tensor:
        bsz, n_max, _ = node.shape
        h_ii = self.h_diag_head(node).view(bsz, n_max, ORBS_PER_ATOM, ORBS_PER_ATOM) + torch.diag_embed(diag_prior)
        h_ij = self.h_hop_head(pair).view(bsz, n_max, n_max, ORBS_PER_ATOM, ORBS_PER_ATOM) + torch.diag_embed(bond_beta_dense)
        eye_n = torch.eye(n_max, dtype=torch.bool, device=node.device).view(1, n_max, n_max, 1, 1)
        m_orbs = n_max * ORBS_PER_ATOM
        H = torch.where(eye_n, h_ii.unsqueeze(2), h_ij).permute(0, 1, 3, 2, 4).reshape(bsz, m_orbs, m_orbs)
        H = 0.5 * (H + H.transpose(-1, -2))

        orb_valid = node_valid.unsqueeze(-1).expand(bsz, n_max, ORBS_PER_ATOM).reshape(bsz, m_orbs)
        H = H * (orb_valid.unsqueeze(1) & orb_valid.unsqueeze(2)).to(H.dtype)
        diag = torch.diagonal(H, dim1=-2, dim2=-1)
        valid_f = orb_valid.to(H.dtype)
        diag_mean = (diag * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pad_diag = 100.0 + 0.1 * torch.arange(m_orbs, device=node.device, dtype=H.dtype).unsqueeze(0)
        H = H - torch.diag_embed(diag) + torch.diag_embed(torch.where(orb_valid, diag - diag_mean, pad_diag))

        evals = torch.linalg.eigvalsh(H.float())
        valid_orbs = counts * ORBS_PER_ATOM
        n_occ = n_e // 2
        is_odd = (n_e % 2).float().unsqueeze(-1)
        homo_idx = torch.minimum((n_occ - 1).clamp_min(0), valid_orbs - 1)
        somo_idx = torch.minimum(n_occ, valid_orbs - 1)
        lumo_idx = torch.minimum(torch.where(n_e % 2 == 1, n_occ + 1, n_occ), valid_orbs - 1)

        b_ar = torch.arange(bsz, device=node.device)
        e_homo = evals[b_ar, homo_idx].unsqueeze(-1)
        e_somo = evals[b_ar, somo_idx].unsqueeze(-1)
        e_lumo = evals[b_ar, lumo_idx].unsqueeze(-1)
        mu = torch.where(is_odd > 0.5, e_somo, 0.5 * (e_homo + e_lumo))

        win_raw = homo_idx.unsqueeze(1) + torch.arange(-3, 5, device=node.device).unsqueeze(0)
        win_mask = (win_raw >= 0) & (win_raw < valid_orbs.unsqueeze(1))
        win_vals = (evals.gather(1, win_raw.clamp(0, m_orbs - 1)) - mu) * win_mask.to(evals.dtype)

        fermi_gaps = [
            (torch.sigmoid(-(evals - mu) / kt) * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            for kt in (0.05, 0.2, 0.5)
        ]
        diff_dos = (evals - mu).unsqueeze(-1) - self.dos_grid.view(1, 1, -1)
        dos_feats = [
            ((gamma / (diff_dos.square() + gamma * gamma)) * valid_f.unsqueeze(-1)).sum(dim=1) / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            for gamma in self.dos_gammas
        ]
        return torch.cat([e_lumo - e_homo, e_somo - e_homo, e_lumo - e_somo, mu, is_odd, win_vals, *fermi_gaps, *dos_feats], dim=-1)


def construct_family_model(recipe, state) -> nn.Module:
    return TBEigenGNN()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "tb_eigengnn":
        raise ValueError(f"Unknown TB-EigenGNN mode: {mode}")
    return FamilyModePolicy(
        construct=construct_family_model,
        standalone_model=True,
        objective_name="degree_bond_local_ema999",
    )
