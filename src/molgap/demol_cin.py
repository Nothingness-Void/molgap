"""DeMol-CIN: Pure-2D sparse cellular complex network with GNN+ SwiGLU and SPSE."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from functools import partial

import networkx as nx
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset
from torch_geometric.data import Batch, Data, InMemoryDataset
from torch_geometric.data.separate import separate

EXTRA_BATCH_FIELDS = (
    "atom_spse",
    "bond_spse",
    "bond_attr",
    "bond_to_atom",
    "bond_batch",
    "lg_edge_index",
    "lg_center_atom",
    "ring_size",
    "ring_to_atom",
    "ring_to_bond",
    "ring_batch",
)
LEGACY_MAX_RING_SIZE = 8
LEGACY_MAX_RINGS = 16
FIXED_MODE = "demol_cin_droppath_fixed"
RING_MODES = ("legacy_capped", "uncapped_ragged")
READOUT_MODES = ("legacy_sum", "atom_rms")
PRECISION_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def training_autocast(device_type, precision):
    return torch.amp.autocast(device_type, dtype=PRECISION_DTYPES[precision],
                              enabled=precision != "fp32")


class CellData(Data):
    """PyG Data carrying 1-cell, line-graph, SPSE, and 2-cell incidence indices."""

    def __inc__(self, key, value, *args, **kwargs):
        n_nodes = int(self.x.shape[0])
        n_bonds = int(self.bond_attr.shape[0])
        n_rings = int(self.ring_size.shape[0])
        if key in {"bond_to_atom", "lg_center_atom"}:
            return n_nodes
        if key == "lg_edge_index":
            return n_bonds
        if key == "ring_to_atom":
            return torch.tensor([[n_nodes], [n_rings]], dtype=torch.long)
        if key == "ring_to_bond":
            return torch.tensor([[n_bonds], [n_rings]], dtype=torch.long)
        if key in {"bond_batch", "ring_batch"}:
            return 1
        if key in {"atom_spse", "bond_spse"}:
            return 0
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in {"bond_to_atom", "lg_edge_index", "ring_to_atom", "ring_to_bond"}:
            return 1
        if key in {"atom_spse", "bond_spse", "bond_attr", "bond_batch", "lg_center_atom", "ring_size", "ring_batch"}:
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


def _legacy_rings(n_nodes: int, bonds: list[tuple[int, int]], bond_map: dict[tuple[int, int], int]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in bonds:
        adj[u].append(v)
        adj[v].append(u)
    seen: set[frozenset[int]] = set()
    rings: list[list[int]] = []
    for u, v in bonds:
        dist = [-1] * n_nodes
        parent = [-1] * n_nodes
        dist[u] = 0
        q: deque[int] = deque([u])
        while q:
            cur = q.popleft()
            if dist[cur] >= LEGACY_MAX_RING_SIZE - 1:
                continue
            for nxt in adj[cur]:
                if (cur == u and nxt == v) or (cur == v and nxt == u):
                    continue
                if dist[nxt] == -1:
                    dist[nxt] = dist[cur] + 1
                    parent[nxt] = cur
                    if nxt == v:
                        q.clear()
                        break
                    q.append(nxt)
        if dist[v] < 2:
            continue
        cyc, cur = [], v
        while cur != -1:
            cyc.append(cur)
            cur = parent[cur]
        k = len(cyc)
        if not (3 <= k <= LEGACY_MAX_RING_SIZE):
            continue
        key = frozenset(cyc)
        if key in seen:
            continue
        if not any(
            (min(cyc[i], cyc[j]), max(cyc[i], cyc[j])) in bond_map
            for i in range(k) for j in range(i + 2, k) if not (i == 0 and j == k - 1)
        ):
            seen.add(key)
            rings.append(cyc)
    rings.sort(key=lambda r: (len(r), tuple(sorted(r))))
    return rings[:LEGACY_MAX_RINGS]


def _spse_counts(n_nodes: int, bonds: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    if n_nodes == 0:
        return torch.empty((0, 6), dtype=torch.float32), torch.empty((0, 6), dtype=torch.float32)
    adj = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)
    u_idx = torch.tensor([b[0] for b in bonds], dtype=torch.long) if bonds else None
    v_idx = torch.tensor([b[1] for b in bonds], dtype=torch.long) if bonds else None
    if bonds:
        adj[u_idx, v_idx] = 1.0
        adj[v_idx, u_idx] = 1.0
    a_cols, b_cols = [], []
    with torch.amp.autocast("cpu", enabled=False):
        p = adj @ adj
        for _ in range(3, 9):
            if bonds:
                b_cols.append(torch.log1p(p[u_idx, v_idx]))
            p = p @ adj
            a_cols.append(torch.log1p(torch.diagonal(p)))
    atom_spse = torch.stack(a_cols, dim=-1)
    bond_spse = torch.stack(b_cols, dim=-1) if b_cols else torch.empty((0, 6), dtype=torch.float32)
    return atom_spse, bond_spse


def extract_cellular_complex(graph: Data, *, ring_mode="uncapped_ragged") -> CellData:
    """Extract 0/1/2-cell incidence, SPSE 3..8 cycle/walk counts, and line-graph."""
    n_nodes = int(graph.x.shape[0])
    ei = graph.edge_index.tolist() if graph.edge_index.numel() else [[], []]
    ea = graph.edge_attr.tolist() if getattr(graph, "edge_attr", None) is not None and graph.edge_attr.numel() else []
    undir: dict[tuple[int, int], list[int]] = {}
    for idx, (u, v) in enumerate(zip(ei[0], ei[1])):
        if u != v:
            pair = (u, v) if u < v else (v, u)
            if pair not in undir:
                undir[pair] = ea[idx] if idx < len(ea) else [0, 0, 0]
    bonds = sorted(undir.keys())
    bond_map = {b: i for i, b in enumerate(bonds)}
    e_u = len(bonds)
    atom_spse, bond_spse = _spse_counts(n_nodes, bonds)
    if e_u > 0:
        bond_attr = torch.tensor([undir[b] for b in bonds], dtype=torch.long)
        bond_to_atom = torch.tensor([[b[0] for b in bonds], [b[1] for b in bonds]], dtype=torch.long)
        bond_batch = torch.zeros(e_u, dtype=torch.long)
    else:
        bond_attr = torch.empty((0, 3), dtype=torch.long)
        bond_to_atom = torch.empty((2, 0), dtype=torch.long)
        bond_batch = torch.empty((0,), dtype=torch.long)

    inc_bonds: list[list[int]] = [[] for _ in range(n_nodes)]
    for b_id, (u, v) in enumerate(bonds):
        inc_bonds[u].append(b_id)
        inc_bonds[v].append(b_id)
    lg_src, lg_dst, lg_c = [], [], []
    for c, blist in enumerate(inc_bonds):
        for b1 in blist:
            for b2 in blist:
                if b1 != b2:
                    lg_src.append(b1)
                    lg_dst.append(b2)
                    lg_c.append(c)
    lg_edge_index = torch.tensor([lg_src, lg_dst], dtype=torch.long) if lg_src else torch.empty((2, 0), dtype=torch.long)
    lg_center_atom = torch.tensor(lg_c, dtype=torch.long) if lg_c else torch.empty((0,), dtype=torch.long)

    if ring_mode == "uncapped_ragged":
        rings = sorted(nx.chordless_cycles(nx.Graph(bonds)), key=lambda r: (len(r), tuple(sorted(r))))
    elif ring_mode == "legacy_capped":
        rings = _legacy_rings(n_nodes, bonds, bond_map)
    else:
        raise ValueError(f"Unknown DeMol ring mode {ring_mode}")
    if rings:
        ring_size = torch.tensor([len(r) for r in rings], dtype=torch.long)
        r_a, r_ar, r_b, r_br = [], [], [], []
        for r_id, cyc in enumerate(rings):
            k = len(cyc)
            for i, a in enumerate(cyc):
                nxt = cyc[(i + 1) % k]
                r_a.append(a); r_ar.append(r_id)
                r_b.append(bond_map[(a, nxt) if a < nxt else (nxt, a)]); r_br.append(r_id)
        ring_to_atom = torch.tensor([r_a, r_ar], dtype=torch.long)
        ring_to_bond = torch.tensor([r_b, r_br], dtype=torch.long)
        ring_batch = torch.zeros(len(rings), dtype=torch.long)
    else:
        ring_size = torch.empty((0,), dtype=torch.long)
        ring_to_atom = torch.empty((2, 0), dtype=torch.long)
        ring_to_bond = torch.empty((2, 0), dtype=torch.long)
        ring_batch = torch.empty((0,), dtype=torch.long)

    out = CellData(**graph.to_dict())
    out.atom_spse, out.bond_spse = atom_spse, bond_spse
    out.bond_attr, out.bond_to_atom, out.bond_batch = bond_attr, bond_to_atom, bond_batch
    out.lg_edge_index, out.lg_center_atom = lg_edge_index, lg_center_atom
    out.ring_size, out.ring_to_atom, out.ring_to_bond, out.ring_batch = ring_size, ring_to_atom, ring_to_bond, ring_batch
    return out


def _cell_graphs(base):
    if type(base) is ConcatDataset:
        for part in base.datasets:
            yield from _cell_graphs(part)
    elif (isinstance(base, InMemoryDataset) and type(base).get is InMemoryDataset.get
          and type(base).__getitem__ is InMemoryDataset.__getitem__ and base.len() > 1
          and base._data_list is None):
        # PyG's lazy per-item cache would retain all decoded graphs during packing.
        data = base._data
        for idx in base.indices():
            graph = separate(type(data), data, idx, base.slices, decrement=False)
            yield base.transform(graph) if base.transform is not None else graph
    else:
        for idx in range(len(base)):
            yield base[idx]


class _CellDataset(Dataset):
    _ROW_GROUPS = (
        ("node_ptr", "x", 0, ("x", "atom_spse", "random_walk_pe")),
        ("edge_ptr", "edge_index", 1, ("edge_index", "edge_attr")),
        ("bond_ptr", "bond_attr", 0, ("bond_attr", "bond_to_atom", "bond_spse")),
        ("lg_ptr", "lg_edge_index", 1, ("lg_edge_index", "lg_center_atom")),
        ("ring_ptr", "ring_size", 0, ("ring_size",)),
        ("ra_ptr", "ring_to_atom", 1, ("ring_to_atom",)),
        ("rb_ptr", "ring_to_bond", 1, ("ring_to_bond",)),
    )
    _COLUMN_FIELDS = {"edge_index", "bond_to_atom", "lg_edge_index", "ring_to_atom", "ring_to_bond"}
    _INT16_FIELDS = _COLUMN_FIELDS | {"x", "edge_attr", "bond_attr", "lg_center_atom"}

    def __init__(self, base, *, ring_mode="uncapped_ragged") -> None:
        self.transform = None
        self._size = len(base)
        for ptr, *_ in self._ROW_GROUPS:
            setattr(self, ptr, torch.zeros(self._size + 1, dtype=torch.int64))
        self._fields = {}
        self._values = {}
        if not self._size:
            return

        graphs = iter(_cell_graphs(base))
        groups = {key: ptr for ptr, _, _, keys in self._ROW_GROUPS for key in keys}
        storage_dtypes = dict.fromkeys(self._INT16_FIELDS, torch.int16)
        storage_dtypes.update(atom_spse=torch.float32, bond_spse=torch.float32, source_idx=torch.int64)
        if ring_mode == "legacy_capped":
            storage_dtypes["ring_size"] = torch.uint8
        else:
            # The number of chordless rings can exceed the local atom/bond index range.
            storage_dtypes.pop("ring_to_atom")
            storage_dtypes.pop("ring_to_bond")
        chunks = {}
        chunk_size = 4096
        for start in range(0, self._size, chunk_size):
            stop = min(start + chunk_size, self._size)
            lengths = {ptr: [] for ptr, *_ in self._ROW_GROUPS}
            pending = {key: [] for key in self._fields}
            for idx in range(start, stop):
                fields = extract_cellular_complex(next(graphs), ring_mode=ring_mode).to_dict()
                del fields["bond_batch"], fields["ring_batch"]
                if idx == 0:
                    for key, value in fields.items():
                        tensor = torch.is_tensor(value)
                        value = torch.as_tensor(value)
                        ptr = groups.get(key)
                        self._fields[key] = (ptr, value.dtype, value.shape if ptr is None else None, tensor)
                    chunks = {key: [] for key in fields}
                    pending = {key: [] for key in fields}
                if fields.keys() != self._fields.keys():
                    raise ValueError("Cell dataset graphs must share the same fields")
                for ptr, key, dim, _ in self._ROW_GROUPS:
                    lengths[ptr].append(fields[key].size(dim))
                for key, (ptr, dtype, shape, tensor) in self._fields.items():
                    value = fields[key] if tensor else torch.as_tensor(fields[key])
                    if value.dtype != dtype or (ptr is None and value.shape != shape):
                        raise ValueError(f"Inconsistent cell dataset field {key}")
                    if key in self._COLUMN_FIELDS:
                        value = value.t()
                    elif ptr is None:
                        value = value.reshape(1, -1)
                    pending[key].append(value)

            for ptr, counts in lengths.items():
                offsets = getattr(self, ptr)
                offsets[start + 1:stop + 1] = torch.tensor(counts).cumsum_(0).add_(offsets[start])
            for key, values in pending.items():
                joined = torch.cat(values, dim=0)
                packed = joined.to(storage_dtypes.get(key, joined.dtype))
                if packed.dtype != joined.dtype and not torch.equal(packed.to(joined.dtype), joined):
                    raise ValueError(f"Cell dataset field {key} exceeds its compact dtype")
                chunks[key].append(packed)
            del pending, values, joined, packed

        for key, parts in chunks.items():
            self._values[key] = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            parts.clear()

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> CellData:
        if idx < 0:
            idx += self._size
        if not 0 <= idx < self._size:
            raise IndexError(idx)
        spans = {ptr: slice(*getattr(self, ptr)[idx:idx + 2].tolist()) for ptr, *_ in self._ROW_GROUPS}
        fields = {}
        for key, (ptr, dtype, shape, tensor) in self._fields.items():
            stored = self._values[key]
            value = stored[idx] if ptr is None else stored[spans[ptr]]
            if key in self._COLUMN_FIELDS:
                value = value.t().to(dtype=dtype, memory_format=torch.contiguous_format, copy=True)
            else:
                value = value.to(dtype=dtype, copy=True)
            if ptr is None:
                value = value.reshape(shape)
            fields[key] = value if tensor else value.item()
        fields["bond_batch"] = torch.zeros(fields["bond_attr"].shape[0], dtype=torch.long)
        fields["ring_batch"] = torch.zeros(fields["ring_size"].shape[0], dtype=torch.long)
        return CellData(**fields)


def attach_inputs(input_root, sidecar, data, *, ring_mode):
    return replace(
        data,
        train=_CellDataset(data.train, ring_mode=ring_mode),
        development=_CellDataset(data.development, ring_mode=ring_mode) if data.development is not None else None,
    )


def prepare_batch(batch, *, training: bool = False, ring_mode="uncapped_ragged"):
    if hasattr(batch, "bond_to_atom"):
        return batch
    tmp = Batch.from_data_list([
        extract_cellular_complex(g, ring_mode=ring_mode) for g in batch.to_data_list()
    ]).to(batch.x.device)
    for field in EXTRA_BATCH_FIELDS:
        setattr(batch, field, getattr(tmp, field))
    return batch


def _scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    src = src.float()
    out = src.new_zeros((dim_size, src.shape[1]))
    if src.numel() > 0:
        out.index_add_(0, index, src)
    return out


def _count(index, dim_size, like):
    cnt = like.new_zeros((dim_size, 1))
    if index.numel() > 0:
        cnt.index_add_(0, index, like.new_ones((index.numel(), 1)))
    return cnt.clamp_min_(1.0)


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int, cnt=None) -> torch.Tensor:
    out = _scatter_add(src, index, dim_size)
    if src.numel() > 0:
        out = out / (_count(index, dim_size, src) if cnt is None else cnt)
    return out


class BatchContext:
    def __init__(self, batch, bsz, like):
        n_a, n_b, n_r = batch.x.shape[0], batch.bond_attr.shape[0], batch.ring_size.shape[0]
        if n_b > 0:
            self.u, self.v = batch.bond_to_atom.unbind()
        self.has_lg = batch.lg_edge_index.numel() > 0
        if self.has_lg:
            self.src, self.dst = batch.lg_edge_index.unbind()
            self.c = batch.lg_center_atom
            self.other_src = self.u[self.src] + self.v[self.src] - self.c
            self.other_dst = self.u[self.dst] + self.v[self.dst] - self.c
        if n_r > 0:
            self.ra_a, self.ra_r = batch.ring_to_atom.unbind()
            self.rb_b, self.rb_r = batch.ring_to_bond.unbind()
            self.cnt_ra_r = _count(self.ra_r, n_r, like)
            self.cnt_rb_r = _count(self.rb_r, n_r, like)
            self.cnt_ra_a = _count(self.ra_a, n_a, like)
            self.cnt_rb_b = _count(self.rb_b, n_b, like)
        self.cnt_atom_graph = _count(batch.batch, bsz, like)
        self.cnt_bond_graph = _count(batch.bond_batch, bsz, like)
        self.cnt_ring_graph = _count(batch.ring_batch, bsz, like)


def _mlp(in_d: int, hid_d: int, out_d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_d, hid_d), nn.SiLU(), nn.Linear(hid_d, out_d))


class _SwiGLU(nn.Module):
    def __init__(self, d: int, hid: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w12 = nn.Linear(d, 2 * hid)
        self.w3 = nn.Linear(hid, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class CellBlock(nn.Module):
    """GNN+ Pre-LN SwiGLU cellular block: 0<->1, directed NB 1<->1, 0/1<->2, virtual hub."""

    def __init__(self, d_a: int = 144, d_b: int = 112, d_r: int = 112, d_v: int = 144) -> None:
        super().__init__()
        self.na, self.nb, self.nr, self.nv = nn.LayerNorm(d_a), nn.LayerNorm(d_b), nn.LayerNorm(d_r), nn.LayerNorm(d_v)
        self.b2a = _mlp(d_b + 2 * d_a, d_a, d_a)
        self.a2b = _mlp(d_b + 2 * d_a, d_b, d_b)
        self.lg_msg = nn.Linear(d_b + d_a, d_b)
        self.lg_gate = nn.Sequential(nn.Linear(2 * d_b + 2 * d_a, d_b), nn.Sigmoid())
        self.lg_out = nn.Linear(d_b, d_b)
        self.r_in = _mlp(d_r + d_a + d_b, d_r, d_r)
        self.r2a, self.r2b = nn.Linear(d_r, d_a), nn.Linear(d_r, d_b)
        self.v_upd = _mlp(d_v + d_a + d_b + d_r, d_v, d_v)
        self.v2a, self.v2b, self.v2r = nn.Linear(d_v, d_a), nn.Linear(d_v, d_b), nn.Linear(d_v, d_r)
        self.ffn_a = _SwiGLU(d_a, int(1.5 * d_a))
        self.ffn_b = _SwiGLU(d_b, int(1.5 * d_b))
        self.ffn_r = _SwiGLU(d_r, int(1.5 * d_r))

    def forward(self, h_a, h_b, h_r, h_v, batch, bsz: int, ctx=None, *, project_rings=False):
        na, nb, nr, nv = self.na(h_a), self.nb(h_b), self.nr(h_r), self.nv(h_v)
        n_a, n_b, n_r = na.shape[0], nb.shape[0], nr.shape[0]
        if n_b > 0:
            u, v = batch.bond_to_atom.unbind() if ctx is None else (ctx.u, ctx.v)
            na_u, na_v = na[u], na[v]
            pair_a = torch.cat((nb, na_u + na_v, (na_u - na_v).abs()), dim=-1)
            mb = self.b2a(pair_a)
            h_a = h_a + _scatter_add(mb, u, n_a) + _scatter_add(mb, v, n_a)
            h_b = h_b + self.a2b(pair_a)
        if (batch.lg_edge_index.numel() > 0 if ctx is None else ctx.has_lg):
            if ctx is None:
                src, dst = batch.lg_edge_index.unbind()
                c = batch.lg_center_atom
                other_src = u[src] + v[src] - c
                other_dst = u[dst] + v[dst] - c
            else:
                src, dst, c = ctx.src, ctx.dst, ctx.c
                other_src, other_dst = ctx.other_src, ctx.other_dst
            nb_src, nb_dst, na_c = nb[src], nb[dst], na[c]
            na_other_src = na[other_src]
            gate = self.lg_gate(torch.cat((nb_src, nb_dst, na_c, na[other_dst] - na_other_src), dim=-1))
            msg = self.lg_msg(torch.cat((nb_src, na_other_src - na_c), dim=-1))
            h_b = h_b + self.lg_out(_scatter_add(gate.float() * msg.float(), dst, n_b))
        if n_r > 0:
            if ctx is None:
                ra_a, ra_r = batch.ring_to_atom.unbind()
                rb_b, rb_r = batch.ring_to_bond.unbind()
                cnt_ra_r = cnt_rb_r = cnt_ra_a = cnt_rb_b = None
            else:
                ra_a, ra_r, rb_b, rb_r = ctx.ra_a, ctx.ra_r, ctx.rb_b, ctx.rb_r
                cnt_ra_r, cnt_rb_r, cnt_ra_a, cnt_rb_b = ctx.cnt_ra_r, ctx.cnt_rb_r, ctx.cnt_ra_a, ctx.cnt_rb_b
            ra_mean = _scatter_mean(na[ra_a], ra_r, n_r, cnt_ra_r)
            rb_mean = _scatter_mean(nb[rb_b], rb_r, n_r, cnt_rb_r)
            h_r = h_r + self.r_in(torch.cat((nr, ra_mean, rb_mean), dim=-1))
            nr2 = self.nr(h_r)
            ra = self.r2a(nr2).float()[ra_r] if project_rings else self.r2a(nr2[ra_r])
            rb = self.r2b(nr2).float()[rb_r] if project_rings else self.r2b(nr2[rb_r])
            h_a = h_a + _scatter_mean(ra, ra_a, n_a, cnt_ra_a)
            h_b = h_b + _scatter_mean(rb, rb_b, n_b, cnt_rb_b)
        va = _scatter_mean(na, batch.batch, bsz, None if ctx is None else ctx.cnt_atom_graph)
        vb = _scatter_mean(nb, batch.bond_batch, bsz, None if ctx is None else ctx.cnt_bond_graph)
        vr = _scatter_mean(nr, batch.ring_batch, bsz, None if ctx is None else ctx.cnt_ring_graph)
        h_v = h_v + self.v_upd(torch.cat((nv, va, vb, vr), dim=-1))
        nv2 = self.nv(h_v)
        h_a = h_a + self.v2a(nv2).float()[batch.batch]
        if n_b > 0:
            h_b = h_b + self.v2b(nv2).float()[batch.bond_batch]
        if n_r > 0:
            h_r = h_r + self.v2r(nv2).float()[batch.ring_batch]
        return h_a + self.ffn_a(h_a), h_b + self.ffn_b(h_b), h_r + self.ffn_r(h_r), h_v


class DeMolCIN(nn.Module):
    """Standalone Pure-2D cellular complex network with GNN+ SwiGLU & SPSE."""

    accepts_prepared_batch = True
    cached_context = True

    def __init__(self, d_a: int = 144, d_b: int = 112, d_r: int = 112, d_v: int = 144, num_layers: int = 8,
                 *, drop_path: float = 0.0, ring_mode="uncapped_ragged", readout_mode="atom_rms") -> None:
        super().__init__()
        self.drop_path = drop_path
        if ring_mode not in RING_MODES or readout_mode not in READOUT_MODES:
            raise ValueError("Unknown DeMol ring or readout mode")
        self.ring_mode, self.readout_mode = ring_mode, readout_mode
        self.atom_emb = AtomEncoder(d_a)
        self.bond_emb = BondEncoder(d_b)
        self.atom_spse_proj = nn.Linear(6, d_a)
        self.bond_spse_proj = nn.Linear(6, d_b)
        self.ring_emb = nn.Embedding(LEGACY_MAX_RING_SIZE + 1, d_r)
        self.virt_init = nn.Parameter(torch.zeros(1, d_v))
        nn.init.normal_(self.virt_init, std=0.02)
        self.blocks = nn.ModuleList([CellBlock(d_a, d_b, d_r, d_v) for _ in range(num_layers)])
        self.norm_a, self.norm_b, self.norm_r, self.norm_v = nn.LayerNorm(d_a), nn.LayerNorm(d_b), nn.LayerNorm(d_r), nn.LayerNorm(d_v)
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * d_a + d_b + d_r + d_v),
            nn.Linear(2 * d_a + d_b + d_r + d_v, d_a),
            nn.SiLU(),
            nn.Linear(d_a, 1),
        )

    def forward(self, batch) -> torch.Tensor:
        batch = prepare_batch(batch, ring_mode=self.ring_mode)
        bsz = int(batch.num_graphs)
        h_a = self.atom_emb(batch.x.long()) + self.atom_spse_proj(batch.atom_spse)
        if batch.bond_attr.shape[0] > 0:
            h_b = self.bond_emb(batch.bond_attr.long()) + self.bond_spse_proj(batch.bond_spse)
        else:
            h_b = h_a.new_zeros((0, self.bond_spse_proj.out_features))
        ring_size = batch.ring_size
        ring_bucket = ring_size.clamp_max(LEGACY_MAX_RING_SIZE)
        h_r = self.ring_emb(ring_bucket)
        if self.ring_mode == "uncapped_ragged":
            log_size = (ring_size.float() / LEGACY_MAX_RING_SIZE).clamp_min(1).log()
            h_r = h_r + F.pad(log_size[:, None], (0, h_r.shape[-1] - 1))
        h_v = self.virt_init.expand(bsz, -1)
        ctx = BatchContext(batch, bsz, h_a) if self.cached_context else None
        for block in self.blocks:
            incoming = (h_a, h_b, h_r, h_v)
            outgoing = block(*incoming, batch, bsz, ctx=ctx,
                             project_rings=self.ring_mode == "uncapped_ragged")
            if self.training and self.drop_path:
                probability = self.drop_path
                keep = (torch.rand((bsz, 1), device=h_a.device) >= probability).to(h_a.dtype)
                scales = (keep[batch.batch], keep[batch.bond_batch], keep[batch.ring_batch], keep)
                outgoing = tuple(old + (new - old) * (scale / (1 - probability))
                                 for old, new, scale in zip(incoming, outgoing, scales))
            h_a, h_b, h_r, h_v = outgoing
        ha, hb, hr, hv = self.norm_a(h_a), self.norm_b(h_b), self.norm_r(h_r), self.norm_v(h_v)
        atom_counts = None if ctx is None else ctx.cnt_atom_graph
        atom_stat = (_scatter_mean(ha.square(), batch.batch, bsz, atom_counts).clamp_min(1e-8).sqrt()
                     if self.readout_mode == "atom_rms" else _scatter_add(ha, batch.batch, bsz) * 0.1)
        return self.readout(torch.cat((
            _scatter_mean(ha, batch.batch, bsz, atom_counts),
            atom_stat,
            _scatter_mean(hb, batch.bond_batch, bsz, None if ctx is None else ctx.cnt_bond_graph),
            _scatter_mean(hr, batch.ring_batch, bsz, None if ctx is None else ctx.cnt_ring_graph),
            hv,
        ), dim=-1)).squeeze(-1).float()


def construct_family_model(recipe, state):
    return DeMolCIN(
        drop_path=0.10 if recipe.mode != "demol_cin" else 0.0,
        ring_mode="uncapped_ragged" if recipe.mode == FIXED_MODE else "legacy_capped",
        readout_mode="atom_rms" if recipe.mode == FIXED_MODE else "legacy_sum",
    )


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode not in {"demol_cin", "demol_cin_droppath", FIXED_MODE}:
        raise ValueError("Unknown DeMol-CIN mode")
    ring_mode = "uncapped_ragged" if mode == FIXED_MODE else "legacy_capped"
    return FamilyModePolicy(
        construct=construct_family_model,
        prepare_batch=partial(prepare_batch, ring_mode=ring_mode),
        attach_inputs=partial(attach_inputs, ring_mode=ring_mode),
        objective_name="degree_bond_local_ema999",
        standalone_model=True,
        extra_batch_fields=EXTRA_BATCH_FIELDS,
    )
