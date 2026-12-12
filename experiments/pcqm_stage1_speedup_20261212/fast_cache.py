"""Result-preserving speedups for the GPTrans-T distance front and the C1 trainer. Nothing here changes any number.

Everything cached depends only on the fixed batch topology (never on weights or random draws), and is computed by the
original functions on first use, so a cached run is bit-identical to an uncached one:

* device batches stay on the GPU between passes (batches are fixed and size-sorted, only their order is shuffled);
* shortest paths, adjacency, degree and the key-padding mask are computed once per batch, not once per forward
  (C1 runs two backbones on the same batch, the front one);
* `pair_index` (a `nonzero`, which forces a host-device sync) and `true_bins` are computed once per batch;
* the C1 train batches are collated once instead of once per pass.

`install()` must run before any model is constructed and before `engine` / `train` / `exrbf_train` are imported, because those
modules bind `to_device`, `pair_index` and `true_bins` by name. Budget: env FASTCACHE_GB (default 3.0) of GPU memory.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # as engine.py; must precede the first CUDA matmul

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEURAL = ROOT / "experiments" / "pcqm_tgt_neural_dist_500k_20261204"
EXRBF = ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"
CEILING = ROOT / "experiments" / "pcqm_stage1_ceiling_push_20261211"
STATS = dict(hits=0, built=0, rejected=0, cached_bytes=0)
_ENTRIES = {}  # id(cpu batch) -> (cpu batch, device batch); the cpu reference keeps the id alive


def setup_paths():
    sys.path[:0] = [str(HERE), str(CEILING), str(NEURAL), str(EXRBF), str(ROOT / "src")]
    sys.dont_write_bytecode = True


def light_shards():
    """Benchmark only: make every Cohort read just the first train shard and the first dev shard (SHA-checked as usual)."""
    import sidecar
    original = sidecar.read_json

    def one_shard(path):
        data = original(path)
        if isinstance(data, dict) and "geometry_shards" in data:
            items = data["geometry_shards"]
            data = dict(data, geometry_shards=[i for i in items if i["role"] == "train"][:1]
                        + [i for i in items if i["role"] != "train"][:1])
        return data

    sidecar.read_json = one_shard


def tree_bytes(value):
    import torch
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tree_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tree_bytes(v) for v in value)
    return 0


def build_static(model, layout, device):
    """Weight-independent dense inputs of one batch (adjacency-derived), computed once and kept on the layout."""
    import torch
    static = layout.get("_static")
    if static is None or static["cap"] != model.shortest_path_cap:
        size, maximum, mask = layout["batch_size"], layout["max_nodes"], layout["mask"]
        graph, source, target = layout["edges"]
        adjacency = torch.zeros((size, maximum, maximum), dtype=torch.bool, device=device)
        adjacency[graph, source, target] = True
        degree = adjacency.sum(-1).clamp_max(511)
        spatial = model._shortest_path(adjacency, mask[:, None, :] & mask[:, :, None])
        full_mask = torch.cat((torch.ones(size, 1, dtype=torch.bool, device=device), mask), 1)
        static = layout["_static"] = dict(cap=model.shortest_path_cap, degree=degree, spatial=spatial,
                                          padding=~full_mask[:, None, None, :])
    return static


def _add_bonds(pair, graph, source, target, bond):
    """pair[g, :, s, t] += bond for unique (g, s, t) plus zero-valued padding duplicates, as an accumulating index_put."""
    table = pair.permute(0, 2, 3, 1)  # (B, L, L, C) view
    return table.index_put((graph, source, target), bond, accumulate=True).permute(0, 3, 1, 2)


def cached_dense_inputs(model, x, edge_index, edge_attr, batch):
    """backend.dense_inputs with the weight-independent parts memoized on the (persistent) execution layout.

    If the layout carries a padded `pack` (padded.py) the same arithmetic runs on its static-shape tensors instead.
    """
    import torch
    layout = model._execution_layout
    size, maximum = layout["batch_size"], layout["max_nodes"]
    pack = layout.get("pack")
    if pack is not None:
        embedded = model.atom_encoder(pack["atoms"].long())
        embedded = torch.where(pack["atom_mask"][:, None], embedded, torch.zeros_like(embedded)).view(size, maximum, -1)
        graph, source, target = pack["eg"], pack["es"], pack["et"]
        static = pack
        bond = model.bond_encoder(pack["edge_attr"].long())
        bond = torch.where(pack["emask"][:, None], bond, torch.zeros_like(bond))
    else:
        embedded = model.atom_encoder(x.long())
        dense = embedded.new_zeros((size * maximum, embedded.shape[-1]))
        dense[layout["flat_index"]] = embedded
        embedded = dense.view(size, maximum, -1)
        graph, source, target = layout["edges"]
        static = build_static(model, layout, x.device)
        bond = model.bond_encoder(edge_attr.long())
    embedded = embedded + model.in_degree_encoder(static["degree"]) + model.out_degree_encoder(static["degree"])
    token = model.graph_token.expand(size, -1, -1)
    node = model.input_dropout(model.node_norm(torch.cat((token, embedded), dim=1)))
    pair = model.spatial_encoder(static["spatial"]).permute(0, 3, 1, 2)
    if pack is not None:
        pair = _add_bonds(pair, graph, source, target, bond)
    else:
        pair[graph, :, source, target] += bond
    full = pair.new_zeros(size, model.pair_channels, maximum + 1, maximum + 1)
    full[:, :, 1:, 1:] = pair
    full[:, :, 0:1, :] += model.virtual_pair
    full[:, :, 1:, 0:1] += model.virtual_pair
    return node, full, static["padding"]


def install(cache_c1_batches=True):
    """Patch sidecar / backend in place. Returns the stats dict and the byte budget."""
    setup_paths()
    import molgap.gptrans_execution_backend as backend
    import sidecar

    backend.dense_inputs = cached_dense_inputs  # bind_model_layout reads this name when a model is constructed
    budget = float(os.environ.get("FASTCACHE_GB", "3.0")) * 1e9
    original_to_device, original_pair_index, original_true_bins = sidecar.to_device, sidecar.pair_index, sidecar.true_bins

    def to_device(batch, device="cuda"):
        entry = _ENTRIES.get(id(batch)) if device == "cuda" else None
        if entry is not None:
            STATS["hits"] += 1
            return entry[1]
        moved = original_to_device(batch, device)
        estimate = 2.8 * tree_bytes([getattr(moved, k) for k in ("x", "edge_index", "edge_attr", "batch", "y", "pos", "valid_mol")]
                                     + [moved.execution_layout])  # statics (spatial, pairs, bins) added on first use
        if device == "cuda" and STATS["cached_bytes"] + estimate <= budget:
            _ENTRIES[id(batch)] = (batch, moved)
            STATS["cached_bytes"] += estimate
            STATS["built"] += 1
        else:
            STATS["rejected"] += 1
        return moved

    def pair_index(batch, *, only_valid=True):
        layout = batch.execution_layout
        key = ("pairs", only_valid)
        if key not in layout:
            layout[key] = original_pair_index(batch, only_valid=only_valid)
        return layout[key]

    def true_bins(batch, graph, i, j, dense=None):
        layout = batch.execution_layout
        key = ("bins", id(graph))
        if dense is not None:
            return original_true_bins(batch, graph, i, j, dense)
        if key not in layout:
            layout[key] = original_true_bins(batch, graph, i, j)  # `graph` lives in the layout too, so its id is stable
        return layout[key]

    sidecar.to_device, sidecar.pair_index, sidecar.true_bins = to_device, pair_index, true_bins
    import atexit
    import torch

    def report():
        if torch.cuda.is_available():
            print("FASTCACHE " + str(dict(STATS, allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 3),
                                          estimated_gb=round(STATS["cached_bytes"] / 1e9, 3), entries=len(_ENTRIES))), flush=True)

    atexit.register(report)
    if cache_c1_batches:
        import runtime  # imports engine; both now see the patched sidecar
        original_getitem = runtime.Batches.__getitem__
        memo = {}

        def getitem(self, index):
            if self.cohort.role != "train":
                return original_getitem(self, index)
            key = (id(self), index)
            if key not in memo:
                memo[key] = original_getitem(self, index)
            return memo[key]

        runtime.Batches.__getitem__ = getitem
    return dict(stats=STATS, budget=budget)
