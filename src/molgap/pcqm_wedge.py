"""Sparse topology-wedge cache primitives used by accepted PCQM graph caches."""
from __future__ import annotations

from torch_geometric.data import Data


class WedgeData(Data):
    """PyG data whose wedge pairs index directed edges rather than nodes."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "wedge_edge_ids":
            return int(self.edge_index.shape[1])
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "wedge_edge_ids":
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)

