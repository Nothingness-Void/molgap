"""Load one packed OGB topology shard."""
from __future__ import annotations

from pathlib import Path


OFFICIAL_ARCHIVE_SHA256 = (
    "628ae612a3de752160929d93d1584a75257ae156e7b13d91b133d8db62e6d701"
)


def load_packed_topology_shard(path: Path):
    """Load a trusted, SHA-verified PyG (data, slices) shard on CPU."""
    from torch_geometric.data import InMemoryDataset

    from .v4_runtime import torch_load_compat

    class PackedGraphDataset(InMemoryDataset):
        def __init__(self, source: Path):
            super().__init__(root=None)
            self.data, self.slices = torch_load_compat(
                source, map_location="cpu", weights_only=False, mmap=True,
            )

    return PackedGraphDataset(Path(path))
