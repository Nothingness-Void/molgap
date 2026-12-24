"""Shared OGB topology checks for EdgeState training and CPU input preflight."""
from __future__ import annotations

from pathlib import Path


# These are the accepted fixed-dataset canonical identities. The K1 full
# identity also appears in its frozen trainer, which must not be rewritten.
PREFLIGHT_DATASETS = {
    ("neural_atom_k1", "1"): {
        "ogb-train-full": (
            "7d358a679d299bd5de6c5822e42dcef34b0e0b9fa9598c684709509c0b94021d"
        ),
    },
    ("edge_state_gps", "1"): {
        "ogb-train-100k": (
            "b087fb07b12b7610b0934283384e2f6eb2110422a3fdc2210c93be1deccf6879"
        ),
        "ogb-train-500k-scnet-v1": (
            "384553c8268447b8f7b83f5104073309e7f12755ab3fc29796dbf78f1914320b"
        ),
        "ogb-train-1m": (
            "e339e82f903d1381c65fd061c23e7403b72f16a79114a84b9822349555ae4017"
        ),
    },
}
OFFICIAL_ARCHIVE_SHA256 = (
    "628ae612a3de752160929d93d1584a75257ae156e7b13d91b133d8db62e6d701"
)
OFFICIAL_ROW_MANIFEST_SHA256 = (
    "c329fbde935324118f4f62aa6e2b01b209d6f54642549637853419deb1761c4b"
)


def graph_source_idx(batch):
    """Accepted PCQM graphs use row_index; newer callers may use source_idx."""
    import torch

    source = getattr(batch, "source_idx", None)
    row = getattr(batch, "row_index", None)
    if torch.is_tensor(row) and torch.is_tensor(getattr(batch, "ptr", None)):
        # PyG increments any key containing "index" by preceding node counts.
        offsets = batch.ptr[:-1].reshape(row.shape)
        row = row - offsets
    if source is None:
        source = row
    elif row is not None and (not torch.is_tensor(row) or not torch.equal(source, row)):
        raise ValueError("source_idx and row_index disagree")
    if not torch.is_tensor(source):
        raise ValueError("EdgeState batch is missing source_idx/row_index")
    return source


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
