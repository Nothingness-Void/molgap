"""Leaf family model/input/loss operations; no trainer, dataset or platform owner."""
from __future__ import annotations


def make_gptrans_backbone(variant="reference"):
    from .gptrans import OGBGPTransTiny
    from .gptrans_variants import apply_variant
    from .gptrans_memory import apply_memory_variant
    apply = apply_memory_variant if variant in {"memory_value", "memory_message"} else apply_variant
    model = OGBGPTransTiny(node_channels=256, pair_channels=32, num_layers=12,
        num_heads=8, shortest_path_cap=20, dropout=.1, drop_path=.1, layer_scale=1., n_targets=1)
    return apply(model, variant)


def k1_forward(model, batch):
    return model(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch,
        batch.random_walk_pe,
    ).view(-1)



def k1_batch_to_device(batch, device, *, training: bool, auxiliary: bool = False):
    """Transfer only model/loss inputs; keep source IDs and boundaries on CPU."""
    fields = ["x", "edge_index", "edge_attr", "batch", "random_walk_pe"]
    if training:
        fields.append("y")
    if auxiliary:
        if not training:
            raise ValueError("Auxiliary inputs belong to training only")
        fields.append("chemical_fingerprint")
    return batch.to(device, *fields, non_blocking=True)
