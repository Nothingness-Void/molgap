"""C1 back-end shapes: the 12-layer PairNorm BondLocal GPTrans-T of src, with node/pair width and depth configurable."""
import torch
from torch import nn

import models  # experiments/pcqm_tgt_neural_dist_500k_20261204/models.py (the trainer puts it on sys.path)
from models import TGTNet, assert_no_batchnorm

from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_execution_backend import bind_model_layout
from molgap.gptrans_variants import normalized_pair_block

SHAPE_KEYS = ("node_channels", "pair_channels", "num_layers", "num_heads")


def shaped_backbone(shape, init_seed=42):
    """src/molgap/gptrans_bond_local.make_bond_local_model + gptrans_bond_pair_norm, at the given shape (no 5,871,201 assert).
    `init_seed` seeds the backbone init; 42 (default) is the seed every earlier run used."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        model = OGBGPTransTiny(**shape)
        with torch.no_grad():
            model.in_degree_encoder.weight.mul_(.0897)
            model.out_degree_encoder.weight.mul_(.0897)
        model.__class__ = BondLocalGPTrans
        model.blocks = nn.ModuleList(BondLocalBlock(block, channels=shape["node_channels"],
                                                    pair_channels=shape["pair_channels"]) for block in model.blocks)
    for block in model.blocks:
        block.core = normalized_pair_block(block.core, "pair_update_norm")
    model = bind_model_layout(model)
    assert_no_batchnorm(model)
    return model


def build_back(cfg, init_seed=42):
    """TGTNet('m2') whose backbone has the configured shape (TGTNet itself is not edited)."""
    shape = {key: cfg[key] for key in SHAPE_KEYS}
    original = models.bare_backbone
    models.bare_backbone = lambda: shaped_backbone(shape, init_seed)
    try:
        return TGTNet("m2")
    finally:
        models.bare_backbone = original


def assert_total(model, cfg):
    total = sum(p.numel() for p in model.parameters())
    if total != cfg["expected_total_params"]:
        raise ValueError(f"Parameter count {total} differs from expected_total_params {cfg['expected_total_params']}")
    return total
