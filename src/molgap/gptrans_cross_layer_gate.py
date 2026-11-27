"""Competitive per-atom mixing on the retained BondLocal+PairNorm backbone."""
import torch
from torch import nn

from .gptrans_bond_pair_norm import construct_family_model
from .models.substrate import ModelSubstrate, SlotBinding, SlotName

SHALLOW_IDX = 2
READ_IDX = 8
SELF_MODE = "gptrans_cross_layer_self"
SHALLOW_MODE = "gptrans_cross_layer_shallow"
ADDON_NAME = "cross_layer_gate"
HEADS = 8


class CrossLayerGateAddon(nn.Module):
    def __init__(self, channels, seed, mode):
        super().__init__()
        self.mode = mode
        self.enabled = True
        self._shallow = None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.norm_cur = nn.LayerNorm(channels)
            self.norm_src = nn.LayerNorm(channels)
            self.score_cur = nn.Linear(channels, HEADS)
            self.score_src = nn.Linear(channels, HEADS)
            self.val_cur = nn.Linear(channels, channels)
            self.val_src = nn.Linear(channels, channels)
            self.out_proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, payload):
        return payload  # The substrate owns registration; block hooks own execution.

    def capture(self, module, args, output):
        if self.enabled:
            self._shallow = output[0]

    def mix(self, module, args):
        node, pair, padding, edges = args
        shallow, self._shallow = self._shallow, None
        if not self.enabled:
            return args
        source = shallow if self.mode == SHALLOW_MODE else node
        current, source = self.norm_cur(node), self.norm_src(source)
        logits = torch.stack((self.score_cur(current), self.score_src(source)), dim=-1)
        weights = logits.softmax(dim=-1)
        shape = (*node.shape[:2], HEADS, node.shape[-1] // HEADS)
        cur_v, src_v = self.val_cur(current).view(shape), self.val_src(source).view(shape)
        mixed = weights[..., :1] * cur_v + weights[..., 1:] * src_v
        delta = self.out_proj(mixed.reshape_as(node))
        # GPTrans broadcasts its key mask as [B, 1, 1, N].
        mask = padding.reshape(node.shape[:2]).unsqueeze(-1)
        return node + delta.masked_fill(mask, 0), pair, padding, edges

    def clear(self, module, args, output):
        self._shallow = None


def mount(recipe, model):
    addon = CrossLayerGateAddon(model.node_channels, recipe.seed, recipe.mode)
    ModelSubstrate(model, "gptrans_t").attach(
        ADDON_NAME, addon, SlotBinding("gptrans_t", SlotName.PRE_READOUT))
    model.blocks[SHALLOW_IDX].register_forward_hook(addon.capture)
    model.blocks[READ_IDX].register_forward_pre_hook(addon.mix)
    model.register_forward_hook(addon.clear, always_call=True)
    return model


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode not in (SELF_MODE, SHALLOW_MODE):
        raise ValueError("Unknown GPTrans cross-layer gate mode")
    return FamilyModePolicy(construct=construct_family_model, mount=mount,
                            objective_name="degree_bond_local_ema999")
