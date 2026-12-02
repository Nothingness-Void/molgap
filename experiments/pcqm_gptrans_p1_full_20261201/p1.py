"""P1 500K distance input port (source cc822c1d0cf3), using only real 3D pairs."""
import hashlib
from types import SimpleNamespace

import torch
from torch import nn

from molgap.models.substrate import ModelSubstrate, SlotBinding, SlotName

ADDON = "dft_input"


class DistanceInput(nn.Module):
    def __init__(self, channels, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mlp = nn.Sequential(nn.Linear(64, channels), nn.GELU(), nn.Linear(channels, channels))
            self.head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels),
                                      nn.GELU(), nn.Linear(channels, 1))
        with torch.no_grad():
            for layers, generator in (
                ([self.mlp[0]], torch.Generator().manual_seed(seed + 7919)),
                ([self.head[1], self.head[3]], torch.Generator().manual_seed(seed)),
            ):
                for layer in layers:
                    bound = layer.in_features ** -0.5
                    layer.weight.uniform_(-bound, bound, generator=generator)
                    layer.bias.uniform_(-bound, bound, generator=generator)
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        self.register_buffer("centers", torch.linspace(0., 10., 64), persistent=False)
        self.state = None

    def forward(self, payload):
        return payload


def mount(model, seed):
    addon = DistanceInput(model.pair_channels, seed)
    substrate = ModelSubstrate(model, "gptrans_t")
    substrate.attach(ADDON, addon, SlotBinding("gptrans_t", SlotName.PRE_READOUT))
    substrate.seal()

    def mask_spatial(module, args, output):
        if addon.state is not None:
            return output.masked_fill(addon.state.only3d[:, None, None, None], 0.)

    def mask_bond(module, args, output):
        if addon.state is not None:
            return output.masked_fill(addon.state.only3d[addon.state.edge_graph, None], 0.)

    def add_distance(module, args, kwargs):
        if addon.state is not None:
            delta = nn.functional.pad(addon.state.delta, (1, 0, 1, 0))
            return (args[0], args[1] + delta, *args[2:]), kwargs

    def capture(module, args, output):
        if addon.state is not None:
            addon.state.final_pair = output[1]

    model.spatial_encoder.register_forward_hook(mask_spatial)
    model.bond_encoder.register_forward_hook(mask_bond)
    model.blocks[0].register_forward_pre_hook(add_distance, with_kwargs=True)
    model.blocks[-1].register_forward_hook(capture)
    return addon


def draw_modes(seed, rows, positions, valid):
    digest = hashlib.sha256(seed.to_bytes(8, "little") + rows.numpy().tobytes()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") >> 1)
    draw = torch.rand(len(rows), generator=generator).to(positions.device)
    noise = torch.randn(positions.shape, generator=generator).mul_(0.2).to(positions.device)
    use3d = (draw >= 0.40) & valid
    return use3d, use3d & (draw < 0.40 + 0.20), noise


def objective(model, addon, batch, rows, positions, valid, forward, recipe):
    layout = batch.execution_layout
    real = layout["mask"]
    size, widest = real.shape
    use3d, only3d, noise = draw_modes(recipe.seed, rows, positions, valid)
    graph, i, j = (real[:, :, None] & real[:, None, :] & use3d[:, None, None]).nonzero(as_tuple=True)
    packed = positions.new_zeros((size * widest, 6))
    packed[layout["flat_index"]] = torch.cat((positions, positions + noise), dim=1)
    packed = packed.view(size, widest, 6)
    differences = packed[graph, i] - packed[graph, j]
    clean = differences[:, :3].norm(dim=-1)
    noisy = differences[:, 3:].norm(dim=-1)
    features = torch.exp(-0.5 * ((noisy[:, None] - addon.centers) / (10. / 63)).square())
    encoded = addon.mlp(features)
    delta = encoded.new_zeros((size, widest, widest, model.pair_channels))
    delta[graph, i, j] = encoded
    state = SimpleNamespace(delta=delta.permute(0, 3, 1, 2), only3d=only3d,
                            edge_graph=layout["edges"][0], final_pair=None)
    addon.state = state
    try:
        prediction = forward(model, batch)
    finally:
        addon.state = None

    pair = state.final_pair.permute(0, 2, 3, 1)
    values = addon.head(pair[graph, i + 1, j + 1]).squeeze(-1).float()
    predicted = values.new_zeros((size, widest, widest))
    predicted[graph, i, j] = values
    # Both directions share a target. Symmetrize before the L1, as in P1 500K.
    upper = i < j
    aux = torch.where(upper, ((values + predicted[graph, j, i]) * 0.5 - clean).abs(), 0.).sum()
    aux = aux / upper.sum().clamp_min(1)
    gap = nn.functional.l1_loss(prediction.float(), (batch.y - recipe.target_mean_eV) / recipe.target_std_eV)
    return gap + 0.1 * aux, (gap.detach() * size, size)
