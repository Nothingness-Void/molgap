"""P1 distance input and a training-only Transformer-M position head."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.gptrans_execution_backend import bind_model_layout, prepared_forward

SEED = 42
SIGMA = 0.2
WEIGHT = 0.05
ARCHITECTURE = "degree_bond_local_pair_update_norm_ema999"


def backbone():
    return bind_model_layout(construct_family_model(None, None))


def digest(model):
    h = hashlib.sha256()
    for value in model.state_dict().values():
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class P1DistanceInput(nn.Module):
    """The P1 64-kernel, zero-output-initialized initial pair update."""
    def __init__(self, channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mlp = nn.Sequential(nn.Linear(64, channels), nn.GELU(), nn.Linear(channels, channels))
        generator = torch.Generator().manual_seed(SEED + 7919)
        with torch.no_grad():
            bound = self.mlp[0].in_features ** -0.5
            self.mlp[0].weight.uniform_(-bound, bound, generator=generator)
            self.mlp[0].bias.uniform_(-bound, bound, generator=generator)
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        self.register_buffer("centers", torch.linspace(0., 10., 64), persistent=False)

    def forward(self, pos, pairs):
        graph, i, j = pairs
        distances = (pos[graph, i] - pos[graph, j]).norm(dim=-1)
        basis = torch.exp(-0.5 * ((distances[:, None] - self.centers) / (10. / 63)).square())
        encoded = self.mlp(basis)
        batch, width = pos.shape[:2]
        delta = encoded.new_zeros((batch, width, width, encoded.shape[-1]))
        delta[graph, i, j] = encoded
        return F.pad(delta.permute(0, 3, 1, 2), (1, 0, 1, 0))


class PositionHead(nn.Module):
    """Eq. 6 with GPTrans pair-biased attention and a shared linear map for x/y/z."""
    def __init__(self, node_channels, pair_channels):
        super().__init__()
        attention_channels = 32
        self.qk = nn.Linear(node_channels, 2 * attention_channels, bias=False)
        self.pair_bias = nn.Conv2d(pair_channels, 1, 1, bias=False)
        self.value = nn.Linear(node_channels, node_channels, bias=False)
        self.output = nn.Linear(node_channels, 1, bias=False)
        self.scale = attention_channels ** -0.5

    def forward(self, node, pair, pos, real):
        q, k = self.qk(node).chunk(2, dim=-1)
        logits = (q @ k.transpose(-2, -1)) * self.scale + self.pair_bias(pair).squeeze(1)
        attention = logits.masked_fill(~real[:, None, :], -torch.inf).softmax(-1)
        values = self.output(self.value(node)).squeeze(-1)
        displacement = pos[:, :, None] - pos[:, None, :]
        unit = displacement / (displacement.norm(dim=-1, keepdim=True) + 1e-6)
        return ((attention * values[:, None, :]).unsqueeze(-1) * unit).sum(2) * real.unsqueeze(-1)


class JointModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = backbone()
        self.distance = P1DistanceInput(self.backbone.pair_channels)

    def forward(self, batch, geometry=None, head=None):
        if geometry is None:
            return prepared_forward(self.backbone, batch)
        pos, pairs = geometry
        delta = self.distance(pos, pairs)
        captured = []

        def add_distance(_block, args, kwargs):
            return (args[0], args[1] + delta, *args[2:]), kwargs

        hook = self.backbone.blocks[0].register_forward_pre_hook(add_distance, with_kwargs=True)
        capture = self.backbone.blocks[-1].register_forward_hook(
            lambda _block, _args, value: captured.append(value)) if head is not None else None
        try:
            gap = prepared_forward(self.backbone, batch)
        finally:
            hook.remove()
            if capture is not None:
                capture.remove()
        if head is None:
            return gap
        node, pair = captured.pop()
        return gap, head(node[:, 1:], pair[:, :, 1:, 1:], pos, batch.execution_layout["mask"])
