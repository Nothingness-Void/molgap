"""GPTrans-T PairNorm with true-bond messages, the 64-bin pair head and the two distance inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_execution_backend import bind_model_layout, prepared_forward
from molgap.gptrans_variants import normalized_pair_block
from molgap.v4_runtime import state_dict_sha256

from .data import BIN_CENTERS, NBINS

PARAMS = 5_871_201
RBF_CENTERS, RBF_MAX = 64, 8.5
HALF = dict(num_layers=8, node_channels=216)  # the 3.0M-parameter front


# Copied from molgap.gptrans_bond_local (same tensors, same construction order): that module's policy() import pulls
# the whole family training stack into every packaged kernel.
class BondLocalBlock(nn.Module):
    """Unnormalized true-bond sum before the block, with an identity initial bypass."""

    def __init__(self, block, channels, pair_channels):
        super().__init__()
        self.core = block
        self.norm = nn.LayerNorm(channels)
        self.message = nn.Sequential(nn.Linear(2 * channels + pair_channels, 64), nn.GELU())
        self.output = nn.Linear(64, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, node, pair, padding, edges, *, flat_target):
        graph, source, target = edges
        clean = self.norm(node)
        message = self.output(self.message(torch.cat(
            (clean[graph, source], clean[graph, target], pair[graph, :, source, target]), -1)))
        update = node.new_zeros(node.shape[0] * node.shape[1], node.shape[-1])
        update.index_add_(0, flat_target, message)
        return self.core(node + update.view_as(node), pair, padding)


class BondLocalGPTrans(OGBGPTransTiny):
    def forward(self, x, edge_index, edge_attr, batch, random_walk_pe=None):
        node, pair, padding = self._dense_inputs(x, edge_index, edge_attr, batch)
        graph, source, target = self._local_edges(edge_index, batch, len(x))
        edges = (graph, source + 1, target + 1)
        flat_target = graph * node.shape[1] + edges[2]
        for block in self.blocks:
            node, pair = block(node, pair, padding, edges, flat_target=flat_target)
        return self.readout(torch.cat((node[:, 0], pair[:, :, 0, 0]), -1))


def backbone(seed=42, shape=None):
    """Seeded inside fork_rng, so the caller's RNG does not move. shape=None is the 5.87M model; HALF is smaller."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = OGBGPTransTiny(**(shape or {}))
        with torch.no_grad():
            model.in_degree_encoder.weight.mul_(.0897)
            model.out_degree_encoder.weight.mul_(.0897)
        model.__class__ = BondLocalGPTrans
        width = model.node_norm.normalized_shape[0]
        model.blocks = nn.ModuleList(BondLocalBlock(block, width, model.pair_channels) for block in model.blocks)
    for block in model.blocks:
        block.core = normalized_pair_block(block.core, "pair_update_norm")
    if shape is None and sum(p.numel() for p in model.parameters()) != PARAMS:
        raise ValueError("Backbone parameter count differs")
    return bind_model_layout(model)


class DistanceInput(nn.Module):
    """Distances (clipped to [0, 8.5] A) -> 64 Gaussian RBF -> 2-layer MLP with zero-init last layer."""

    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(RBF_CENTERS, channels), nn.GELU(), nn.Linear(channels, channels))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.register_buffer("centers", torch.linspace(0.0, RBF_MAX, RBF_CENTERS), persistent=False)

    def forward(self, distance, mask):
        """distance (B, L, L) -> pair bias (B, C, L, L); zero on the diagonal and padding."""
        size, widest = mask.shape
        real = mask[:, :, None] & mask[:, None, :]
        real = real & ~torch.eye(widest, dtype=torch.bool, device=mask.device)
        graph, i, j = real.nonzero(as_tuple=True)
        clipped = distance[graph, i, j].clamp(0.0, RBF_MAX)
        features = torch.exp(-0.5 * ((clipped[:, None] - self.centers) / (RBF_MAX / (RBF_CENTERS - 1))).square())
        encoded = self.mlp(features)
        delta = encoded.new_zeros((size, widest, widest, encoded.shape[-1]))
        delta[graph, i, j] = encoded
        return delta.permute(0, 3, 1, 2)


class ExpectedRBFDistanceInput(DistanceInput):
    """The back's input: expected RBF, entropy and spread of the front's bin probabilities."""

    def __init__(self, channels, *, device=None):
        super().__init__(channels)
        self.mlp[0] = nn.Linear(RBF_CENTERS + 2, channels)
        with torch.no_grad():
            self.mlp[0].weight[:, RBF_CENTERS:].zero_()
        self.to(device)
        bins = BIN_CENTERS.to(self.centers.device)
        difference = (bins.clamp(0.0, RBF_MAX)[:, None] - self.centers) / (RBF_MAX / (RBF_CENTERS - 1))
        self.register_buffer("rbf_table", torch.exp(-0.5 * difference.square()), persistent=False)
        self.register_buffer("bin_centers", bins, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_pretrained(cls, original):
        linear = original.mlp[0]
        result = cls(linear.out_features, device=linear.weight.device)
        result.mlp[0].weight[:, :RBF_CENTERS].copy_(linear.weight)
        result.mlp[0].bias.copy_(linear.bias)
        result.mlp[2].load_state_dict(original.mlp[2].state_dict())
        return result

    def features(self, probs):
        with torch.autocast(probs.device.type, enabled=False):
            expected_rbf = probs @ self.rbf_table
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(NBINS)
            mean = (probs * self.bin_centers).sum(-1, keepdim=True)
            variance = (probs * (self.bin_centers - mean).square()).sum(-1, keepdim=True)
            std = variance.clamp_min(1e-12).sqrt() / 2.0
        return torch.cat((expected_rbf, entropy, std), dim=-1)

    def forward(self, probs, mask, indices):
        graph, i, j = indices
        encoded = self.mlp(self.features(probs))
        delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
        delta[graph, i, j] = delta[graph, j, i] = encoded
        return delta.permute(0, 3, 1, 2)


class TGTNet(nn.Module):
    """role "m1": 64-bin head on the last pair state. "m2": also a distance input at block 0.

    Built from the caller's RNG except the backbone, which uses init_seed. `kernel` (set by fast.enable) replaces
    the backbone forward; parameters and state_dict keys do not change.
    """

    def __init__(self, role, init_seed=42, shape=None):
        super().__init__()
        assert role in ("m1", "m2")
        self.role, self.kernel = role, None
        self.backbone = backbone(init_seed, shape)
        channels = self.backbone.pair_channels
        self.head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU(), nn.Linear(128, NBINS))
        self.dist_in = DistanceInput(channels) if role == "m2" else None
        self._delta = self._pair = None

        def inject(module, args, kwargs):
            if self._delta is not None:
                return (args[0], args[1] + F.pad(self._delta, (1, 0, 1, 0)), *args[2:]), kwargs

        def capture(module, args, output):
            self._pair = output[1]

        self.backbone.blocks[0].register_forward_pre_hook(inject, with_kwargs=True)
        self.backbone.blocks[-1].register_forward_hook(capture)

    def forward(self, batch, delta=None):
        """(normalized gap prediction (B,), final pair (B, C, L+1, L+1)); delta is (B, C, L, L)."""
        if self.kernel is not None:
            return self.kernel(self, batch, delta)
        self._delta, self._pair = delta, None
        try:
            gap = prepared_forward(self.backbone, batch)
        finally:
            self._delta = None
        pair, self._pair = self._pair, None
        return gap, pair

    def logits(self, pair, graph, i, j):
        """64-bin logits on the symmetrized pair state at (graph, i, j), indices without the virtual node."""
        table = pair.permute(0, 2, 3, 1)
        return self.head(0.5 * (table[graph, i + 1, j + 1] + table[graph, j + 1, i + 1])).float()


def load(role, path, device="cuda", sha256=None):
    """A stored front ("m1", also the half front under its "core." keys) or pretrained back ("m2")."""
    if sha256 is not None:
        from molgap.training_reproducibility import sha256_file
        if sha256_file(path) != sha256:
            raise ValueError(f"Not the expected checkpoint: {path}")
    weights = torch.load(path, map_location="cpu", weights_only=False)["model"]
    half = any(key.startswith("core.") for key in weights)
    model = TGTNet(role, shape=HALF if half else None).to(device)
    model.load_state_dict({k.removeprefix("core."): v for k, v in weights.items()}, strict=True)
    return model


def weight_hash(module):
    return state_dict_sha256(module.state_dict())


def molecule_mean_ce(logits, bins, graph, size):
    """Per-molecule mean CE averaged over molecules with at least one valid pair, and the plain pair mean."""
    ce = F.cross_entropy(logits, bins, reduction="none")
    count = torch.bincount(graph, minlength=size)
    per_molecule = torch.zeros(size, device=ce.device).index_add_(0, graph, ce) / count.clamp_min(1)
    return per_molecule.sum() / (count > 0).sum().clamp_min(1), ce.mean()
