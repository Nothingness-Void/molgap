"""GPTrans-T PairNorm (5.87M, LayerNorm only) with TGT M1 / M2 pair-channel hooks."""
import torch
from torch import nn
from torch.nn import functional as F

from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.gptrans_execution_backend import bind_model_layout, prepared_forward
from molgap.v4_runtime import state_dict_sha256

from sidecar import BIN_CENTERS, DELTA, NBINS, centers_to_distance, pair_index

PARAMS = 5_871_201
RBF_CENTERS = 64
RBF_MAX = 8.5


def bare_backbone():
    model = bind_model_layout(construct_family_model(None, None))
    assert_no_batchnorm(model)
    return model


def assert_no_batchnorm(model):
    bad = [n for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert not bad, f"BatchNorm present: {bad}"
    return True


def dist_head(channels=32):
    return nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU(), nn.Linear(128, NBINS))


class DistanceInput(nn.Module):
    """Noisy/predicted distances (clipped to [0, 8.5] A) -> 64 Gaussian RBF -> 2-layer MLP with zero-init last layer."""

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


class TGTNet(nn.Module):
    """role 'm1': 64-bin head on blocks[-1] pair. role 'm2': + distance input at blocks[0], same head as denoiser."""

    def __init__(self, role):
        super().__init__()
        assert role in ("m1", "m2")
        self.role = role
        self.backbone = bare_backbone()
        channels = self.backbone.pair_channels
        self.head = dist_head(channels)
        self.dist_in = DistanceInput(channels) if role == "m2" else None
        self._delta = self._pair = None
        blocks = self.backbone.blocks

        def inject(module, args, kwargs):
            if self._delta is not None:
                return (args[0], args[1] + F.pad(self._delta, (1, 0, 1, 0)), *args[2:]), kwargs

        def capture(module, args, output):
            self._pair = output[1]

        blocks[0].register_forward_pre_hook(inject, with_kwargs=True)
        blocks[-1].register_forward_hook(capture)

    def forward(self, batch, delta=None):
        """Returns (normalized gap prediction (B,), final pair (B, C, L+1, L+1))."""
        self._delta, self._pair = delta, None
        try:
            gap = prepared_forward(self.backbone, batch)
        finally:
            self._delta = None
        pair, self._pair = self._pair, None
        return gap, pair

    def logits(self, pair, graph, i, j):
        """64-bin logits on symmetrized final pair features at (graph, i, j) (atom indices without the virtual node)."""
        table = pair.permute(0, 2, 3, 1)
        feature = 0.5 * (table[graph, i + 1, j + 1] + table[graph, j + 1, i + 1])
        return self.head(feature).float()


def weight_hash(module):
    return state_dict_sha256(module.state_dict())


class FrozenSampler:
    """Frozen M1: Dropout stays on (train mode) under no_grad; mode bin center per pair; overflow bin = 8.2 A."""

    def __init__(self, m1):
        self.m1 = m1
        for p in m1.parameters():
            p.requires_grad_(False)
        self.sha = weight_hash(m1)

    @torch.no_grad()
    def distances(self, batch, stochastic=True, mode="argmax"):
        """Dense symmetric (B, L, L) distances. "argmax" = bin center of the mode (Stage 3 training, K=1);
        "sample" = one Categorical draw per pair i < j, mirrored to j > i so d_ji = d_ij."""
        assert mode in ("argmax", "sample")
        self.m1.train(stochastic)
        _, pair = self.m1(batch)
        mask = batch.execution_layout["mask"]
        graph, i, j = pair_index(batch, only_valid=False)
        logits = self.m1.logits(pair, graph, i, j)
        bins = logits.argmax(-1) if mode == "argmax" else torch.distributions.Categorical(logits=logits).sample()
        value = centers_to_distance(bins)
        dense = mask.new_zeros(mask.shape + (mask.shape[1],), dtype=torch.float32)
        dense[graph, i, j] = value
        dense[graph, j, i] = value
        return dense

    def assert_unchanged(self):
        assert weight_hash(self.m1) == self.sha, "Frozen M1 weights changed"
        return True


def soft_bin_targets(distance):
    """(P, 64) targets: d < 8 A -> Gaussian (sigma = one bin) over bins 0..62 normalized to 1; d >= 8 A -> one-hot bin 63."""
    centers = BIN_CENTERS.to(distance.device)
    weight = torch.exp(-0.5 * ((distance[:, None] - centers[None, :NBINS - 1]) / DELTA).square())
    target = torch.zeros(len(distance), NBINS, device=distance.device)
    target[:, :NBINS - 1] = weight / weight.sum(-1, keepdim=True).clamp_min(1e-30)
    overflow = distance >= 8.0
    target[overflow] = 0.0
    target[overflow, NBINS - 1] = 1.0
    return target


def molecule_mean_ce(logits, bins, graph, size, soft=None):
    """Per-molecule mean CE averaged over molecules that have at least one valid pair; `soft` (P, 64) replaces the one-hot target."""
    if soft is None:
        ce = F.cross_entropy(logits, bins, reduction="none")
    else:
        ce = -(soft * F.log_softmax(logits, -1)).sum(-1)
    count = torch.bincount(graph, minlength=size)
    per_molecule = torch.zeros(size, device=ce.device).index_add_(0, graph, ce) / count.clamp_min(1)
    return per_molecule.sum() / (count > 0).sum().clamp_min(1), ce.mean()
