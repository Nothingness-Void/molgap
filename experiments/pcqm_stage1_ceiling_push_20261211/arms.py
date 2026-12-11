"""500K front-half screening arms on top of the accepted M1 (GPTrans-T PairNorm + 64-bin head).

base     M1 itself (scoring only; the trained baseline is the existing M1_molmean)
recycle  pass 1 distance distribution -> zero-init MLP -> pair input of pass 2 (train: 50% one pass, 50% two)
tri      one triplet-attention pair update after blocks 2, 5, 8, 11 (every third layer, before the head's block)
tri_recycle  both
l1head   base + continuous distance head trained with L1 next to the bin cross-entropy
fine     base with every 0.127 A bin split in 4 (253 classes)
reg      base with dropout and drop-path doubled (500K M1 dev cross-entropy turns up after pass 30)
distill  base, target = 0.5 true bin + 0.5 full-data M1 distribution (teacher seen only at training time)
"""
import torch
from torch import nn
from torch.nn import functional as F

from molgap.gptrans import DropPath
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_execution_backend import bind_model_layout
from molgap.gptrans_variants import normalized_pair_block

from models import TGTNet, dist_head, molecule_mean_ce
from sidecar import DELTA, pair_index, true_bins

ARCHS = ("base", "recycle", "tri", "tri_recycle", "l1head", "reg", "distill", "fine", "half", "third", "half_fine", "third_fine")
COMPACT_SHAPES = {"half": (8, 216), "third": (6, 192)}
FINE = 4  # arm fine: sub-bins per 64-bin bin
FINE_CLASSES = 63 * FINE + 1
TRI_AFTER = (1, 4, 7, 10)  # zero-based block index


def fine_bins(distance):
    return (distance / (DELTA / FINE)).floor().long().clamp_(0, FINE_CLASSES - 1)


def coarse(probs):
    """(P, 253) fine probabilities -> the exact 64-bin layout of M1."""
    return torch.cat((probs[:, :-1].view(len(probs), 63, FINE).sum(-1), probs[:, -1:]), 1)


class Triplet(nn.Module):
    """TGT-style inward and outward triplet attention on the pair state (B, C, L, L)."""

    def __init__(self, channels=32, heads=4, dim=8):
        super().__init__()
        self.heads, self.dim = heads, dim
        self.norm = nn.LayerNorm(channels)
        self.qpv = nn.ModuleList([nn.Linear(channels, 3 * heads * dim) for _ in range(2)])
        self.bias_gate = nn.ModuleList([nn.Linear(channels, 2 * heads) for _ in range(2)])
        self.out = nn.Linear(2 * heads * dim, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.drop = nn.Dropout(0.1)

    def side(self, table, mask, k):
        """O_ij = sum_k softmax_k(q_ij.p_jk / sqrt(d) + b_ik) * sigmoid(g_ik) * v_jk."""
        b, n, _, _ = table.shape
        q, p, v = self.qpv[k](table).view(b, n, n, 3, self.heads, self.dim).unbind(3)
        bias, gate = self.bias_gate[k](table).chunk(2, -1)
        logits = torch.einsum("bijhd,bjkhd->bijkh", q, p) * self.dim ** -0.5 + bias[:, :, None]
        logits = logits.masked_fill(~mask[:, None, None, :, None], float("-inf"))
        weight = logits.softmax(3) * gate.sigmoid()[:, :, None]
        return torch.einsum("bijkh,bjkhd->bijhd", weight, v).flatten(3)

    def forward(self, pair, mask):
        table = self.norm(pair.permute(0, 2, 3, 1))
        inward = self.side(table, mask, 0)
        outward = self.side(table.transpose(1, 2), mask, 1).transpose(1, 2)
        return self.drop(self.out(torch.cat((inward, outward), -1))).permute(0, 3, 1, 2)


class CompactTGTNet(TGTNet):
    def __init__(self, num_layers, node_channels):
        nn.Module.__init__(self)
        self.role = "m1"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            backbone = BondLocalGPTrans(num_layers=num_layers, node_channels=node_channels)
            with torch.no_grad():
                backbone.in_degree_encoder.weight.mul_(0.0897)
                backbone.out_degree_encoder.weight.mul_(0.0897)
            channels = backbone.pair_channels
            backbone.blocks = nn.ModuleList(
                BondLocalBlock(block, node_channels, channels) for block in backbone.blocks
            )
        for block in backbone.blocks:
            block.core = normalized_pair_block(block.core, "pair_update_norm")
        self.backbone = bind_model_layout(backbone)
        self.head = dist_head(channels)
        self.dist_in = self._delta = self._pair = None

        def inject(module, args, kwargs):
            if self._delta is not None:
                return (args[0], args[1] + F.pad(self._delta, (1, 0, 1, 0)), *args[2:]), kwargs

        def capture(module, args, output):
            self._pair = output[1]

        backbone.blocks[0].register_forward_pre_hook(inject, with_kwargs=True)
        backbone.blocks[-1].register_forward_hook(capture)


class DistanceNet(nn.Module):
    def __init__(self, arch):
        super().__init__()
        assert arch in ARCHS
        self.arch = arch
        self.core = CompactTGTNet(*COMPACT_SHAPES[arch.removesuffix("_fine")]) if arch.removesuffix("_fine") in COMPACT_SHAPES else TGTNet("m1")
        channels = self.core.backbone.pair_channels
        self.recycle = self.tri = self.value_head = None
        self._mask = None
        if "recycle" in arch:
            self.recycle = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, channels))
            nn.init.zeros_(self.recycle[2].weight)
            nn.init.zeros_(self.recycle[2].bias)
        if arch.startswith("tri"):
            self.tri = nn.ModuleList([Triplet(channels) for _ in TRI_AFTER])
            for k, index in enumerate(TRI_AFTER):
                self.core.backbone.blocks[index].register_forward_hook(self._hook(k))
        if arch == "l1head":
            self.value_head = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU(),
                                            nn.Linear(128, 1))
            nn.init.constant_(self.value_head[3].bias, 3.0)
        if arch.endswith("fine"):
            self.core.head[3] = nn.Linear(self.core.head[3].in_features, FINE_CLASSES)
        if arch == "reg":
            for module in self.core.modules():
                if isinstance(module, nn.Dropout):
                    module.p = 0.2
                if isinstance(module, DropPath):
                    module.probability *= 2.0

    def _hook(self, k):
        def hook(module, args, output):
            keep = torch.cat((self._mask.new_ones((len(self._mask), 1)), self._mask), 1)  # virtual node first
            return (output[0], output[1] + self.tri[k](output[1], keep), *output[2:])

        return hook

    def pair_state(self, batch, delta=None):
        self._mask = batch.execution_layout["mask"]
        return self.core(batch, delta)[1]

    def feature(self, pair, g, i, j):
        table = pair.permute(0, 2, 3, 1)
        return 0.5 * (table[g, i + 1, j + 1] + table[g, j + 1, i + 1])

    def recycle_delta(self, pair, batch):
        mask = batch.execution_layout["mask"]
        g, i, j = pair_index(batch, only_valid=False)
        probs = self.core.head(self.feature(pair, g, i, j)).float().softmax(-1)
        encoded = self.recycle(probs)
        delta = encoded.new_zeros(mask.shape + (mask.shape[1], encoded.shape[-1]))
        delta[g, i, j] = encoded
        delta[g, j, i] = encoded
        return delta.permute(0, 3, 1, 2)

    def forward(self, batch, g, i, j, recycles=1):
        """Returns (logits (P, 64 or 253), continuous distance (P,) or None)."""
        delta = None
        if self.recycle is not None and recycles:
            for _ in range(recycles):
                with torch.no_grad():
                    first = self.pair_state(batch, None if delta is None else delta.detach())
                delta = self.recycle_delta(first.detach(), batch)
        feature = self.feature(self.pair_state(batch, delta), g, i, j)
        value = None if self.value_head is None else F.softplus(self.value_head(feature)[:, 0].float())
        return self.core.head(feature).float(), value


def loss_fn(model, batch, teacher=None):
    g, i, j = pair_index(batch)
    distance, bins = true_bins(batch, g, i, j)
    recycles = 0
    if model.recycle is not None:
        recycles = int(torch.rand(()) < 0.5)  # CPU generator, seeded per pass by the engine
    logits, value = model(batch, g, i, j, recycles)
    soft = None
    if teacher is not None:
        with torch.no_grad():
            target = teacher(batch, g, i, j, 0)[0].softmax(-1)
            soft = 0.5 * target + 0.5 * F.one_hot(bins, 64)
    if logits.shape[1] == FINE_CLASSES:
        bins = fine_bins(distance)
    loss, pairmean = molecule_mean_ce(logits, bins, g, batch.num_graphs, soft)
    metrics = dict(ce_molmean=loss.detach(), ce_pairmean=pairmean.detach())
    if value is not None:
        error = (value - distance).abs()
        count = torch.bincount(g, minlength=batch.num_graphs)
        per = torch.zeros(batch.num_graphs, device=error.device).index_add_(0, g, error) / count.clamp_min(1)
        l1 = per.sum() / (count > 0).sum().clamp_min(1)
        loss = loss + l1
        metrics["l1_molmean"] = l1.detach()
    return loss, metrics


def load_model(arch, ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = DistanceNet(arch)
    weights = state.get("model", state)
    if arch == "base" and not any(k.startswith("core.") for k in weights):
        model.core.load_state_dict(weights, strict=True)  # accepted M1 checkpoints
    else:
        model.load_state_dict(weights, strict=True)
    return model.cuda().eval()


def load_predictor(arch, ckpt, dropout=False):
    model = load_model(arch, ckpt)
    model.train(dropout)

    def predict(batch, g, i, j):
        logits, value = model(batch, g, i, j, 1)
        probs = logits.softmax(-1)
        out = dict(probs=probs) if not arch.endswith("fine") else dict(probs=coarse(probs), fine=probs)
        if value is not None:
            out["value"] = value
        return out

    return predict
