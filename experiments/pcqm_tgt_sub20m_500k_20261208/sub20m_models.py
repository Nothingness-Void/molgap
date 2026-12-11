"""Sub-20M pure-2D GPTrans-T family: FP16-safe BondLocal blocks, real-atom triangle update, weight-shared tail,
training-only bond-angle head, Expected-RBF distance input and the unified two-pass trunk.

Everything reuses the reviewed GPTrans-T pieces; nothing under src/molgap is modified. Inference never reads `pos`.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
# The venv's molgap junction points at the primary checkout; a worktree must run its own source.
sys.path[:0] = [p for p in (str(ROOT / "src"), str(BASELINE)) if p not in sys.path]

import engine  # noqa: E402,F401  (baseline; sets CUBLAS_WORKSPACE_CONFIG before torch)
import math  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from models import DistanceInput, RBF_CENTERS, RBF_MAX, TGTNet, assert_no_batchnorm, dist_head  # noqa: E402
from molgap.gptrans import OGBGPTransTiny  # noqa: E402
from molgap.gptrans_bond_local import BondLocalBlock  # noqa: E402
from molgap.gptrans_execution_backend import bind_model_layout  # noqa: E402
from molgap.gptrans_variants import normalized_pair_block  # noqa: E402
from sidecar import BIN_CENTERS, NBINS, dense_positions  # noqa: E402

LIMIT = 19_500_000
M2_500K = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt")
AUX_PREFIX = "angle_head."


# ------------------------------------------------------------------ FP16-safe blocks
class SafeBondLocalBlock(BondLocalBlock):
    """Stock BondLocalBlock with `message.to(update.dtype)`: index_add_ fails under fp16 autocast otherwise."""

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        graph, source, target = edges
        clean = self.norm(node)
        message = self.output(self.message(torch.cat(
            (clean[graph, source], clean[graph, target], pair[graph, :, source, target]), -1)))
        if flat_target is None:
            flat_target = graph * node.shape[1] + target
        update = node.new_zeros(node.shape[0] * node.shape[1], node.shape[-1])
        update.index_add_(0, flat_target, message.to(update.dtype))
        return self.core(node + update.view_as(node), pair, padding)


def make_fp16_safe(model):
    """In-place class swap of stock BondLocalBlocks (same state_dict, same fp32 arithmetic)."""
    for module in model.modules():
        if type(module) is BondLocalBlock:
            module.__class__ = SafeBondLocalBlock
    return model


class RealAtomTriangleMul(nn.Module):
    """Asymmetric low-rank outgoing triangle update on real atoms only (virtual node 0 and padding excluded).

    left = sig(g_l z) a(z), right = sig(g_r z) b(z); t_ij = sum_k left_ik right_jk / sqrt(N_real) (float32 divide);
    output gate * Linear(LayerNorm(t)); output projection zero-initialised so step 0 is the identity.
    """

    def __init__(self, channels, rank):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.a, self.b = nn.Linear(channels, rank), nn.Linear(channels, rank)
        self.gate_a, self.gate_b = nn.Linear(channels, rank), nn.Linear(channels, rank)
        self.out_norm = nn.LayerNorm(rank)
        self.out = nn.Linear(rank, channels)
        self.gate = nn.Linear(channels, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, pair, mask, denominator):
        """pair (B, C, N+1, N+1); mask (B, N) real atoms; denominator (B, 1, 1, 1) float32."""
        z = self.norm(pair[:, :, 1:, 1:].permute(0, 2, 3, 1))
        real = (mask[:, :, None] & mask[:, None, :])[..., None]
        left = torch.sigmoid(self.gate_a(z)) * self.a(z) * real
        right = torch.sigmoid(self.gate_b(z)) * self.b(z) * real
        with torch.autocast(pair.device.type, enabled=False):
            triangle = torch.einsum("bikr,bjkr->bijr", left.float(), right.float()) / denominator
        update = torch.sigmoid(self.gate(z)) * self.out(self.out_norm(triangle.to(z.dtype))) * real
        return F.pad(update.permute(0, 3, 1, 2), (1, 0, 1, 0))


class Sub20Block(SafeBondLocalBlock):
    def __init__(self, core, channels, pair_channels, tri_rank=0):
        super().__init__(core, channels, pair_channels)
        self.tri = RealAtomTriangleMul(pair_channels, tri_rank) if tri_rank else None

    def forward(self, node, pair, padding, edges, *, flat_target=None, real=None):
        node, pair = super().forward(node, pair, padding, edges, flat_target=flat_target)
        if self.tri is not None:
            pair = pair + self.tri(pair, *real)
        return node, pair


# ------------------------------------------------------------------ distance input
class ExpectedRBFDistanceInput(DistanceInput):
    """probs @ rbf_table + normalized entropy + std/2 (fp32), identical to the verified C1_exrbf_frozen input."""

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
            expected_rbf = probs.float() @ self.rbf_table
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(NBINS)
            mean = (probs * self.bin_centers).sum(-1, keepdim=True)
            variance = (probs * (self.bin_centers - mean).square()).sum(-1, keepdim=True)
            std = variance.clamp_min(1e-12).sqrt() / 2.0
        return torch.cat((expected_rbf, entropy, std), dim=-1)

    def features_from_distance(self, distance):
        """A known distance in the same input space: exact RBF row, entropy = std = 0."""
        with torch.autocast(distance.device.type, enabled=False):
            clipped = distance.float().clamp(0.0, RBF_MAX)
            rbf = torch.exp(-0.5 * ((clipped[:, None] - self.centers) / (RBF_MAX / (RBF_CENTERS - 1))).square())
        return torch.cat((rbf, rbf.new_zeros(len(rbf), 2)), dim=-1)

    def forward(self, probs, mask, indices, features=None):
        graph, i, j = indices
        encoded = self.mlp(self.features(probs) if features is None else features)
        delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
        delta[graph, i, j] = delta[graph, j, i] = encoded
        return delta.permute(0, 3, 1, 2)


# ------------------------------------------------------------------ backbone
class Sub20MNet(nn.Module):
    """role 'm1': front half (64-bin head, no gap readout). 'm2': back half (+ distance input, gap readout).

    forward(batch, delta=None) -> (gap or None, final pair (B, C, N+1, N+1)); `logits` matches TGTNet.
    """

    def __init__(self, role, d=256, p=32, L=6, h=8, tri_layers=(), tri_rank=0, share_tail_layers=0, dropout=0.1,
                 drop_path=0.1, angle_head=False, readout=None, dist_in=None, seed=42):
        super().__init__()
        assert role in ("m1", "m2", "unified")
        self.role, self.layers, self.share_tail = role, L, int(share_tail_layers)
        assert 0 <= self.share_tail <= L
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            backbone = OGBGPTransTiny(d, p, L, h, dropout=dropout, drop_path=drop_path)
            with torch.no_grad():  # same degree-embedding scale as the retained BondLocal model
                backbone.in_degree_encoder.weight.mul_(.0897)
                backbone.out_degree_encoder.weight.mul_(.0897)
            bind_model_layout(backbone)
            tri = set(tri_layers) if tri_rank else set()
            backbone.blocks = nn.ModuleList(
                Sub20Block(normalized_pair_block(block, "pair_update_norm"), d, p, tri_rank if k in tri else 0)
                for k, block in enumerate(backbone.blocks))
            if not (readout if readout is not None else role != "m1"):
                del backbone.readout  # a front half never reads a gap; do not count or train it
            self.backbone = backbone
            self.head = dist_head(p)
            self.angle_head = nn.Sequential(nn.LayerNorm(p), nn.Linear(p, 32), nn.GELU(), nn.Linear(32, 1)) \
                if angle_head else None
            if self.share_tail:
                self.tail_node = nn.Parameter(torch.randn(d) * 0.02)
                self.tail_pair = nn.Parameter(torch.randn(1, p, 1, 1) * 0.02)
            self.dist_in = dist_in if dist_in is not None else (DistanceInput(p) if role == "m2" else None)
        assert_no_batchnorm(self)

    # -- encoding / block loop
    def encode(self, batch):
        bb, layout = self.backbone, batch.execution_layout
        bb._execution_layout = layout
        try:
            node, pair, padding = bb._dense_inputs(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        finally:
            del bb._execution_layout
        graph, source, target = layout["edges"]
        edges = (graph, source + 1, target + 1)
        mask = layout["mask"]
        real = (mask, mask.sum(1).clamp_min(1).float().sqrt().view(-1, 1, 1, 1))
        return node, pair, (padding, edges, graph * node.shape[1] + edges[2], real)

    def run(self, node, pair, context, layers=None):
        padding, edges, flat, real = context
        blocks = self.backbone.blocks
        for block in blocks[: len(blocks) if layers is None else layers]:
            node, pair = block(node, pair, padding, edges, flat_target=flat, real=real)
        if layers is None and self.share_tail:  # second visit of the last blocks, tagged with a tiny pass embedding
            node, pair = node + self.tail_node, pair + self.tail_pair
            for block in blocks[len(blocks) - self.share_tail:]:
                node, pair = block(node, pair, padding, edges, flat_target=flat, real=real)
        return node, pair

    def gap(self, node, pair):
        if getattr(self.backbone, "readout", None) is None:
            return None
        return self.backbone.readout(torch.cat((node[:, 0], pair[:, :, 0, 0]), -1)).view(-1)

    def forward(self, batch, delta=None):
        node, pair, context = self.encode(batch)
        if delta is not None:
            pair = pair + F.pad(delta, (1, 0, 1, 0))
        node, pair = self.run(node, pair, context)
        return self.gap(node, pair), pair

    # -- heads
    @staticmethod
    def _symmetric(pair, graph, i, j):
        table = pair.permute(0, 2, 3, 1)
        return 0.5 * (table[graph, i + 1, j + 1] + table[graph, j + 1, i + 1])

    def logits(self, pair, graph, i, j):
        return self.head(self._symmetric(pair, graph, i, j)).float()

    def angle_pred(self, pair, graph, i, j):
        return self.angle_head(self._symmetric(pair, graph, i, j)).squeeze(-1).float()


class UnifiedLoopNet(Sub20MNet):
    """One trunk, two passes. Pass 0 (pure 2D, `pass0_layers` blocks) -> 64-bin probs; pass 1 (all blocks) adds the
    Expected-RBF delta at the input. `encode` runs once; both passes start from the same embeddings plus a pass tag."""

    def __init__(self, pass0_layers=10, **kwargs):
        d, p = kwargs.get("d", 256), kwargs.get("p", 32)
        super().__init__("unified", readout=True, dist_in=None, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(kwargs.get("seed", 42) + 1)
            self.dist_in = ExpectedRBFDistanceInput(p)
            self.pass_node, self.pass_pair = nn.Embedding(2, d), nn.Embedding(2, p)
            nn.init.normal_(self.pass_node.weight, std=0.02)
            nn.init.normal_(self.pass_pair.weight, std=0.02)
        self.pass0_layers = pass0_layers

    def pass0(self, node, pair, context):
        _, pair0 = self.run(node + self.pass_node.weight[0], pair + self.pass_pair.weight[0].view(1, -1, 1, 1),
                            context, layers=self.pass0_layers)
        return pair0

    def pass1(self, node, pair, context, delta):
        pair = pair + self.pass_pair.weight[1].view(1, -1, 1, 1) + F.pad(delta, (1, 0, 1, 0))
        node, pair = self.run(node + self.pass_node.weight[1], pair, context)
        return self.gap(node, pair), pair

    def forward(self, batch, delta=None):
        """Pure-2D inference: pass 0 -> probs -> Expected-RBF delta -> pass 1. Returns (gap, pass-1 pair)."""
        from sidecar import pair_index
        node, pair, context = self.encode(batch)
        pair0 = self.pass0(node, pair, context)
        indices = pair_index(batch, only_valid=False)
        probs = self.logits(pair0, *indices).softmax(-1)
        return self.pass1(node, pair, context, self.dist_in(probs, batch.execution_layout["mask"], indices))

    def distance_view(self):
        return Pass0View(self)


class Pass0View:
    """Adapter so `eval_gates.m1_metrics` scores the pure-2D pass-0 distance head of a unified net."""

    def __init__(self, net):
        self.net = net

    def eval(self):
        self.net.eval()

    def __call__(self, batch):
        node, pair, context = self.net.encode(batch)
        return None, self.net.pass0(node, pair, context)

    def logits(self, pair, graph, i, j):
        return self.net.logits(pair, graph, i, j)


# ------------------------------------------------------------------ training-only angle supervision
def bond_angle_aux_loss(model, pair, batch):
    """SmoothL1 between angle_head(pair[i, j]) and the true cos(angle i-k-j) for bonded (i,k),(k,j), i < j.
    Positions are read from the training batch only; molecules without valid DFT coordinates are skipped."""
    layout = batch.execution_layout
    mask = layout["mask"]
    size, widest = mask.shape
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((size, widest, widest), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = True
    adjacency &= batch.valid_mol[:, None, None]
    upper = torch.triu(torch.ones(widest, widest, dtype=torch.bool, device=mask.device), 1)
    b, k, i, j = (adjacency[:, :, :, None] & adjacency[:, :, None, :] & upper).nonzero(as_tuple=True)
    if not len(b):
        return pair.sum() * 0.0
    with torch.autocast("cuda", enabled=False):
        dense = dense_positions(batch)
        u, v = dense[b, i] - dense[b, k], dense[b, j] - dense[b, k]
        cosine = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-6)
    return F.smooth_l1_loss(model.angle_pred(pair, b, i, j), cosine, beta=0.1)


# ------------------------------------------------------------------ construction / accounting
def build_net(spec, role=None, seed=42):
    """spec: one entry of train_config.json["arms"]."""
    keys = ("d", "p", "L", "h", "tri_layers", "tri_rank", "share_tail_layers", "dropout", "drop_path")
    kwargs = {k: spec[k] for k in keys if k in spec}
    kwargs.update(angle_head=spec.get("angle_aux_weight", 0) > 0, seed=seed)
    if spec["kind"] == "unified":
        return UnifiedLoopNet(pass0_layers=spec["pass0_layers"], **kwargs)
    return Sub20MNet(role or spec["kind"], **kwargs)


def count_params(module, exclude_prefix=()):
    return sum(p.numel() for n, p in module.named_parameters() if not n.startswith(tuple(exclude_prefix)))


def strip_aux_state_dict(state):
    return {k: v for k, v in state.items() if not k.startswith(AUX_PREFIX)}


def load_pretrained_m2_500k(path=M2_500K, device="cuda"):
    """Existing 500K M2_sigma015 (5,886,881 params) with its distance input upgraded to Expected-RBF (+64 weights)."""
    model = TGTNet("m2")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    model.dist_in = ExpectedRBFDistanceInput.from_pretrained(model.dist_in)
    return make_fp16_safe(model).to(device)


def inference_params(front, back=None):
    """front (+ back) parameter counts; the training-only angle head is reported separately."""
    out = dict(front=count_params(front, (AUX_PREFIX,)), angle_head=count_params(front) - count_params(front, (AUX_PREFIX,)))
    out["back"] = count_params(back) if back is not None else 0
    out["total_inference"] = out["front"] + out["back"]
    out["total_with_angle_head"] = out["total_inference"] + out["angle_head"]
    return out


def pipeline_gap(front, back, batch):
    """Pure-2D gap prediction (normalized) for a (front, back) pair or a unified net; never reads `batch.pos`."""
    if back is None:
        return front(batch)[0]
    from sidecar import pair_index
    indices = pair_index(batch, only_valid=False)
    _, pair = front(batch)
    probs = front.logits(pair, *indices).softmax(-1)
    return back(batch, delta=back.dist_in(probs, batch.execution_layout["mask"], indices))[0]
