"""F_tri: the 500K M1 front plus a triangle multiplicative update on the 32-wide pair state.

Only M1 changes. The update is AlphaFold-2 style (outgoing + incoming edges, gated, one shared hidden width) and runs
after every second GPTrans block (blocks 2, 4, ..., 12) on atom-atom pairs (molecules have at most 20 heavy atoms, so no activation checkpointing). Zero-initialised output projection: with the same weights
F_tri starts as the control function. Hooks are registered with prepend=True, so the update lands before the owner's
capture hook on blocks[-1] and the 64-bin head reads the pair state after the last update.

  python tri_model.py     prints the parameter count of both models
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEURAL = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.path[:0] = [str(NEURAL), str(ROOT / "src")]

import torch  # noqa: E402
from torch import nn  # noqa: E402

import models  # noqa: E402

CONFIG = dict(kind="triangle_multiplicative_out_in", every=2, hidden=32, gate=True, virtual_node="excluded",
              out_init="zero")
TRI_SEED = 42  # set by tri_chain.py to the lane's init seed


class TriangleUpdate(nn.Module):
    """x_ij = sum_k a_ik b_jk (outgoing) and sum_k a_ki b_kj (incoming) over real atoms k; gated residual on pair.

    Written for few kernel launches (molecules have at most 20 heavy atoms, so the step is launch-bound): one linear
    makes the four gated projections and the output gate; one parameter-free layer norm covers both directions. a and b
    are zero at padding and at the virtual node, so the update is exactly zero there: the bias-free output needs no mask."""

    def __init__(self, channels=32, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.norm = nn.LayerNorm(channels)
        self.project = nn.Linear(channels, 8 * hidden + channels)  # 4 projections, 4 gates, output gate
        self.scale = nn.Parameter(torch.ones(2, hidden))
        self.output = nn.Linear(2 * hidden, channels, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, pair, atoms):
        """pair (B, C, N, N) with the virtual node at index 0; atoms (B, N) True for real atoms. Returns the update."""
        h = self.hidden
        z = self.norm(pair.permute(0, 2, 3, 1))
        real = (atoms[:, :, None] & atoms[:, None, :]).unsqueeze(-1)
        both = self.project(z)
        ab = (nn.functional.glu(both[..., :8 * h], -1) * real).permute(0, 3, 1, 2)  # projection x sigmoid(gate); zero at padding
        a_out, b_out, a_in, b_in = ab.chunk(4, 1)
        out = a_out @ b_out.transpose(-1, -2)  # sum over k of a_ik b_jk, (B, h, N, N)
        inc = a_in.transpose(-1, -2) @ b_in  # sum over k of a_ki b_kj
        both_dirs = torch.stack((out, inc), 1).permute(0, 3, 4, 1, 2)  # (B, N, N, 2, h)
        mixed = self.output((nn.functional.layer_norm(both_dirs, (h,)) * self.scale).flatten(-2))
        return (mixed * torch.sigmoid(both[..., 8 * h:])).permute(0, 3, 1, 2)


class TGTNetTri(models.TGTNet):
    """role 'm1' with a triangle update after every CONFIG["every"]-th backbone block (blocks every-1, 2*every-1, ...). Same forward, logits and hooks as TGTNet."""

    def __init__(self, role="m1"):
        super().__init__(role)
        assert role == "m1", "the triangle update belongs to the front only"
        channels = self.backbone.pair_channels
        with torch.random.fork_rng(devices=[]):  # keep the global stream (head init) identical to the control
            torch.random.default_generator.manual_seed(10_000 + TRI_SEED)
            self.tri = nn.ModuleList(TriangleUpdate(channels, CONFIG["hidden"]) for _ in self.backbone.blocks[CONFIG["every"] - 1::CONFIG["every"]])
        for block, tri in zip(self.backbone.blocks[CONFIG["every"] - 1::CONFIG["every"]], self.tri):
            block.register_forward_hook(self._hook(tri), prepend=True, with_kwargs=True)

    @staticmethod
    def _hook(tri):
        def add_triangle(module, args, kwargs, output):
            node, pair = output
            atoms = ~args[2][:, 0, 0, :]
            atoms = atoms.clone()
            atoms[:, 0] = False  # the virtual graph node is not a geometric vertex
            return node, pair + tri(pair, atoms)
        return add_triangle


def tgt_net(role):
    """Drop-in for models.TGTNet: only the front gets the triangle update; M2 (and every other role) is stock."""
    return TGTNetTri(role) if role == "m1" else _STOCK(role)


_STOCK = models.TGTNet


def install():
    """Make every `models.TGTNet(...)` lookup that happens after this call return the role-aware class."""
    models.TGTNet = tgt_net


if __name__ == "__main__":
    plain, tri = _STOCK("m1"), TGTNetTri("m1")
    n0, n1 = (sum(p.numel() for p in m.parameters()) for m in (plain, tri))
    print(f"control {n0}  F_tri {n1}  added {n1 - n0} ({100 * (n1 - n0) / n0:.2f}%)  per layer {(n1 - n0) // len(tri.tri)}")
