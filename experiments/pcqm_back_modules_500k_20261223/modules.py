"""Two zero-initialised back-end modules for C1 (protocol.md). Block numbers are 0-based indices into backbone.blocks.

msgfilter  input of blocks 0,2,4,6,8,10:  node_i += up(mean_{j!=i} filt(front features_ij) * down(LN(node_j))), rank 64
triangle   pair output of blocks 2,5,8:   gated triangle multiplicative update (outgoing + incoming), hidden 16

The front features are the 66 values the C1 distance input already reads: expected 32+32 RBF, entropy, std / 2.
"""
import torch
from torch import nn
from torch.nn import functional as F

NODE_CHANNELS, PAIR_CHANNELS, FEATURES, RANK, HIDDEN = 256, 32, 66, 64, 16
BLOCKS = dict(msgfilter=(0, 2, 4, 6, 8, 10), triangle=(2, 5, 8))
INIT_SEED = 42


class ValuePath(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(NODE_CHANNELS)
        self.down = nn.Linear(NODE_CHANNELS, RANK)
        self.filt = nn.Linear(FEATURES, RANK)
        self.up = nn.Linear(RANK, NODE_CHANNELS)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, node, features, mask):
        """node (B, L+1, 256) with the virtual node first; features (B, L, L, 66); mask (B, L)."""
        widest = mask.shape[1]
        off = mask[:, :, None] & mask[:, None, :] & ~torch.eye(widest, dtype=torch.bool, device=mask.device)
        value = self.down(self.norm(node[:, 1:]))
        weight = self.filt(features) * off[..., None]
        message = torch.einsum("bijr,bjr->bir", weight, value) / (mask.sum(1) - 1).clamp_min(1)[:, None, None]
        return node + F.pad(self.up(message) * mask[..., None], (0, 0, 1, 0))


class Triangle(nn.Module):
    """Atom-atom pairs only. After the LayerNorm the layout stays channel-first (1x1 convolution and matmul)."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(PAIR_CHANNELS)
        self.proj = nn.Linear(PAIR_CHANNELS, 8 * HIDDEN)          # (a, b, c, d) x (gate, value) x hidden
        self.out = nn.Linear(2 * HIDDEN, PAIR_CHANNELS)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, pair, mask):
        """pair (B, 32, L+1, L+1); mask (B, L)."""
        z = self.norm(pair[:, :, 1:, 1:].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        projected = F.conv2d(z, self.proj.weight[:, :, None, None], self.proj.bias)
        batch, _, n, _ = projected.shape
        real = (mask[:, :, None] & mask[:, None, :])[:, None].to(projected.dtype)
        gate_value = projected.reshape(batch, 4, 2, HIDDEN, n, n)
        a, b, c, d = (torch.sigmoid(gate_value[:, :, 0]) * gate_value[:, :, 1] * real[:, None]).unbind(1)
        count = mask.sum(1).clamp_min(1).to(projected.dtype)[:, None, None, None]
        both = torch.cat((a @ b.transpose(-1, -2), c.transpose(-1, -2) @ d), 1) / count
        update = F.conv2d(both, self.out.weight[:, :, None, None], self.out.bias) * real
        return pair + F.pad(update, (1, 0, 1, 0))


class BackModules(nn.Module):
    """Holds the modules of one arm and the per-forward context they read (set by hooks, never saved)."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        kind = ValuePath if arm == "msgfilter" else Triangle
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(INIT_SEED)
            self.layers = nn.ModuleDict({str(index): kind() for index in BLOCKS[arm]})
        self._features = self._context = None

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def attach(model, arm):
    """Register the modules on a TGTNet whose dist_in is the Expected-RBF input. The model is changed in place and returned."""
    extra = BackModules(arm).to(next(model.parameters()).device)
    model.add_module("back_modules", extra)

    def keep_features(_module, args):
        extra._features = args[0]

    def keep_context(_module, args, _output):
        _, mask, (graph, i, j) = args
        dense = None
        if arm == "msgfilter":
            features, extra._features = extra._features, None
            dense = features.new_zeros((*mask.shape, mask.shape[1], features.shape[-1]))
            dense[graph, i, j] = dense[graph, j, i] = features
        extra._context = (dense, mask)

    def clear(_module, _args, _output):
        extra._context = extra._features = None

    model.dist_in.mlp.register_forward_pre_hook(keep_features)
    model.dist_in.register_forward_hook(keep_context)
    model.register_forward_hook(clear)
    for index in BLOCKS[arm]:
        layer = extra.layers[str(index)]
        if arm == "msgfilter":
            def before(_module, args, kwargs, layer=layer):
                dense, mask = extra._context
                return (layer(args[0], dense, mask), *args[1:]), kwargs

            model.backbone.blocks[index].register_forward_pre_hook(before, with_kwargs=True)
        else:
            def after(_module, _args, output, layer=layer):
                return output[0], layer(output[1], extra._context[1])

            model.backbone.blocks[index].register_forward_hook(after)
    return model
