"""Model loading and distribution helpers shared by T7, T8 and T12b."""
import numpy as np
import torch

from common import NBINS, ROT, d1, rt, sha256_file, BIN_CENTERS

from exrbf_train import ExpectedRBFDistanceInput
from models import RBF_MAX, TGTNet, weight_hash
from molgap.gptrans_execution_hotpath import development_cpu_view
from sidecar import pair_index, to_device_pure2d


def load_m1():
    m1 = rt.accepted_model("m1", rt.ARTIFACTS / rt.CHECKPOINTS["m1"][0]).eval()
    assert weight_hash(m1) == d1.M1_WEIGHT_SHA
    return m1


def load_c1():
    assert sha256_file(d1.C1_PATH) == d1.C1_FILE_SHA
    saved = torch.load(d1.C1_PATH, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    return c1.eval(), saved["identity"]["task"]["norm"]


def load_m3():
    path = rt.ARTIFACTS / rt.CHECKPOINTS["m3"][0]
    m3 = rt.accepted_model("m3", path).eval()
    return m3, torch.load(path, map_location="cpu", weights_only=False)["identity"]["task"]["norm"]


def c1_gap(c1, norm, batch, indices, features):
    g, i, j = indices
    mask = batch.execution_layout["mask"]
    encoded = c1.dist_in.mlp(features)
    delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
    delta[g, i, j] = encoded
    delta[g, j, i] = encoded
    gap, _ = c1(batch, delta=delta.permute(0, 3, 1, 2))
    return (gap.float() * norm[1] + norm[0]).cpu().numpy()


def m3_gap(m3, norm, batch, indices, distance):
    g, i, j = indices
    mask = batch.execution_layout["mask"]
    dense = distance.new_zeros((*mask.shape, mask.shape[1]))
    dense[g, i, j] = distance
    dense[g, j, i] = distance
    gap, _ = m3(batch, delta=m3.dist_in(dense, mask))
    return (gap.float() * norm[1] + norm[0]).cpu().numpy()


def truth_features(c1, features, chosen, true_d):
    """The D4 splice: true distance (>= 8 A -> 8.2) in the 64 expected-RBF columns, entropy/std = 0."""
    centers = c1.dist_in.centers.float()
    width = RBF_MAX / (len(centers) - 1)
    d = torch.where(true_d >= 8.0, torch.full_like(true_d, 8.2), true_d)[chosen]
    out = features.clone()
    out[chosen, :64] = torch.exp(-0.5 * ((d.clamp(0.0, RBF_MAX)[:, None] - centers) / width).square())
    out[chosen, 64:] = 0.0
    return out


def inverse_cdf(cdf, u):
    return torch.searchsorted(cdf, u.contiguous(), right=True).clamp_max(NBINS - 1)


def cdf_of(probs):
    cdf = probs.double().cumsum(-1)
    cdf = cdf / cdf[:, -1:]
    cdf[:, -1] = 1.0
    return cdf


def peaks_mask(probs):
    left = torch.nn.functional.pad(probs[:, :-1], (1, 0), value=-1.0)
    right = torch.nn.functional.pad(probs[:, 1:], (0, 1), value=-1.0)
    return (probs >= left) & (probs > right)


class Pairs:
    """Maps a batch's (graph, i, j) pairs onto per-molecule class codes."""

    def __init__(self, table, n_rows):
        self.table = table
        self.first = np.searchsorted(table["row"], np.arange(n_rows + 1))

    def dense(self, rows, widest, column):
        """(B, L, L) tensor of table[column] + 1 on listed pairs (upper triangle), 0 elsewhere."""
        out = np.zeros((len(rows), widest, widest), dtype=np.int64)
        for k, r in enumerate(rows):
            s = slice(self.first[r], self.first[r + 1])
            out[k, self.table["i"][s], self.table["j"][s]] = self.table[column][s] + 1
        return torch.from_numpy(out).cuda()


def batch_inputs(cpu, device_pos=True):
    batch = to_device_pure2d(development_cpu_view(cpu))
    indices = pair_index(batch, only_valid=False)
    g, i, j = indices
    # DFT coordinates stay outside the model forward; only the oracle arms read them
    from sidecar import dense_positions
    dft = type("B", (), dict(execution_layout=batch.execution_layout, pos=cpu.pos.cuda().float()))
    dense = dense_positions(dft)
    true_d = (dense[g, i] - dense[g, j]).norm(dim=-1)
    return batch, indices, true_d


def centers_cuda():
    return BIN_CENTERS.cuda()


ROT_CODES = tuple(c + 1 for c in ROT)
