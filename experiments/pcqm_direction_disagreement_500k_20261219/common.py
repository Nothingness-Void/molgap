"""Shared pair-feature code for the direction-disagreement experiment (see protocol.md)."""
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"))

import runtime as rt  # noqa: E402,F401  # sets the 500K parent and worktree src import paths
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
import models  # noqa: E402
from sidecar import distance_bins, shortest_paths  # noqa: E402

# Same shape-donor patch as oracle_bands.py: weights are always overwritten by strict load_state_dict.
_construct = models.construct_family_model
models.construct_family_model = lambda recipe, state: _construct(SimpleNamespace(seed=42), state)
from models import TGTNet  # noqa: E402

VRAM_LIMIT, RAM_FLOOR = 7.2e9, 3e9
FRONT_A = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt")
FRONT_B = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/local/foldB/base/final_ema.pt")
FRONT_A_SHA = "6ac11ec26129439d2b2e897e34b5e5b80881e51cfeeb1521f512c58ab9a2cc26"
FRONT_B_SHA = "2b3e610ee29cd25edbb522eeb6136e23ac69b3de96186692438c763924a64016"
ARANGE3 = torch.tensor([-1, 0, 1])


def watchdog():
    free, total = torch.cuda.mem_get_info()
    if total - free > VRAM_LIMIT or torch.cuda.max_memory_reserved() > VRAM_LIMIT:
        raise SystemExit(f"WATCHDOG: VRAM {(total - free) / 1e9:.2f} GB > {VRAM_LIMIT / 1e9:.1f} GB")
    if psutil.virtual_memory().available < RAM_FLOOR:
        raise SystemExit("WATCHDOG: free RAM < 3 GB")


def load_front(path):
    model = TGTNet("m1").cuda()
    weights = torch.load(path, map_location="cpu", weights_only=False)["model"]
    if any(k.startswith("core.") for k in weights):  # ceiling-push DistanceNet("base") wrapper: core = TGTNet("m1")
        extra = [k for k in weights if not k.startswith("core.")]
        assert not extra, f"unexpected wrapper keys {extra}"
        weights = {k[len("core."):]: v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


def dense_atoms(batch):
    layout = batch.execution_layout
    size, widest = layout["mask"].shape
    dense = batch.x.new_zeros((size * widest, batch.x.shape[1]))
    dense[layout["flat_index"]] = batch.x
    return dense.view(size, widest, -1)


def window_mass(p, centre):
    return p.gather(1, centre[:, None] + ARANGE3.to(p.device)[None]).sum(1)


def find_windows(pbar):
    """Eligibility from the distribution only. Returns (ok, near_centre, far_centre); centres are clamped valid indices."""
    left = F.pad(pbar[:, :-1], (1, 0), value=-1.0)
    right = F.pad(pbar[:, 1:], (0, 1), value=-1.0)
    peak = (pbar > left) & (pbar >= right)
    peak[:, -1] = False  # overflow bin is never a peak
    value = torch.where(peak, pbar, torch.full_like(pbar, -1.0))
    top = value.argmax(1)
    bins = torch.arange(pbar.shape[1], device=pbar.device)[None]
    second_value = torch.where((bins - top[:, None]).abs() >= 3, value, torch.full_like(value, -1.0))
    second = second_value.argmax(1)
    ok = (value.gather(1, top[:, None])[:, 0] >= 0) & (second_value.gather(1, second[:, None])[:, 0] >= 0)
    ok &= (top >= 1) & (top <= 61) & (second >= 1) & (second <= 61)
    near, far = torch.minimum(top, second), torch.maximum(top, second)
    return ok, near.clamp(1, 61), far.clamp(1, 61)


def pair_block(model, batch, idx, need_dir=True, pair=None, need_vec=False):
    """For every real pair (i<j): original distribution, eligibility on hops 3..6, window masses, directional features and context.

    Returns dict of tensors over ALL pairs of idx (the caller selects `elig`); keys documented below.
    """
    g, i, j = idx
    if pair is None:
        _, pair = model(batch)
    table = pair.permute(0, 2, 3, 1)
    f_ij, f_ji = table[g, i + 1, j + 1], table[g, j + 1, i + 1]
    logits = model.head(0.5 * (f_ij + f_ji)).float()
    pbar = logits.softmax(-1)
    spd = shortest_paths(batch)[g, i, j]
    hop_ok = (spd >= 3) & (spd <= 6)
    ok, a, c = find_windows(pbar)
    elig = hop_ok & ok
    mn, mf = window_mass(pbar, a), window_mass(pbar, c)
    out = dict(g=g, i=i, j=j, pbar=pbar, spd=spd, hop_ok=hop_ok, elig=elig, a=a, c=c, mn=mn, mf=mf,
               hn=pbar.gather(1, a[:, None])[:, 0], hf=pbar.gather(1, c[:, None])[:, 0],
               ent=-(pbar * pbar.clamp_min(1e-12).log()).sum(1) / np.log(pbar.shape[1]))
    if need_dir:
        pij, pji = model.head(f_ij).float().softmax(-1), model.head(f_ji).float().softmax(-1)
        dn = (window_mass(pij, a) - window_mass(pji, a)).abs()
        df = (window_mass(pij, c) - window_mass(pji, c)).abs()
        out_ij = 1.0 - window_mass(pij, a) - window_mass(pij, c)
        out_ji = 1.0 - window_mass(pji, a) - window_mass(pji, c)
        # protocol feature: per-bin absolute difference, then summed over the near window, the far window and all other bins
        diff = (pij - pji).abs()
        bins = torch.arange(pbar.shape[1], device=pbar.device)[None]
        in_near, in_far = (bins - a[:, None]).abs() <= 1, (bins - c[:, None]).abs() <= 1
        out.update(dn_ws=dn, df_ws=df, do_ws=(out_ij - out_ji).abs(),  # earlier deviation: |difference of window masses|, kept as reference
                   dn=(diff * in_near).sum(1), df=(diff * in_far).sum(1), do=(diff * ~(in_near | in_far)).sum(1),
                   tv=0.5 * diff.sum(1), tv_mean=0.5 * (0.5 * (pij + pji) - pbar).abs().sum(1))
    if need_vec:  # post-hoc supplementary: symmetric average vector and absolute channel-wise disagreement (32 channels each)
        out.update(vec_s=0.5 * (f_ij + f_ji), vec_d=(f_ij - f_ji).abs())
    atoms = dense_atoms(batch)
    ai, aj = atoms[g, i], atoms[g, j]
    key_i = ai[:, 0] * 1000 + ai[:, 2] * 10 + ai[:, 8]
    key_j = aj[:, 0] * 1000 + aj[:, 2] * 10 + aj[:, 8]
    swap = key_i > key_j  # symmetric context: lower key first
    lo, hi = torch.where(swap[:, None], aj, ai), torch.where(swap[:, None], ai, aj)
    for name, col in (("elem", 0), ("deg", 2), ("ring", 8)):
        out[name + "_lo"], out[name + "_hi"] = lo[:, col], hi[:, col]
    return out


FLOAT_KEYS = ("mn", "mf", "hn", "hf", "ent", "dn", "df", "do", "dn_ws", "df_ws", "do_ws", "tv", "tv_mean")
INT_KEYS = ("spd", "a", "c", "elem_lo", "elem_hi", "deg_lo", "deg_hi", "ring_lo", "ring_hi")


def label_of(block, batch, positions):
    """0 = DFT bin in the near window, 1 = far window, 2 = outside. `positions` = dense DFT coordinates."""
    g, i, j = block["g"], block["i"], block["j"]
    d = (positions[g, i] - positions[g, j]).norm(dim=-1)
    bins = distance_bins(d)
    near = (bins - block["a"]).abs() <= 1
    far = (bins - block["c"]).abs() <= 1
    return torch.where(near, 0, torch.where(far, 1, 2)), d
