"""Dense-distance geometry metrics, stratified by exact automorphism class (all / non_automorphic / automorphic).

Metric definitions are those of Gate 2A (true d < 8 A pairs, uncut SPD buckets 1,2,3,4,>=5, clash = SPD>=3 pairs closer than 1.0/1.2/1.5 A,
overlap = molecule whose minimum pair distance is < 0.3 A, O(3) Kabsch RMSD with reflections). Used by Step 0, training dev evaluation and eval_v2.
"""
import numpy as np
import torch

SPD_BUCKETS = (1, 2, 3, 4, 5)
STRATA = ("all", "non_automorphic", "automorphic")
NO_PATH = 127


def dense_true(batch):
    """Centred DFT coordinates (B, W, 3), padding rows zero."""
    layout = batch.execution_layout
    size, width = layout["mask"].shape
    pos = batch.pos.new_zeros(size * width, 3).index_copy_(0, layout["flat_index"], batch.pos).view(size, width, 3)
    mask = layout["mask"].to(pos.dtype)
    count = mask.sum(1).clamp_min(1.0)[:, None, None]
    return (pos - (pos * mask[..., None]).sum(1, keepdim=True) / count) * mask[..., None]


def pair_dist(x):
    """Euclidean distances (B, W, W), differentiable and finite at 0."""
    diff = x[:, :, None] - x[:, None, :]
    return (diff.square().sum(-1) + 1e-8).sqrt()


def reflection_kabsch_rmsd(x, y, mask):
    """O(3) Procrustes RMSD per molecule (reflections allowed). Metric only: never differentiated."""
    with torch.no_grad():
        x, y, m = x.double(), y.double(), mask.double()[..., None]
        n = m.sum(1).clamp_min(1)
        x = (x - (x * m).sum(1, keepdim=True) / n[:, None]) * m
        y = (y - (y * m).sum(1, keepdim=True) / n[:, None]) * m
        sigma = torch.linalg.svdvals(x.transpose(1, 2) @ y).sum(-1)
        rmsd2 = ((x.square().sum((1, 2)) + y.square().sum((1, 2)) - 2 * sigma) / n[:, 0]).clamp_min(0)
        return rmsd2.sqrt().float()


@torch.no_grad()
def accumulate(d_h, x, batch, aut, pos=None):
    """One device batch -> {stratum: counts}. d_h (B, W, W) served distances, x (B, W, 3) served coordinates, aut (B,) bool automorphic.
    `pos` (B, W, 3) replaces the raw DFT coordinates (automorphism-aligned reference); default = raw DFT labels (Gate 2A definition)."""
    layout = batch.execution_layout
    mask, spd = layout["mask"], layout["topo"]["spd"].long()
    width = mask.shape[1]
    ref = dense_true(batch) if pos is None else pos
    d_t = pair_dist(ref)
    upper = mask[:, :, None] & mask[:, None, :] & torch.triu(torch.ones(width, width, dtype=torch.bool, device=mask.device), 1)[None] \
        & batch.valid_mol[:, None, None]
    err = (d_h - d_t).abs()
    rmsd = reflection_kabsch_rmsd(x, ref, mask)
    min_pair = torch.where(upper, d_h, torch.full_like(d_h, 1e9)).amin((1, 2))
    has = upper.any(2).any(1)
    out = {}
    for name in STRATA:
        sm = torch.ones_like(aut) if name == "all" else (aut if name == "automorphic" else ~aut)
        up = upper & sm[:, None, None]
        near = up & (d_t < 8.0)
        acc = dict(buckets={b: (float((err * (near & ((spd == b) if b < 5 else (spd >= 5)))).sum()),
                                int((near & ((spd == b) if b < 5 else (spd >= 5))).sum())) for b in SPD_BUCKETS},
                   all=(float((err * near).sum()), int(near.sum())))
        far = up & (spd >= 3)
        for tag, cut in (("clash10", 1.0), ("clash12", 1.2), ("clash15", 1.5)):
            acc[tag] = (int((far & (d_h < cut)).sum()), int(far.sum()))
        hs = has & sm
        acc["overlap03"] = (int(((min_pair < 0.3) & hs).sum()), int(hs.sum()))
        acc["rmsd"] = (float((rmsd * hs).sum()), int(hs.sum()))
        out[name] = acc
    return out


def merge(accs):
    """list of accumulate() outputs -> {stratum: metrics}."""
    res = {}
    for name in STRATA:
        tot = dict(buckets={b: [0.0, 0] for b in SPD_BUCKETS}, all=[0.0, 0], clash10=[0, 0], clash12=[0, 0], clash15=[0, 0], overlap03=[0, 0], rmsd=[0.0, 0])
        for a in accs:
            a = a[name]
            for b in SPD_BUCKETS:
                tot["buckets"][b][0] += a["buckets"][b][0]
                tot["buckets"][b][1] += a["buckets"][b][1]
            for key in ("all", "clash10", "clash12", "clash15", "overlap03", "rmsd"):
                tot[key][0] += a[key][0]
                tot[key][1] += a[key][1]
        m = {f"mae_spd{b}" if b < 5 else "mae_spd5plus": tot["buckets"][b][0] / max(tot["buckets"][b][1], 1) for b in SPD_BUCKETS}
        m["mae_all_near"] = tot["all"][0] / max(tot["all"][1], 1)
        m["clash_lt1.0_rate"] = tot["clash10"][0] / max(tot["clash10"][1], 1)
        m["clash_lt1.2_rate"] = tot["clash12"][0] / max(tot["clash12"][1], 1)
        m["clash_lt1.5_rate"] = tot["clash15"][0] / max(tot["clash15"][1], 1)
        m["overlap_lt0.3_mol_rate"] = tot["overlap03"][0] / max(tot["overlap03"][1], 1)
        m["rmsd_o3_mean"] = tot["rmsd"][0] / max(tot["rmsd"][1], 1)
        m["molecules"], m["pairs_near"], m["pairs_spd_ge3"] = tot["rmsd"][1], tot["all"][1], tot["clash12"][1]
        res[name] = m
    return res


def m2_by_stratum(abs_err_meV, aut):
    abs_err_meV, aut = np.asarray(abs_err_meV), np.asarray(aut)
    pick = dict(all=np.ones_like(aut), non_automorphic=~aut, automorphic=aut)
    return {k: dict(gap_mae_meV=float(abs_err_meV[v].mean()), molecules=int(v.sum())) for k, v in pick.items()}
