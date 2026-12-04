"""TGT section 3.2 Eq. 7 locally-smoothed 3D noise: r'_i = r_i + sum_j w_ij u_j, w_ij = exp(-|r_i - r_j| / nu).

The sum runs over all real atoms j including j = i (w_ii = 1). `normalize=True` divides each row by
sqrt(sum_j w_ij^2), so every atom's displacement has per-axis std exactly sigma regardless of local density.
"""
import numpy as np
import torch

from sidecar import dense_positions, pair_index, shortest_paths, to_device

NU = 1.0


def smooth_noise(dense, mask, sigma, generator, *, nu=NU, normalize=True):
    """dense (B, L, 3) clean positions, mask (B, L). Returns displacement (B, L, 3)."""
    weight = torch.exp(-torch.cdist(dense, dense) / nu) * mask[:, None, :]
    unit = torch.randn(dense.shape, device=dense.device, generator=generator) * sigma * mask[..., None]
    shift = weight @ unit
    if normalize:
        shift = shift / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return shift * mask[..., None]


def noisy_distances(dense, mask, sigma, generator, *, nu=NU, normalize=True):
    shifted = dense + smooth_noise(dense, mask, sigma, generator, nu=nu, normalize=normalize)
    return torch.cdist(shifted, shifted)


@torch.no_grad()
def audit(cohort, rows, sigmas=(0.10, 0.15, 0.20), seed=7, device="cuda"):
    """Displacement RMS and non-bonded distance MAE for raw vs row-L2-normalized noise on `rows`.

    Reported per atom-count stratum so the largest 40-50 atom molecules are visible on their own.
    """
    sizes = np.diff(cohort.xptr)[rows]
    # PCQM4Mv2 graphs are heavy-atom only with at most 20 atoms (the "40-50 atoms" in the handoff counts hydrogens).
    strata = {"<=12": sizes <= 12, "13-16": (sizes > 12) & (sizes <= 16), "17-20": sizes >= 17}
    result = {}
    generator = torch.Generator(device=device).manual_seed(seed)
    for name, selector in strata.items():
        chosen = rows[selector]
        if not len(chosen):
            continue
        table = {}
        for normalize in (False, True):
            for sigma in sigmas:
                sq, count, err, err4, pairs, pairs4, worst = 0.0, 0, 0.0, 0.0, 0, 0, 0.0
                for start in range(0, len(chosen), 128):
                    batch = to_device(cohort.make_batch(chosen[start:start + 128]), device)
                    dense, mask = dense_positions(batch), batch.execution_layout["mask"].float()
                    shift = smooth_noise(dense, mask, sigma, generator, normalize=normalize)
                    magnitude = shift.norm(dim=-1)[mask > 0]
                    sq += float(magnitude.square().sum()) / 3.0
                    count += len(magnitude)
                    worst = max(worst, float(magnitude.max()))
                    g, i, j = pair_index(batch)
                    clean = (dense[g, i] - dense[g, j]).norm(dim=-1)
                    noisy = (dense[g, i] + shift[g, i] - dense[g, j] - shift[g, j]).norm(dim=-1)
                    spd = shortest_paths(batch)[g, i, j]
                    diff = (noisy - clean).abs()
                    nonbonded, far = spd >= 2, spd >= 4
                    err += float(diff[nonbonded].sum())
                    pairs += int(nonbonded.sum())
                    err4 += float(diff[far].sum())
                    pairs4 += int(far.sum())
                table[f"{'normalized' if normalize else 'raw'}_sigma{sigma:.2f}"] = dict(
                    per_axis_rms=(sq / count) ** 0.5, max_displacement=worst,
                    nonbonded_mae=err / max(pairs, 1), mae_ge4=err4 / max(pairs4, 1))
        result[name] = dict(molecules=int(len(chosen)), mean_atoms=float(sizes[selector].mean()), noise=table)
    return result


def audit_rows(cohort, total=1000, large_quota=300, seed=11):
    """1,000 train molecules: all strata sampled, with a guaranteed block of the largest (17-20 heavy atoms) ones."""
    rng = np.random.default_rng(seed)
    sizes = np.diff(cohort.xptr)
    large = np.flatnonzero(sizes >= 17)
    take = min(large_quota, len(large))
    big = rng.choice(large, take, replace=False) if take else np.array([], dtype=int)
    rest = rng.choice(np.setdiff1d(np.arange(len(sizes)), big), total - take, replace=False)
    rows = np.sort(np.concatenate([big, rest])).astype(np.int64)
    return rows[cohort.valid[rows]]
