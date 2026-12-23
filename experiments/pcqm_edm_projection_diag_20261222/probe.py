"""Project M1's per-pair distance distributions onto 3D structures and compare distance errors (protocol.md). CPU only."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"))
import runtime as rt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import models  # noqa: E402
from sidecar import BIN_CENTERS, DEV_START, Cohort, pair_index, shortest_paths, to_device  # noqa: E402


def mds(D):
    n = len(D)
    J = torch.eye(n) - 1.0 / n
    val, vec = torch.linalg.eigh(-0.5 * J @ (D * D) @ J)
    return vec[:, -3:] * val[-3:].clamp_min(0).sqrt()


def embed(x0, i, j, owner, count, objective, steps=600):
    """x0: (S, atoms, 3) for all molecules at once (independent terms, so Adam acts per molecule).
    Returns every pair's distance from the start with the lowest objective of its own molecule."""
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def dist():
        return ((x[:, i] - x[:, j]) ** 2).sum(-1).add(1e-8).sqrt()

    for _ in range(steps):
        objective(dist()).sum().backward()
        opt.step()
        opt.zero_grad()
        sched.step()
    with torch.no_grad():
        d = dist()
        total = torch.zeros(len(x), count).index_add_(1, owner, objective(d))
        return d[total.argmin(0)[owner], torch.arange(len(i))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(p, "m1")
    p.add_argument("--molecules", type=int, default=2000)
    p.add_argument("--out", type=Path, default=HERE / "result.json")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    t0 = time.time()
    cohort = Cohort(args.fixed, rt.load_shards(args), "development")
    pool = np.arange(501000 - DEV_START, 550000 - DEV_START)
    rows = np.random.default_rng(0).choice(pool, args.molecules, replace=False)
    rows = rows[np.argsort(cohort.sizes()[rows], kind="stable")]
    build = models.construct_family_model
    models.construct_family_model = lambda recipe, state: build(SimpleNamespace(seed=42), state)
    m1 = models.TGTNet("m1")
    m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=False)["model"], strict=True)
    m1.eval().requires_grad_(False)
    centers = BIN_CENTERS.float()
    step = float(centers[1] - centers[0])
    mols = []
    for s in range(0, len(rows), 32):
        b = to_device(cohort.make_batch(rows[s:s + 32]), "cpu")
        with torch.no_grad():
            _, pair = m1(b)
            g, i, j = pair_index(b, only_valid=False)
            logp = m1.logits(pair, g, i, j).float().log_softmax(-1)
        spd = shortest_paths(b)[g, i, j]
        mask = b.execution_layout["mask"]
        for k in range(len(mask)):
            keep = g == k
            if not bool(b.valid_mol[k]) or not bool(keep.any()):
                continue
            n = int(mask[k].sum())
            pos = b.pos[b.batch == k]
            mols.append((n, i[keep], j[keep], logp[keep], spd[keep], (pos[i[keep]] - pos[j[keep]]).norm(dim=-1)))
        print(f"M1 {min(s + 32, len(rows))}/{len(rows)} {time.time() - t0:.0f}s", flush=True)

    keys = ("mean", "median", "mode", "P1", "P2", "true_projected")
    errors = {k: [] for k in keys}
    counts, hops = [], {k: [] for k in ("hop", *keys)}
    for first in range(0, len(mols), 250):
        group = mols[first:first + 250]
        sizes = [m[0] for m in group]
        offset = np.concatenate([[0], np.cumsum(sizes)])
        i = torch.cat([m[1] + int(o) for m, o in zip(group, offset)])
        j = torch.cat([m[2] + int(o) for m, o in zip(group, offset)])
        logp = torch.cat([m[3] for m in group])
        spd = torch.cat([m[4] for m in group])
        true = torch.cat([m[5] for m in group])
        npairs = [len(m[1]) for m in group]
        owner = torch.repeat_interleave(torch.arange(len(group)), torch.tensor(npairs))
        prob = logp.exp()
        mean = (prob * centers).sum(-1)
        std = ((prob * (centers - mean[:, None]) ** 2).sum(-1)).sqrt()
        median = centers[(prob.cumsum(-1) < 0.5).sum(-1).clamp_max(len(centers) - 1)]
        mode = centers[prob.argmax(-1)]
        weight = 1.0 / (std + 0.1)

        def starts(target):
            x0 = []
            for m, t in zip(group, target.split(npairs)):
                n = m[0]
                D = torch.zeros(n, n)
                D[m[1], m[2]] = D[m[2], m[1]] = t
                base = mds(D) if n > 3 else torch.randn(n, 3)
                x0.append(torch.stack([base] + [base + 0.3 * torch.randn(n, 3) for _ in range(3)]))
            return torch.cat(x0, dim=1)

        def likelihood(d):
            u = ((d - centers[0]) / step).clamp(0, len(centers) - 1.001)
            low = u.floor().long()
            row = torch.arange(d.shape[1])
            a = logp[row, low]
            return -(a + (u - low) * (logp[row, low + 1] - a))

        def run(x0, objective):
            return embed(x0, i, j, owner, len(group), objective)

        start = starts(median)
        out = dict(mean=mean, median=median, mode=mode,
                   P1=run(start, lambda d: weight * (d - median).abs()),
                   P2=run(start, likelihood),
                   true_projected=run(starts(true), lambda d: (d - true).abs()))
        near = true < 8.0
        per_mol = torch.tensor(npairs)
        counts += [int(x.sum()) for x in near.split(npairs)]
        for k in keys:
            gap = (out[k] - true).abs()
            errors[k] += [float((a_ * b_).sum()) for a_, b_ in zip(gap.split(npairs), near.split(npairs))]
            hops[k].append(gap[near])
        hops["hop"].append(spd[near])
        print(f"embed {min(first + 250, len(mols))}/{len(mols)} {time.time() - t0:.0f}s", flush=True)

    counts = np.array(counts)
    err = {k: np.array(v) for k, v in errors.items()}
    mae = {k: float(v.sum() / counts.sum()) for k, v in err.items()}
    best = min(("mean", "median", "mode"), key=mae.get)
    rng = np.random.default_rng(1)
    draws = rng.integers(0, len(counts), (2000, len(counts)))
    diff = (err["P1"][draws].sum(1) - err[best][draws].sum(1)) / counts[draws].sum(1)
    ci = [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]
    ratio = mae["P1"] / mae[best]
    hop = torch.cat(hops["hop"])
    by_hop = {name: {k: float(torch.cat(hops[k])[sel].mean()) for k in (best, "P1", "P2")}
              for name, sel in (("1", hop == 1), ("2", hop == 2), ("3", hop == 3), (">=4", hop >= 4))}
    verdict = ("INVALID" if mae["true_projected"] >= 0.02 else
               "PASS" if ratio <= 0.95 and ci[1] < 0 else "ABANDON" if ratio >= 1.0 else "GREY")
    result = dict(molecules=len(counts), pairs=int(counts.sum()), mae_A=mae, baseline=best, ratio_P1=ratio,
                  diff_P1_ci=ci, by_hop_A=by_hop, verdict=verdict, seconds=time.time() - t0)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
