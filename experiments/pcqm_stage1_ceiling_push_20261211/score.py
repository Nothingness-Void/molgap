"""Front-half scorer on dev [500000, 550000): MAE / RMSE / within 0.2, 0.1, 0.05 A per readout and SPD, plus
rotatable SPD3 valley error. Per-molecule sums are saved so any two runs can be compared by paired bootstrap.

  score.py run --name m1_500k --ckpt <final_ema.pt> [--arch base] [--draws 8]
  score.py diff --base m1_500k --cand <name> [--readout median]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIMARY = Path("D:/文档/molgap")
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(ROOT / "experiments" / "pcqm_tgt_neural_dist_500k_20261204"), str(ROOT / "src")]

from sidecar import (BIN_CENTERS, DELTA, Cohort, pair_index, shortest_paths, sidecar_shards,  # noqa: E402
                     to_device, true_bins)

LOCAL = dict(
    fixed="D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed",
    sidecar="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121",
    dev_dir="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123")
DIAG = PRIMARY / "experiments" / "pcqm_stage1_rotdiag_local_20261211" / "cache" / "dev.npz"
OUT = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/scores")
STRATA = ("all", "lt8", "spd1", "spd2", "spd3", "spd4", "spd5p", "ge4_lt8")
FIELDS = ("n", "abs", "sq", "w02", "w01", "w005")
EDGES = torch.cat([torch.arange(64) * DELTA, torch.tensor([8.4])]).float()  # overflow bin spans [8.0, 8.4]


def readouts(probs):
    """(P, 64) or finer (P, 63 s + 1) probabilities -> mode bin center, interpolated median, mean, window."""
    last = probs.shape[1] - 1
    if last == 63:
        centers, edges = BIN_CENTERS.to(probs.device), EDGES.to(probs.device)
    else:
        step = DELTA * 63 / last
        edges = torch.cat([torch.arange(last + 1, device=probs.device) * step, probs.new_tensor([8.4])])
        centers = torch.cat([(edges[:last] + edges[1:last + 1]) / 2, probs.new_tensor([8.2])])
    cdf = probs.cumsum(-1)
    k = (cdf < 0.5 * cdf[:, -1:]).sum(-1).clamp(max=last)
    before = torch.where(k > 0, cdf.gather(1, (k - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(cdf[:, 0]))
    mass = probs.gather(1, k[:, None])[:, 0].clamp_min(1e-12)
    frac = ((0.5 * cdf[:, -1] - before) / mass).clamp(0, 1)
    median = edges[k] + frac * (edges[k + 1] - edges[k])
    # window: the x whose [x - 0.1, x + 0.1] holds the most mass (the Bayes readout for the "within 0.1 A" share)
    grid = torch.arange(0.7, 8.4, 0.02, device=probs.device)
    total = torch.cat((torch.zeros_like(cdf[:, :1]), cdf), 1)  # CDF at the edges

    def cdf_at(x):
        i = (torch.searchsorted(edges, x, right=True) - 1).clamp(0, last)
        f = ((x - edges[i]) / (edges[i + 1] - edges[i])).clamp(0, 1)
        return total[:, i] + f * (total[:, i + 1] - total[:, i])

    window = grid[(cdf_at(grid + 0.1) - cdf_at(grid - 0.1)).argmax(-1)]
    return dict(mode=centers[probs.argmax(-1)], median=median, mean=(probs * centers).sum(-1) / cdf[:, -1],
                window=window)


def dev_cohort():
    shards = sidecar_shards(LOCAL["sidecar"], LOCAL["sidecar"] + "/manifest.json",
                            LOCAL["dev_dir"] + "/manifest.json", LOCAL["dev_dir"])
    return Cohort(LOCAL["fixed"], shards, "development")


def valley_table():
    z = np.load(DIAG)
    pick = (z["spd"] == 3) & np.isin(z["cls"], (3, 4))  # rotatable sp3-sp3, sp2-sp3
    return {k: z[k][pick] for k in ("row", "i", "j", "phi", "d30", "d120", "dist")}


def valley_of_distance(d, d30, d120):
    return np.where(d < d30, 0, np.where(d < d120, 1, 2))


@torch.no_grad()
def score(predict, name, draws=1):
    """predict(batch, g, i, j) -> (P, 64) probabilities, or dict(probs=..., value=continuous distance)."""
    dev = dev_cohort()
    table = valley_table()
    first = np.searchsorted(table["row"], np.arange(dev.num_rows + 1))
    sums, valley_err, valley_n, ce = {}, {}, np.zeros(dev.num_rows), np.zeros((dev.num_rows, 2))
    for cpu, rows in dev.batches(256):
        batch = to_device(cpu)
        g, i, j = pair_index(batch)
        distance, bins = true_bins(batch, g, i, j)
        spd = shortest_paths(batch)[g, i, j]
        probs, value, fine = 0.0, 0.0, 0.0
        for _ in range(draws):
            out = predict(batch, g, i, j)
            out = out if isinstance(out, dict) else dict(probs=out)
            probs = probs + out["probs"]
            value = value + out.get("value", 0.0)
            fine = fine + out.get("fine", 0.0)
        probs = probs / draws
        reads = readouts(fine / draws if torch.is_tensor(fine) else probs)
        if torch.is_tensor(value):
            reads["value"] = value / draws
        nll = -probs.gather(1, bins[:, None])[:, 0].clamp_min(1e-12).log()
        lt8 = distance < 8.0
        masks = (torch.ones_like(lt8), lt8, spd == 1, spd == 2, spd == 3, spd == 4, spd >= 5, lt8 & (spd >= 4))
        rows_t = torch.from_numpy(rows).cuda()
        ce_batch = torch.zeros((len(rows), 2), device="cuda", dtype=torch.float64)
        ce_batch.index_add_(0, g[lt8], torch.stack([nll[lt8], torch.ones_like(nll[lt8])], 1).double())
        ce[rows] = ce_batch.cpu().numpy()
        # rotatable SPD3 valley pairs of this batch
        index = np.concatenate([np.arange(first[r], first[r + 1]) for r in rows]).astype(np.int64)
        graph = np.repeat(np.arange(len(rows)), first[rows + 1] - first[rows])
        lookup = torch.full((len(rows), batch.execution_layout["mask"].shape[1], batch.execution_layout["mask"].shape[1]),
                            -1, device="cuda", dtype=torch.long)
        lookup[g, i, j] = torch.arange(len(g), device="cuda")
        at = lookup[torch.from_numpy(graph).cuda(), torch.from_numpy(table["i"][index]).long().cuda(),
                    torch.from_numpy(table["j"][index]).long().cuda()]
        assert bool((at >= 0).all())
        assert np.allclose(distance[at].cpu().numpy(), table["dist"][index], atol=1e-3)
        truth = np.where(table["phi"][index] < 30, 0, np.where(table["phi"][index] < 120, 1, 2))
        np.add.at(valley_n, rows[graph], 1)
        for readout, pred in reads.items():
            error = (pred - distance).abs().double()
            cols = torch.stack([torch.ones_like(error), error, error ** 2, (error <= 0.2).double(),
                                (error <= 0.1).double(), (error <= 0.05).double()], 1)
            store = sums.setdefault(readout, np.zeros((dev.num_rows, len(STRATA), len(FIELDS))))
            for s, mask in enumerate(masks):
                acc = torch.zeros((len(rows), len(FIELDS)), device="cuda", dtype=torch.float64)
                acc.index_add_(0, g[mask], cols[mask])
                store[rows, s] = acc.cpu().numpy()
            bad = valley_of_distance(pred[at].cpu().numpy(), table["d30"][index], table["d120"][index]) != truth
            wrong = valley_err.setdefault(readout, np.zeros(dev.num_rows))
            np.add.at(wrong, rows[graph], bad)
        del rows_t
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", valley_n=valley_n, ce=ce,
                        **{f"sums_{k}": v for k, v in sums.items()}, **{f"valley_{k}": v for k, v in valley_err.items()})
    report = summarize(name)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"score_{name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def summarize(name):
    z = np.load(OUT / f"{name}.npz")
    out = dict(ce_pair_lt8=float(z["ce"][:, 0].sum() / z["ce"][:, 1].sum()))
    for key in z.files:
        if not key.startswith("sums_"):
            continue
        readout = key[5:]
        total = z[key].sum(0)
        out[readout] = {stratum: dict(pairs=int(t[0]), mae=t[1] / t[0], rmse=float(np.sqrt(t[2] / t[0])),
                                      within02=t[3] / t[0], within01=t[4] / t[0], within005=t[5] / t[0])
                        for stratum, t in zip(STRATA, total)}
        out[readout]["rot_spd3_valley_error"] = float(z[f"valley_{readout}"].sum() / z["valley_n"].sum())
    return out


def bootstrap(num_a, num_b, den, draws=10_000, seed=0):
    """Paired molecule bootstrap of (sum(num_b) - sum(num_a)) / sum(den): point and 95% interval."""
    keep = den > 0
    diff, den = torch.from_numpy((num_b - num_a)[keep]).cuda(), torch.from_numpy(den[keep]).cuda()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for start in range(0, draws, 200):
        pick = torch.randint(0, len(diff), (min(200, draws - start), len(diff)), generator=gen, device="cuda")
        out.append(diff[pick].sum(1) / den[pick].sum(1))
    low, high = torch.quantile(torch.cat(out), torch.tensor([0.025, 0.975], dtype=torch.float64).cuda()).tolist()
    return dict(delta=float(diff.sum() / den.sum()), ci95=[low, high])


def compare(base, cand, readout="median", cand_readout=None):
    a, b = np.load(OUT / f"{base}.npz"), np.load(OUT / f"{cand}.npz")
    rb = cand_readout or readout
    out = dict(base=base, cand=cand, base_readout=readout, cand_readout=rb)
    for s, stratum in enumerate(STRATA):
        n = a[f"sums_{readout}"][:, s, 0]
        for f, field in ((1, "mae"), (4, "within01")):
            out[f"{stratum}_{field}"] = bootstrap(a[f"sums_{readout}"][:, s, f], b[f"sums_{rb}"][:, s, f], n)
    out["rot_spd3_valley_error"] = bootstrap(a[f"valley_{readout}"], b[f"valley_{rb}"], a["valley_n"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--name", required=True)
    run.add_argument("--ckpt", required=True)
    run.add_argument("--arch", default="base")
    run.add_argument("--draws", type=int, default=1, help="> 1: average probabilities over dropout passes")
    diff = sub.add_parser("diff")
    diff.add_argument("--base", required=True)
    diff.add_argument("--cand", required=True)
    diff.add_argument("--readout", default="median")
    diff.add_argument("--cand-readout", default=None)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.8)
    if args.cmd == "diff":
        print(json.dumps(compare(args.base, args.cand, args.readout, args.cand_readout), indent=1))
        return
    from arms import load_predictor
    torch.manual_seed(0)
    predict = load_predictor(args.arch, args.ckpt, dropout=args.draws > 1)
    report = score(predict, args.name, args.draws)
    for readout in ("mode", "median", "mean", "window", "value"):
        if readout in report:
            a, c = report[readout]["all"], report[readout]["lt8"]
            print(f"{args.name} {readout:6s} all mae={a['mae']:.4f} rmse={a['rmse']:.4f} w0.1={a['within01']:.4f} | "
                  f"lt8 mae={c['mae']:.4f} rmse={c['rmse']:.4f} w0.2={c['within02']:.4f} w0.1={c['within01']:.4f} "
                  f"w0.05={c['within005']:.4f} | valley_err={report[readout]['rot_spd3_valley_error']:.4f}")
    print(f"ce_pair_lt8={report['ce_pair_lt8']:.4f}")


if __name__ == "__main__":
    main()
