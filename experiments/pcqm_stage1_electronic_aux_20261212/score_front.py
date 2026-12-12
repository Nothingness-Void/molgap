"""Front-only scorer on dev [500000, 550000): lt8 interpolated-median distance MAE per molecule, paired bootstrap.

  score_front.py --ckpt A=path [--ckpt B=path ...] [--aux-r2 A]   (aux heads are stripped before loading as plain M1)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

MAIN = Path("D:/文档/molgap/experiments/pcqm_tgt_neural_dist_500k_20261204")
sys.path.insert(0, str(MAIN)); sys.path.insert(0, "D:/文档/molgap/src")
import engine  # noqa: E402
import torch  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import DELTA, Cohort, pair_index, sidecar_shards, to_device, true_bins  # noqa: E402

ART = "D:/molgap-artifacts/electronic-aux-20261212"


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    aux = {k: v for k, v in state.items() if k.startswith("aux_")}
    model = TGTNet("m1").cuda()
    model.load_state_dict({k.removeprefix("core."): v for k, v in state.items() if not k.startswith("aux_")}, strict=True)
    return model.eval(), aux


def median_distance(probs):
    cdf = probs.cumsum(-1)
    k = (cdf < 0.5).sum(-1).clamp(max=62)
    prev = torch.where(k > 0, cdf.gather(-1, (k - 1).clamp(min=0)[:, None]).squeeze(-1), torch.zeros_like(k, dtype=cdf.dtype))
    p = probs.gather(-1, k[:, None]).squeeze(-1).clamp(min=1e-9)
    return (k + ((0.5 - prev) / p).clamp(0, 1)) * DELTA


@torch.no_grad()
def score(model, dev):
    err, cnt = np.zeros(dev.num_rows), np.zeros(dev.num_rows)
    for cpu, rows in dev.batches(256):
        batch = to_device(cpu)
        _, pair = model(batch)
        g, i, j = pair_index(batch)
        distance, _ = true_bins(batch, g, i, j)
        d = median_distance(model.logits(pair, g, i, j).softmax(-1))
        keep = distance < 8.0
        e = torch.zeros(batch.num_graphs, device=d.device).index_add_(0, g[keep], (d - distance).abs()[keep])
        c = torch.zeros(batch.num_graphs, device=d.device).index_add_(0, g[keep], torch.ones_like(d[keep]))
        err[rows], cnt[rows] = e.cpu().numpy(), c.cpu().numpy()
    return err, cnt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", action="append", required=True, help="name=path")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    a = argparse.Namespace(**{k: v for k, v in engine.LOCAL.items()})
    dev = Cohort(a.fixed, sidecar_shards(a.sidecar_dir, a.train_manifest, a.dev_manifest, a.dev_dir), "development")
    res = {}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        model, _ = load(path)
        res[name] = score(model, dev)
        print(name, "lt8 median MAE", res[name][0].sum() / res[name][1].sum(), flush=True)
    names = list(res)
    out = {n: float(res[n][0].sum() / res[n][1].sum()) for n in names}
    rng = np.random.default_rng(0)
    for n in names[1:]:
        e0, c = res[names[0]]; e1, _ = res[n]
        keep = c > 0
        idx = rng.integers(0, keep.sum(), (2000, keep.sum()))
        d = (e1[keep][idx].sum(1) - e0[keep][idx].sum(1)) / c[keep][idx].sum(1)
        out[f"{n}_minus_{names[0]}"] = [float((e1.sum() - e0.sum()) / c.sum()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    print(json.dumps(out, indent=1))
    json.dump(out, open(Path(__file__).with_name("score_front_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
