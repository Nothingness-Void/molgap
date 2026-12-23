"""Does running the frozen M1 in fp16 change the sampled distances? Fixed M1 and Stage 2 weights, dev rows.

Prints one JSON line: the change in the per-pair sampling distribution (total variation), the share of pairs
whose most likely bin moves, non-finite logits, and dev K=1 gap MAE with fp32 and fp16 M1 distances.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402  (puts the reference experiment on sys.path)

from engine import LOCAL  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from demol3d import DeMol3D  # noqa: E402
from eval_gates import M1_LOCAL, load_sampler  # noqa: E402
from sidecar import Cohort, sidecar_shards  # noqa: E402
from fastdemol import Store, collate, dense_distances, m1_pair, shape_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in LOCAL.items():
        parser.add_argument("--" + name.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", required=True, type=Path, help="Stage 2 final_ema.pt")
    parser.add_argument("--train-rows", type=int, default=500_000, help="rows that set the label normalization")
    parser.add_argument("--dev-rows", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.8)
    torch.backends.cuda.matmul.allow_tf32 = False
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    train = Cohort(args.fixed, shards, "train", rows=args.train_rows, cells=args.cells)
    labels = train.labels[:train.num_rows]
    mean, std = float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64))
    del train
    dev = Cohort(args.fixed, shards, "development", rows=args.dev_rows, cells=args.cells)
    store = Store(dev)
    sampler = load_sampler(args.m1)
    m1, centers = sampler.m1.eval(), fastdemol.BIN_CENTERS.cuda()
    m2 = DeMol3D(use_through_space=True).cuda()
    m2.load_state_dict(torch.load(args.m2, map_location="cpu", weights_only=True)["model"])
    m2.eval()
    total = dict(pairs=0, tv=0.0, flips=0, nonfinite=0)
    worst_tv, errors = 0.0, dict(fp32=[], fp16=[])
    atoms = np.diff(np.asarray(store.ptr_cpu["atom"]))
    order = np.argsort(atoms, kind="stable")
    with torch.no_grad():
        for start in range(0, len(order), 256):
            rows = torch.from_numpy(order[start:start + 256].copy())
            caps = shape_of([store.totals(rows.numpy())])
            batch = collate(store, rows.cuda(), caps, dense=True, pairs=True, edges=True)
            graph, i, j = batch.pairs
            real = batch.pair_weight > 0
            logits = {}
            for name in ("fp32", "fp16"):
                with torch.autocast("cuda", dtype=torch.float16, enabled=name == "fp16", cache_enabled=False):
                    logits[name] = m1.logits(m1_pair(m1, batch), graph, i, j)
                distance = dense_distances(batch, centers[logits[name].argmax(-1)])
                sink = distance.new_zeros((batch.num_graphs - len(rows),) + distance.shape[1:])
                gap, _ = m2(batch, torch.cat((distance, sink)))  # padded rows belong to the sink graphs
                gap = gap.float()[:len(rows)]
                errors[name].append((gap * std + mean - batch.y[:len(rows)]).abs().cpu())
            p, q = logits["fp32"][real].float(), logits["fp16"][real].float()
            total["nonfinite"] += int((~torch.isfinite(q)).any(-1).sum())
            tv = 0.5 * (p.softmax(-1) - q.softmax(-1)).abs().sum(-1)
            total["pairs"] += len(tv)
            total["tv"] += float(tv.sum())
            total["flips"] += int((p.argmax(-1) != q.argmax(-1)).sum())
            worst_tv = max(worst_tv, float(tv.max()))
    mae = {name: float(torch.cat(values).double().mean()) * 1000 for name, values in errors.items()}
    record = dict(kind="m1fp16", molecules=len(order), pairs=total["pairs"], mean_tv=total["tv"] / total["pairs"],
                  max_tv=worst_tv, argmax_flip_share=total["flips"] / total["pairs"],
                  nonfinite_pairs=total["nonfinite"], dev_k1_mae_meV_m1_fp32=mae["fp32"],
                  dev_k1_mae_meV_m1_fp16=mae["fp16"], delta_meV=mae["fp16"] - mae["fp32"])
    print(json.dumps(record), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "m1fp16.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(main())
