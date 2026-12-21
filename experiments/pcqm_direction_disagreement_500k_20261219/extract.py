"""GPU job: cross-fit extraction. Front A scores rows [250K,500K), front B scores rows [0,250K); per eligible pair features + DFT label.

Writes evidence/pairs_{A,B}.npz and evidence/extract_meta.json. Inference only (eval mode, fp32, no dropout). See protocol.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (FLOAT_KEYS, FRONT_A, FRONT_A_SHA, FRONT_B, FRONT_B_SHA, INT_KEYS, HERE, label_of, load_front, pair_block, rt,
                    watchdog)
import numpy as np
import torch
from models import molecule_mean_ce
from sidecar import Cohort, dense_positions, distance_bins, pair_index, sha256_file, to_device

HALVES = {"A": (FRONT_A, FRONT_A_SHA, (0, 250_000), (250_000, 500_000)),   # name: (ckpt, sha, training rows, evaluation rows)
          "B": (FRONT_B, FRONT_B_SHA, (250_000, 500_000), (0, 250_000))}


@torch.no_grad()
def mean_ce(model, train, rows):
    """Mean per-molecule pair cross-entropy of a front on rows (valid DFT molecules only)."""
    total, count = 0.0, 0
    batches = rt.Batches(train, 256, rows=rows)
    for step in range(len(batches)):
        cpu, _ = batches[step]
        b = to_device(cpu)
        g, i, j = pair_index(b, only_valid=True)
        if len(g) == 0:
            continue
        logits = model.logits(model(b)[1], g, i, j)
        pos = dense_positions(b)
        bins = distance_bins((pos[g, i] - pos[g, j]).norm(dim=-1))
        loss, _ = molecule_mean_ce(logits, bins, g, b.num_graphs)
        total += float(loss) * len(torch.unique(g))
        count += len(torch.unique(g))
    return total / count


def swap_and_head_tests(model, b):
    """Protocol tests on one real batch: head(avg) equals TGTNet.logits exactly; reversing every pair leaves all features unchanged."""
    idx = pair_index(b, only_valid=False)
    pair = model(b)[1]  # one forward; the swapped call reuses it so only the index order differs
    block = pair_block(model, b, idx, pair=pair)
    reference = model.logits(pair, *idx).softmax(-1)
    assert torch.equal(reference, block["pbar"]), "pbar differs from TGTNet.logits"
    swapped = pair_block(model, b, (idx[0], idx[2], idx[1]), pair=pair)
    worst = 0.0
    for key in FLOAT_KEYS:
        worst = max(worst, float((block[key] - swapped[key]).abs().max()))
    for key in ("elig", "a", "c", "spd", "elem_lo", "elem_hi", "deg_lo", "deg_hi", "ring_lo", "ring_hi"):
        assert torch.equal(block[key], swapped[key]), f"swap changes {key}"
    assert worst < 1e-5, f"swap changes a float feature by {worst}"
    return worst


def run_half(name, args, train, report):
    path, sha, own, other = HALVES[name]
    if sha256_file(path) != sha:
        raise ValueError(f"front {name} checkpoint differs")
    model = load_front(path)
    n = args.rows_limit
    own_rows = np.arange(own[0], own[0] + min(2000, n or 2000))
    other_rows = np.arange(other[0], other[0] + min(2000, n or 2000))
    report[f"front_{name}_ce_own_half"] = mean_ce(model, train, own_rows)
    report[f"front_{name}_ce_eval_half"] = mean_ce(model, train, other_rows)
    print(f"front {name}: pair CE on own training rows {report[f'front_{name}_ce_own_half']:.3f}, on its evaluation half "
          f"{report[f'front_{name}_ce_eval_half']:.3f}", flush=True)
    rows = np.arange(other[0], other[1] if not n else other[0] + n)
    batches = rt.Batches(train, 256, rows=rows)
    vec = args.vec_subsample > 0  # post-hoc supplementary run: random subsample of eligible pairs plus 32-channel vectors
    gen = torch.Generator(device="cuda").manual_seed(2026)
    store = {k: [] for k in ("mol", "label", *FLOAT_KEYS, *INT_KEYS, *(("vec_s", "vec_d") if vec else ()))}
    counts = dict(valid_molecules=0, pairs_3=0, pairs_4_6=0, elig_3=0, elig_4_6=0, contested_3=0, contested_4_6=0)
    t0 = time.time()
    with torch.no_grad():
        for step in range(len(batches)):
            cpu, brows = batches[step]
            b = to_device(cpu)
            idx = pair_index(b, only_valid=True)
            if len(idx[0]) == 0:
                continue
            if step == 0 and name == "A":
                report["swap_test_max_float_diff"] = swap_and_head_tests(model, b)
                print("swap + head-average tests passed", report["swap_test_max_float_diff"], flush=True)
            block = pair_block(model, b, idx, need_vec=vec)
            label, _ = label_of(block, b, dense_positions(b))
            g = block["g"]
            counts["valid_molecules"] += int(b.valid_mol.sum())
            three, mid = block["spd"] == 3, (block["spd"] >= 4) & (block["spd"] <= 6)
            minor = torch.minimum(block["mn"], block["mf"]) >= 0.10
            counts["pairs_3"] += int(three.sum()); counts["pairs_4_6"] += int(mid.sum())
            counts["elig_3"] += int((three & block["elig"]).sum()); counts["elig_4_6"] += int((mid & block["elig"]).sum())
            counts["contested_3"] += int((three & block["elig"] & minor).sum())
            counts["contested_4_6"] += int((mid & block["elig"] & minor).sum())
            keep = block["elig"]
            if vec:
                keep = keep & (torch.rand(len(keep), device=keep.device, generator=gen) < args.vec_subsample)
            store["mol"].append(torch.as_tensor(brows, device=g.device)[g[keep]].int().cpu().numpy())
            store["label"].append(label[keep].byte().cpu().numpy())
            for k in FLOAT_KEYS:
                store[k].append(block[k][keep].float().cpu().numpy())
            for k in INT_KEYS:
                store[k].append(block[k][keep].short().cpu().numpy())
            if vec:
                for k in ("vec_s", "vec_d"):
                    store[k].append(block[k][keep].half().cpu().numpy())
            watchdog()
            if step % 100 == 0:
                print(f"{name} batch {step + 1}/{len(batches)} {time.time() - t0:.0f}s eligible so far "
                      f"{sum(len(x) for x in store['mol'])} vram_peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
    arrays = {k: np.concatenate(v) for k, v in store.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"pairs_{name}{'_vec' if vec else ''}{'_smoke' if n else ''}.npz", **arrays)
    report[f"counts_{name}"] = counts
    report[f"seconds_{name}"] = time.time() - t0
    print(f"front {name} done: {len(arrays['mol'])} eligible pairs, counts {counts}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--rows-limit", type=int, default=0, help="smoke: first N rows of each evaluation half")
    parser.add_argument("--halves", default="AB")
    parser.add_argument("--vec-subsample", type=float, default=0.0, help="post-hoc supplementary: keep this random fraction of eligible pairs with 32-channel vectors")
    args = parser.parse_args()
    rt.configure_precision("fp32")
    torch.cuda.set_per_process_memory_fraction(min(0.95, 7.0e9 / torch.cuda.get_device_properties(0).total_memory))
    t0 = time.time()
    shards = rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train")
    print(f"train cohort rows {train.num_rows}, alignment {train.alignment}, {time.time() - t0:.0f}s", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, fronts={k: v[1] for k, v in HALVES.items()},
                  rows_limit=args.rows_limit)
    for name in args.halves:
        run_half(name, args, train, report)
    report["seconds_total"] = time.time() - t0
    report["vram_peak_gb"] = torch.cuda.max_memory_reserved() / 1e9
    (args.out / f"extract_meta{'_vec' if args.vec_subsample else ''}{'_smoke' if args.rows_limit else ''}.json").write_text(json.dumps(report, indent=1))
    print("DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
