"""Seconds per step of the control front and F_tri on size-stratified train batches, and peak VRAM on the batch with most pairs.

  python bench_tri.py [--samples 60]    (GPU through local_sched.py; trains nothing that is kept; train rows only)
Front step = forward + backward + AdamW of stage1_train's loss. C1 adds a frozen-front forward (no grad, dropout on) per step.
Extrapolated pass seconds = mean step seconds of the strata x number of batches (1954 at 500K, batch 256).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import tri_chain

chain = tri_chain.owner(tri_chain.POLAR, "polar_chain")
chain.patch(None)
import engine  # noqa: E402
import tri_model  # noqa: E402
from models import molecule_mean_ce  # noqa: E402
from sidecar import Cohort, pair_index, sidecar_shards, to_device, to_device_pure2d, true_bins  # noqa: E402


def step(model, optimizer, cpu):
    batch = to_device(cpu)
    optimizer.zero_grad(set_to_none=True)
    _, pair = model(batch)
    g, i, j = pair_index(batch)
    _, bins = true_bins(batch, g, i, j)
    loss, _ = molecule_mean_ce(model.logits(pair, g, i, j), bins, g, batch.num_graphs)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def timed(fn, batches, repeat=1):
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeat):
        for cpu in batches:
            fn(cpu)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / (repeat * len(batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--rows", type=int, default=None, help="cut the train cohort (default: all 500,000 rows)")
    parser.add_argument("--every", type=int, default=tri_model.CONFIG["every"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tri_model.CONFIG["every"] = args.every
    paths = engine.LOCAL
    shards = sidecar_shards(paths["sidecar_dir"], paths["train_manifest"], paths["dev_manifest"], paths["dev_dir"])
    train = Cohort(paths["fixed"], shards, "train", rows=args.rows)
    batches = train.batches(256, 42)
    pick = np.unique(np.linspace(0, len(batches) - 1, args.samples).astype(int))
    sample = [batches[k][0] for k in pick]
    cost = lambda cpu: cpu.execution_layout["batch_size"] * cpu.execution_layout["max_nodes"] ** 2  # noqa: E731
    widest = max((b[0] for b in batches), key=cost)  # most pair entries: the VRAM-heaviest batch
    result = dict(n_batches=len(batches), sampled=len(sample), peak_batch=dict(graphs=widest.execution_layout["batch_size"],
                  nodes=int(widest.execution_layout["max_nodes"])), max_nodes_any_batch=max(b[0].execution_layout["max_nodes"] for b in batches))
    for name, make in (("control", lambda: tri_model._STOCK("m1")), ("F_tri", lambda: tri_model.TGTNetTri("m1"))):
        model = make().cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
        for cpu in sample[:3] + [widest]:
            step(model, optimizer, cpu)  # warm-up, includes the widest batch once
        torch.cuda.reset_peak_memory_stats()
        step(model, optimizer, widest)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9
        train_step = timed(lambda c: step(model, optimizer, c), sample)
        frozen = make().cuda().train().requires_grad_(False)

        @torch.no_grad()
        def frozen_forward(cpu):
            frozen(to_device_pure2d(cpu))

        forward = timed(frozen_forward, sample)
        result[name] = dict(params=sum(p.numel() for p in model.parameters()), step_s=train_step,
                            pass_s_est=train_step * len(batches), frozen_forward_s=forward,
                            frozen_forward_pass_s_est=forward * len(batches), peak_batch_vram_gb=peak, reserved_gb_after=torch.cuda.memory_reserved() / 1e9)
        del model, optimizer, frozen
        torch.cuda.empty_cache()
    result["front_ratio"] = result["F_tri"]["step_s"] / result["control"]["step_s"]
    result["c1_added_s_per_pass"] = result["F_tri"]["frozen_forward_pass_s_est"] - result["control"]["frozen_forward_pass_s_est"]
    print("BENCH " + json.dumps(result, indent=1), flush=True)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
