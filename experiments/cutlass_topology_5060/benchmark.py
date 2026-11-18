from __future__ import annotations

import argparse
from copy import copy
import importlib.util
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgap.family_training_data import DatasetSelection, load_training_data

SOURCE = "5a22dc684e49b05bb21043e2683b9254e471cc69"
MODEL_PATH = "src/molgap/cutlass_gt.py"
MANIFEST_SHA = "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
BATCH_SIZE = 128
BATCHES = 12
VARIANTS = {
    "reference": (),
    "shared_index": ("shared-index.patch",),
    "cached_topology": ("operator.patch",),
    "combined": ("operator.patch", "shared-index.patch"),
}


def load_model(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CutlassGT2026


def replay(model, batch):
    model.zero_grad(set_to_none=True)
    pred = model(batch)
    loss = F.l1_loss(pred.float(), batch.y.view(-1))
    loss.backward()
    return pred.detach(), loss.detach()


def snapshot(model, batch):
    outputs = replay(model, batch)
    return (*outputs, *(p.grad for p in model.parameters()))


def difference(left, right):
    pairs = tuple(zip(left, right, strict=True))
    return {
        "prediction_max_abs": (left[0] - right[0]).abs().max().item(),
        "loss_abs": (left[1] - right[1]).abs().item(),
        "gradient_max_abs": torch.stack([(a - b).abs().max() for a, b in pairs[2:]]).max().item(),
        "bitwise_equal": all(torch.equal(a, b) for a, b in pairs),
    }


def measure(model, batches):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in batches:
        replay(model, batch)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / len(batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(args.deterministic)
    started = time.perf_counter()
    source = subprocess.check_output(["git", "show", f"{SOURCE}:{MODEL_PATH}"])
    models = {}
    with tempfile.TemporaryDirectory() as temp:
        for name, patches in VARIANTS.items():
            root = Path(temp) / name
            model_path = root / MODEL_PATH
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(source)
            for patch_name in patches:
                patch = Path(__file__).resolve().with_name(patch_name)
                subprocess.run(["git", "apply", "-"], input=patch.read_text().encode(), cwd=root, check=True)
            models[name] = load_model(model_path, name)().cuda()
    reference = models["reference"]
    for name, model in models.items():
        if name != "reference":
            model.load_state_dict(reference.state_dict(), strict=True)
    data = load_training_data(args.data_root, DatasetSelection(
        "pcqm_fixed_100k_v1/manifest.json", MANIFEST_SHA, development=False))
    rows = torch.randperm(len(data.train), generator=torch.Generator().manual_seed(42))[:BATCHES * BATCH_SIZE]
    batches = [
        Batch.from_data_list([data.train[i] for i in chunk.tolist()]).to(
            "cuda", "x", "edge_index", "edge_attr", "batch", "y")
        for chunk in rows.split(BATCH_SIZE)
    ]
    for batch in batches:
        batch.y = (batch.y - data.target_mean_eV) / data.target_std_eV

    report = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "source_commit": SOURCE, "data_sha256": MANIFEST_SHA,
        "train_rows": len(rows), "batch_size": BATCH_SIZE, "deterministic": args.deterministic,
        "parameters": sum(p.numel() for p in reference.parameters()),
        "max_nodes_per_batch": [int(batch.ptr.diff().max()) for batch in batches],
    }
    print("Benchmarking FP32", flush=True)
    measure(reference, batches[:2])
    cached = [copy(batch) for batch in batches]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for batch in cached:
        models["cached_topology"].prepare_wire_topology(batch)
    torch.cuda.synchronize()
    prep_ms = (time.perf_counter() - start) * 1000
    paths = {
        name: (model, cached if "operator.patch" in VARIANTS[name] else batches)
        for name, model in models.items()
    }
    parity = []
    for idx, batch in enumerate(batches):
        first = snapshot(reference, batch)
        parity.append({
            name: difference(first, snapshot(model, inputs[idx]))
            for name, (model, inputs) in paths.items()
        })
        parity[-1]["uncached_fallback"] = difference(first, snapshot(models["combined"], batch))

    # Topology depends on padding size. Check whether graph-wise reuse survives
    # regrouping before assuming that the batch cache supports arbitrary shuffle.
    original_graphs = [g for batch in batches for g in batch.to_data_list()]
    regroup_rng = torch.Generator().manual_seed(17)
    permutation = torch.randperm(len(original_graphs), generator=regroup_rng)
    original_topology = list(t for batch in cached for t in batch.wire_topology[1].split(batch.ptr.diff().tolist()))
    reshuffle_max = 0.0
    for chunk in permutation.split(BATCH_SIZE):
        indices = chunk.tolist()
        graph_batch = Batch.from_data_list([original_graphs[i] for i in indices]).to(
            "cuda", "x", "edge_index", "edge_attr", "batch", "y")
        models["cached_topology"].prepare_wire_topology(graph_batch)
        actual = graph_batch.wire_topology[1]
        regrouped = torch.cat([original_topology[i] for i in indices])
        reshuffle_max = max(reshuffle_max, (actual - regrouped).abs().max().item())

    timings = {name: [] for name in paths}
    order = tuple(paths)
    for shift in range(len(order)):
        for name in order[shift:] + order[:shift]:
            timings[name].append(measure(*paths[name]))
    medians = {name: statistics.median(blocks) for name, blocks in timings.items()}
    delta = medians["reference"] - medians["cached_topology"]
    report.update({
        "precision": "fp32", "parity": parity, "timing_blocks_ms_per_batch": timings,
        "median_ms_per_batch": medians, "preparation_ms": prep_ms,
        "break_even_replays": prep_ms / BATCHES / delta if delta > 0 else None,
        "cache_bytes": sum(t.numel() * t.element_size() for b in cached for t in b.wire_topology[:-1]),
        "reshuffle_topology_max_abs": reshuffle_max,
        "elapsed_s": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    })
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(not p["bitwise_equal"] for row in parity for p in row.values()):
        raise SystemExit("Forward/backward missed the exact parity gate; inspect reference repeats.")


if __name__ == "__main__":
    main()
