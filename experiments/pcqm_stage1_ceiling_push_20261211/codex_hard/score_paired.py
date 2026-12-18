import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from c1_paired import METHOD, X, arms, configure_device, guard, load_front, parameter_count, rt, torch
from eval_gates import paired_bootstrap
from sidecar import (Batch, FIXED_SHA, PackedGraphDataset, packed_indices, prepare_layout, read_json,
                     sha256_file, to_device_pure2d)

DEV = np.arange(500_000, 550_000)
SOUP_MEV = 90.3268920469284
MIN_GAIN_MEV = 0.5


class DevGraphs:
    def __init__(self, fixed):
        manifest = fixed / "manifest.json"
        if sha256_file(manifest) != FIXED_SHA:
            raise ValueError("Fixed 500K manifest differs")
        item, = (s for s in read_json(manifest)["geometry_shards"] if s["role"] == "development")
        path = fixed / item["file"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Development shard digest differs: {path}")
        packed = PackedGraphDataset(path, mmap=True).topology_only()
        data = packed._data
        if not np.array_equal(data.source_idx.view(-1).numpy(), DEV):
            raise ValueError("Expected development rows [500000, 550000) in source order")
        self.num_rows = len(DEV)
        self.labels = data.y.reshape(-1).float().numpy()
        self.xptr, self.eptr = (packed.slices[k].numpy() for k in ("x", "edge_index"))
        self.x, self.edge, self.bond = (a.numpy().astype(np.int32) for a in (data.x, data.edge_index, data.edge_attr))

    def sizes(self):
        return np.diff(self.xptr)

    def make_batch(self, rows):
        xi, ptr = packed_indices(self.xptr, rows)
        ei, eptr = packed_indices(self.eptr, rows)
        edges = self.edge[:, ei] + np.repeat(ptr[:-1], np.diff(eptr))
        t = torch.from_numpy
        return prepare_layout(Batch(x=t(self.x[xi]), edge_index=t(edges), edge_attr=t(self.bond[ei]),
                                    ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr)))))


@torch.no_grad()
def predict(dev, front, back, norm):
    mean, std = norm
    pred = np.full(dev.num_rows, np.nan)
    for step, (cpu, rows) in enumerate(rt.Batches(dev, 256)):
        batch = to_device_pure2d(cpu)
        indices = X.pair_index(batch, only_valid=False)
        probs = arms.coarse(front(batch, *indices)[0].softmax(-1))
        delta = back.dist_in(probs, batch.execution_layout["mask"], indices)
        gap = back(batch, delta=delta)[0].float().cpu().numpy()
        pred[rows] = gap * std + mean
        if step % 10 == 0:
            guard()
    guard()
    if not np.isfinite(pred).all():
        raise ValueError("Incomplete or non-finite dev predictions")
    return pred


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--fine-ckpt", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--soup-errors", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, default=Path(rt.engine.LOCAL["fixed"]))
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rt.resolve_bundle(args)
    configure_device()

    ref = np.load(args.soup_errors, allow_pickle=False)
    if ref.shape != DEV.shape or not np.all(ref >= 0) or not np.isclose(
            ref.mean() * 1000, SOUP_MEV, rtol=0, atol=1e-4):
        raise ValueError("Expected c1fine_soup.npy in eV on all 50,000 development rows")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["identity"]
    task = cfg["task"]
    if (saved["weights"], saved["passes"], cfg["passes"], cfg["train_rows"], cfg["method"],
            task["arm"], task["data"]["fixed"]) != ("ema", 20, 20, 500_000, METHOD, X.ARMS[0], FIXED_SHA):
        raise ValueError("Expected the complete paired C1 final EMA")
    front = load_front(args.fine_ckpt)
    if X.weight_hash(front) != task["m1_sha256"]:
        raise ValueError("Seed 42 front does not match training")
    back = X.TGTNet("m2").cuda()
    back.dist_in = X.ExpectedRBFDistanceInput.from_pretrained(back.dist_in)
    back.load_state_dict(saved["model"], strict=True)
    back.eval()
    total = parameter_count(front, back)
    if total != task["parameters"]:
        raise ValueError("Parameter count differs from training")
    guard()

    dev = DevGraphs(args.fixed)
    pred = predict(dev, front, back, task["norm"])
    error = np.abs(pred - dev.labels)
    paired = paired_bootstrap(error, ref, draws=10_000, seed=0)
    guard()
    mae = float(error.mean() * 1000)
    delta = (error - ref) * 1000
    passed = mae < 90.3 and delta.mean() <= -MIN_GAIN_MEV and paired["ci95"][1] < 0
    blocks = [dict(start=int(DEV[i]), mae_meV=float(error[i:i + 10000].mean() * 1000),
                   delta_meV=float(delta[i:i + 10000].mean())) for i in range(0, len(DEV), 10000)]
    result = dict(k=1, rows=len(DEV), parameters=total, dev_gap_mae_meV=mae,
                  soup_meV=float(ref.mean() * 1000), delta_meV=float(delta.mean()),
                  ci95_meV=paired["ci95"], draws=paired["draws"], blocks=blocks,
                  front_sha256=task["m1_sha256"], checkpoint_sha256=sha256_file(args.checkpoint),
                  verdict="PASS" if passed else "KILL")
    report = json.dumps(result, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, source_idx=DEV, truth_eV=dev.labels, prediction_eV=pred,
                            abs_error_eV=error, soup_abs_error_eV=ref, delta_meV=delta, metadata=report)
    print(report, flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
