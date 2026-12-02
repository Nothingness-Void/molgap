import argparse
from dataclasses import dataclass
from hashlib import sha256 as sha256_digest
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

# The Kaggle entry is a single script assembled from model.py and this runner.
if "SSWL" not in globals():
    from model import ARMS, ATOM_SIZES, WIDTH, SSWL


SEED = 42
BATCH = 128
PASSES = 60
EMA = 0.999
LR = 0.001
TRAIN_MANIFEST = "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
DEV_MANIFEST = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
TRAIN_SLUG = "pcqm4mv2-ogb-fixed-100k-v1"
DEV_SLUG = "pcqm4mv2-ogb-fixed-500k-scnet-v1"
TRAIN_SHARDS = ((0, 0, "8cc4c6373c22c8f72ac302f514bb657c5b40a9a1c620c6228b760380ebec705e"),
                (1, 50000, "c8cb535c1da6e0f3f851aee530c7903ba6dae9e0856b0bcb695564103b8bd8bd"))
DEV_SHARDS = ((10, 500000, "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"),)


class PackedState:
    """State-only stand-in for the pinned packed PyG shard serialization."""


SHARD_GLOBALS = [(PackedState, name) for name in (
    "molgap.pcqm_wedge.WedgeData", "torch_geometric.data.storage.GlobalStorage",
    "torch_geometric.data.data.DataEdgeAttr", "torch_geometric.data.data.DataTensorAttr")]


def sha256(path):
    digest = sha256_digest()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kaggle_mount(slug):
    root = Path("/kaggle/input")
    choices = [path for path in (root / "datasets" / "kaseichou" / slug, root / slug)
               if (path / "manifest.json").is_file()]
    if len(choices) != 1:
        raise RuntimeError(f"Expected one Kaggle2 mount for {slug}, got {choices}")
    return choices[0]


@dataclass
class Bucket:
    atom: torch.Tensor
    bond: torch.Tensor
    distance: torch.Tensor
    valid: torch.Tensor
    target: torch.Tensor
    row: torch.Tensor

    def inputs(self, index):
        return self.atom[index], self.bond[index], self.distance[index], self.valid[index]

    def memory_bytes(self):
        return sum(value.nbytes for value in vars(self).values())


def pack_shard(path, start, limit):
    with torch.serialization.safe_globals(SHARD_GLOBALS):
        graph, slices = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    data = graph._store._mapping
    source = data["source_idx"].numpy()
    if not np.array_equal(source, np.arange(start, start + 50000)) or source[-1] >= 550000:
        raise ValueError(f"Source row contract violated: {path}")
    x = data["x"].numpy()
    edge_index = data["edge_index"].numpy()
    edge_attr = data["edge_attr"].numpy()
    targets = data["y"].numpy()
    x_offsets = slices["x"].numpy()
    edge_offsets = slices["edge_index"].numpy()
    sizes = np.diff(x_offsets)[:limit]
    if not np.isfinite(targets[:limit]).all() or np.any(sizes < 1):
        raise ValueError(f"Invalid graph sizes or gap targets: {path}")

    # Four-node size buckets keep activation and resident data costs bounded.
    bucket_sizes = (sizes + 3) // 4 * 4
    for width in np.unique(bucket_sizes):
        rows = np.flatnonzero(bucket_sizes == width)
        for selected in np.array_split(rows, (len(rows) + 4095) // 4096):
            valid = np.arange(width)[None, :] < sizes[selected, None]
            owner, node = np.nonzero(valid)
            raw_atom = x[x_offsets[selected[owner]] + node]
            if (raw_atom < 0).any() or (raw_atom >= ATOM_SIZES).any():
                raise ValueError(f"Invalid OGB atom feature: {path}")
            atom = np.zeros((*valid.shape, len(ATOM_SIZES)), dtype=np.uint8)
            atom[owner, node] = raw_atom

            edge_counts = edge_offsets[selected + 1] - edge_offsets[selected]
            owner = np.repeat(np.arange(len(selected)), edge_counts)
            relative = np.arange(len(owner)) - np.repeat(np.cumsum(edge_counts) - edge_counts,
                                                         edge_counts)
            edge_rows = edge_offsets[selected[owner]] + relative
            u, v = edge_index[:, edge_rows]
            edge = edge_attr[edge_rows]
            if ((u == v).any() or (edge < 0).any() or (edge >= (5, 6, 2)).any()
                    or (edge_index[:, edge_rows] < 0).any()
                    or (edge_index[:, edge_rows] >= sizes[selected[owner]]).any()):
                raise ValueError(f"Invalid OGB bond: {path}")
            bond = np.zeros((len(selected), width, width), dtype=np.uint8)
            bond[owner, u, v] = 1 + edge @ np.array([12, 2, 1])
            if not np.array_equal(bond, bond.transpose(0, 2, 1)):
                raise ValueError(f"Asymmetric chemical bonds: {path}")

            distance = np.where(bond, 1, 100).astype(np.uint8)
            diagonal = np.arange(width)
            distance[:, diagonal, diagonal] = 0
            for pivot in range(width):
                np.minimum(distance, distance[:, :, pivot, None] + distance[:, None, pivot, :],
                           out=distance)
            distance = np.where(distance == 100, 9, np.minimum(distance, 8)).astype(np.uint8)
            yield width, (atom, bond, distance, valid, targets[selected], source[selected])


def load_role(root, expected_sha, shards, limit):
    manifest_path = root / "manifest.json"
    if sha256(manifest_path) != expected_sha:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_path}")
    by_name = {entry["file"]: entry for entry in json.loads(manifest_path.read_text())["geometry_shards"]}
    chunks = {}
    for shard, start, digest in shards:
        name = f"train/train_shard_{shard:04d}.pt"
        entry = by_name[name]
        role = "development" if start >= 500000 else "train"
        if (entry["role"], entry["source_idx_min"], entry["source_idx_max"], entry["sha256"]) != (
                role, start, start + 49999, digest):
            raise ValueError(f"Unexpected manifest entry: {name}")
        path = root / name
        if sha256(path) != digest:
            raise ValueError(f"Shard SHA-256 mismatch: {path}")
        for width, arrays in pack_shard(path, start, limit):
            chunks.setdefault(width, []).append(arrays)
    role_start = shards[0][1]
    buckets = []
    for width in sorted(chunks):
        arrays = [np.concatenate(parts) for parts in zip(*chunks[width])]
        # In smoke mode this also maps sampled prefixes from each shard to contiguous output rows.
        arrays[-1] = ((arrays[-1] - role_start) // 50000) * limit + arrays[-1] % 50000
        buckets.append(Bucket(*(torch.as_tensor(arr, device="cuda") for arr in arrays)))
    return buckets


def batches(buckets, rng=None):
    indices = []
    for bucket in buckets:
        n = bucket.target.numel()
        order = (torch.randperm(n, device="cuda") if rng is not None
                 else torch.arange(n, device="cuda"))
        indices.extend((bucket, index) for index in order.split(BATCH))
    if rng is not None:
        rng.shuffle(indices)
    return indices


def atomic(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        write(stream)
    temporary.replace(path)


def train_arm(arm, train, dev, output, passes, smoke, resume):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = SSWL(arm).cuda()
    ema = SSWL(arm).cuda().eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    # Both arms consume identical random numbers for batch ordering.
    torch.manual_seed(SEED + 1)
    params = list(model.parameters())
    ema_params = list(ema.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    train_rows = sum(b.target.numel() for b in train)
    dev_rows = sum(b.target.numel() for b in dev)
    center = sum(b.target.sum() for b in train) / train_rows
    updates = sum(math.ceil(len(b.target) / BATCH) for b in train)
    evaluation = batches(dev)
    last = output / "last_checkpoint.pt"
    output.mkdir(parents=True, exist_ok=resume)
    previous = 0
    best = float("inf")
    records = []
    if resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (state["arm"], state["passes"], state["rows"]) != (arm, passes, (train_rows, dev_rows)):
            raise ValueError(f"Checkpoint contract mismatch at {last}")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rng.bit_generator.state = state["batch_rng"]
        previous, records, best = state["pass"], state["records"], state["best"]
        best_checkpoint, best_predictions = state["best_checkpoint"], state["best_predictions"]
        best_pass, dev_mae = best_checkpoint["pass"], records[-1]["dev_mae_eV"]
        atomic(output / "best_model.pt", lambda f: torch.save(best_checkpoint, f))
        atomic(output / "dev_preds_best.npy", lambda f: np.save(f, best_predictions.numpy()))
    for epoch in range(previous + 1, passes + 1):
        started = time.perf_counter()
        train_abs = torch.zeros((), device="cuda")
        for step, (bucket, index) in enumerate(batches(train, rng), 1):
            update = (epoch - 1) * updates + step
            multiplier = (update / updates if epoch == 1 else
                          (1 + math.cos(math.pi * (update - updates) / ((PASSES - 1) * updates))) / 2)
            optimizer.param_groups[0]["lr"] = LR * multiplier
            optimizer.zero_grad(set_to_none=True)
            errors = (model(*bucket.inputs(index)) + center - bucket.target[index]).abs()
            errors.mean().backward()
            if smoke:
                norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params]))
                if not norm.isfinite().item():
                    raise FloatingPointError(f"{arm}: non-finite gradient at update {update}")
            optimizer.step()
            with torch.no_grad():
                train_abs.add_(errors.detach().sum())
                torch._foreach_lerp_(ema_params, params, 1 - EMA)

        if smoke:
            torch.cuda.synchronize()
            elapsed_train = time.perf_counter() - started
        with torch.inference_mode():
            predictions = torch.empty(dev_rows, device="cuda")
            dev_abs = torch.zeros((), device="cuda")
            for bucket, index in evaluation:
                prediction = ema(*bucket.inputs(index)) + center
                predictions[bucket.row[index]] = prediction
                dev_abs.add_((prediction - bucket.target[index]).abs().sum())
            train_mae, dev_mae = (train_abs / train_rows).item(), (dev_abs / dev_rows).item()
        elapsed = time.perf_counter() - started
        if not math.isfinite(train_mae) or not math.isfinite(dev_mae):
            raise FloatingPointError(f"{arm}: non-finite MAE at pass {epoch}")
        record = {"pass": epoch, "elapsed_s": elapsed, "train_mae_eV": train_mae,
                  "dev_mae_eV": dev_mae, "best_dev_mae_eV": min(best, dev_mae)}
        if smoke:
            record["train_rows_per_s"] = train_rows / elapsed_train
            record["dev_rows_per_s"] = dev_rows / (elapsed - elapsed_train)
        records.append(record)
        if dev_mae < best or epoch == passes:
            checkpoint = {"arm": arm, "width": WIDTH, "pass": epoch, "target_center_eV": center.cpu(),
                          "model_state_dict": {key: value.cpu() for key, value in ema.state_dict().items()}}
            pred = predictions.cpu().numpy()
            if dev_mae < best:
                best, best_pass = dev_mae, epoch
                best_checkpoint, best_predictions = checkpoint, predictions.cpu()
                atomic(output / "best_model.pt", lambda f: torch.save(best_checkpoint, f))
                atomic(output / "dev_preds_best.npy", lambda f: np.save(f, best_predictions.numpy()))
            if epoch == passes:
                atomic(output / "final_ema.pt", lambda f: torch.save(checkpoint, f))
                atomic(output / f"dev_preds_pass{passes}.npy", lambda f: np.save(f, pred))
        log = "".join(json.dumps(item) + "\n" for item in records)
        atomic(output / "train_log.jsonl", lambda f: f.write(log.encode()))
        state = {"arm": arm, "pass": epoch, "passes": passes, "rows": (train_rows, dev_rows),
                 "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                 "cuda_rng": torch.cuda.get_rng_state(), "batch_rng": rng.bit_generator.state,
                 "records": records, "best": best, "best_checkpoint": best_checkpoint,
                 "best_predictions": best_predictions}
        atomic(last, lambda f: torch.save(state, f))
        print(json.dumps({"arm": arm, **record}), flush=True)

    if smoke and records[-1]["train_mae_eV"] >= records[0]["train_mae_eV"]:
        raise RuntimeError(f"{arm}: smoke training MAE did not decrease")
    summary = {"arm": arm, "seed": SEED, "parameters": sum(p.numel() for p in params),
               "passes": passes, "train_rows": train_rows, "dev_rows": dev_rows,
               "best_pass": best_pass, "best_dev_mae_eV": best, "final_dev_mae_eV": dev_mae}
    atomic(output / "summary.json", lambda f: f.write(json.dumps(summary, indent=2).encode()))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--dev-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from the same output directory")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    started = time.perf_counter()
    train = load_role(args.train_root or kaggle_mount(TRAIN_SLUG), TRAIN_MANIFEST, TRAIN_SHARDS,
                      4096 if args.smoke else 50000)
    dev = load_role(args.dev_root or kaggle_mount(DEV_SLUG), DEV_MANIFEST, DEV_SHARDS,
                    4096 if args.smoke else 50000)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "load_elapsed_s": time.perf_counter() - started,
                      "resident_bytes": sum(b.memory_bytes() for b in train + dev)}), flush=True)
    for arm in ARMS:
        train_arm(arm, train, dev, args.output / arm, passes=2 if args.smoke else PASSES,
                  smoke=args.smoke, resume=args.resume)


if __name__ == "__main__":
    main()
