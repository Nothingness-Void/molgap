"""Full-capacity pure-2D Independent PPGN and its matched separable control."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


ARMS = ("ppgn_matmul_fullcap", "separable_rowcol_fullcap")
SEED, BATCH, PASSES, WIDTH, DEPTH = 42, 128, 60, 160, 6
MIX_WIDTH, DIAGONAL_HIDDEN = 64, 1024
WARMUP, DROP_PATH = 4, 0.10
ATOMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
TRAIN_PIN = "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
DEV_PIN = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
TRAIN_DATA = "pcqm4mv2-ogb-fixed-100k-v1"
DEV_DATA = "pcqm4mv2-ogb-fixed-500k-scnet-v1"
KAGGLE_INPUT = Path("/kaggle/input/datasets/nothingnessvoid")


class PairBlock(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.operands = nn.Linear(WIDTH, 2 * MIX_WIDTH)
        self.project = nn.Linear(MIX_WIDTH, WIDTH)
        self.node_update = nn.Sequential(nn.Linear(WIDTH, DIAGONAL_HIDDEN), nn.ReLU(),
                                         nn.Linear(DIAGONAL_HIDDEN, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x, mask, inv_n):
        normalized = self.norm(x)
        left, right = (self.operands(normalized).relu() * mask).chunk(2, dim=-1)
        if self.arm == ARMS[0]:
            mixed = torch.einsum("bcij,bcjk->bcik", left.movedim(-1, 1),
                                 right.movedim(-1, 1)).movedim(1, -1) * inv_n
        else:
            mixed = (left.sum(2, keepdim=True) * inv_n) * (right.sum(1, keepdim=True) * inv_n)
        update = self.project(mixed.contiguous())
        diagonal = normalized.diagonal(dim1=1, dim2=2).transpose(1, 2)
        update.diagonal(dim1=1, dim2=2).transpose(1, 2).add_(self.node_update(diagonal))
        if self.training:
            keep = torch.rand((len(x), 1, 1, 1), device=x.device) >= DROP_PATH
            update = update * (keep / (1 - DROP_PATH))
        return x + update * mask


class PPGN(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.atom = nn.Embedding(sum(ATOMS), WIDTH)
        self.register_buffer("atom_offsets", torch.tensor(np.cumsum((0, *ATOMS[:-1]))))
        self.bond = nn.Embedding(61, WIDTH, padding_idx=0)
        self.distance = nn.Embedding(10, WIDTH)
        self.indicator = nn.Parameter(torch.zeros(WIDTH))
        self.blocks = nn.ModuleList(PairBlock(arm) for _ in range(DEPTH))
        self.readout = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))

    def forward(self, atoms, pairs, valid):
        n = atoms.shape[1]
        diagonal = torch.eye(n, device=atoms.device, dtype=torch.bool)[None, :, :, None]
        mask = (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        count = valid.sum(1).to(torch.float32)
        inv_n = count.reciprocal()[:, None, None, None]
        atom = self.atom(atoms.long() + self.atom_offsets).sum(-2)
        off = self.bond(pairs[..., 1].int()) + self.distance(pairs[..., 0].int()) + self.indicator
        x = torch.where(diagonal, atom[:, :, None, :], off) * mask
        for block in self.blocks:
            x = block(x, mask, inv_n)
        diagonal_sum = x.diagonal(dim1=1, dim2=2).sum(-1)
        off_sum = (x * ~diagonal).sum((1, 2))
        off_count = (count * (count - 1)).clamp_min(1)
        pooled = torch.cat((diagonal_sum / count[:, None], off_sum / off_count[:, None]), dim=-1)
        return self.readout(pooled).squeeze(-1)


class PackedGraph:
    """State holder for the pinned legacy graph pickle's topology tensors."""


def load_shard(path):
    # Map the pinned format's PyG metadata to inert state holders.
    names = ("molgap.pcqm_wedge.WedgeData", "torch_geometric.data.data.DataEdgeAttr",
             "torch_geometric.data.data.DataTensorAttr", "torch_geometric.data.storage.GlobalStorage")
    with torch.serialization.safe_globals([(PackedGraph, name) for name in names]):
        graph, slices = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return graph._store._mapping, slices


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_role(root, role, pin, first, stop, device):
    manifest = root / "manifest.json"
    if digest(manifest) != pin:
        raise ValueError(f"Unexpected {role} manifest at {manifest}")
    records = json.loads(manifest.read_text(encoding="utf-8"))["geometry_shards"]
    records = sorted((r for r in records if r["role"] == role), key=lambda r: r["source_idx_min"])
    if [(r["source_idx_min"], r["source_idx_max"]) for r in records] != [
        (start, start + 49_999) for start in range(first, stop, 50_000)
    ] or stop > 550_000:
        raise ValueError(f"Unexpected shard inventory for {role}")
    buckets = {}
    for record in records:
        start = record["source_idx_min"]
        path = root / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Unexpected shard hash at {path}")
        graph, slices = load_shard(path)
        ids = graph["source_idx"].numpy()
        if not np.array_equal(ids, np.arange(start, start + 50_000)) or (ids >= 550_000).any():
            raise ValueError(f"Unexpected source indices in {path}")
        rows = np.arange(len(ids))
        atom_ptr = slices["x"].numpy()
        edge_ptr = slices["edge_attr"].numpy()
        size = np.diff(atom_ptr)[rows]
        if (size <= 0).any():
            raise ValueError(f"Empty graph in {path}")
        category = (size + 3) // 4 * 4
        for n in np.unique(category):
            members = rows[category == n]
            for chunk in np.array_split(members, math.ceil(len(members) / 2048)):
                part = pack(graph, atom_ptr, edge_ptr, chunk, int(n), device)
                buckets.setdefault(int(n), []).append(part)
        del graph, slices
    # Each bucket stores dense compact categorical tensors on the GPU. FP32
    # activations are created for only the selected batch.
    return [tuple(torch.cat(col) for col in zip(*parts)) for _, parts in sorted(buckets.items())]


def pack(graph, atom_ptr, edge_ptr, rows, n, device):
    sizes = np.diff(atom_ptr)[rows]
    slots = np.arange(n)[None, :]
    valid = slots < sizes[:, None]
    atom_ids = atom_ptr[rows, None] + np.where(valid, slots, 0)
    atoms = graph["x"].numpy()[atom_ids].astype(np.uint8)
    atoms[~valid] = 0
    edge_counts = np.diff(edge_ptr)[rows]
    batch = np.repeat(np.arange(len(rows)), edge_counts)
    edge_ids = (np.repeat(edge_ptr[rows], edge_counts) +
                np.arange(len(batch)) - np.repeat(np.cumsum(edge_counts) - edge_counts, edge_counts))
    a, b = graph["edge_index"].numpy()[:, edge_ids]
    bond = np.zeros((len(rows), n, n), dtype=np.uint8)
    edge = graph["edge_attr"].numpy()[edge_ids]
    bond[batch, a, b] = 1 + (edge[:, 0] * 6 + edge[:, 1]) * 2 + edge[:, 2]
    bond = torch.as_tensor(bond, device=device)
    valid = torch.as_tensor(valid, device=device)
    distance = torch.where(bond != 0, 1, 127).to(torch.uint8)
    diagonal = torch.arange(n, device=device)
    distance[:, diagonal, diagonal] = 0
    for k in range(n):
        torch.minimum(distance, distance[:, :, k:k+1] + distance[:, k:k+1, :], out=distance)
    distance = torch.where(distance == 127, 9, distance.clamp_max(8))
    pairs = torch.stack((distance, bond), dim=-1)
    pairs *= (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
    return (torch.from_numpy(sizes), torch.as_tensor(atoms, device=device), pairs, valid,
            graph["y"][rows].to(device), graph["source_idx"][rows].to(device))


def batches(buckets, device, seed=None):
    rng = np.random.default_rng(seed)
    schedule = []
    for bucket, (sizes, *_) in enumerate(buckets):
        order = rng.permutation(len(sizes)) if seed is not None else np.arange(len(sizes))
        for ids in np.array_split(order, math.ceil(len(order) / BATCH)):
            schedule.append((bucket, ids, int(sizes[ids].max())))
    if seed is not None:
        rng.shuffle(schedule)
    for bucket, ids, n in schedule:
        _, atoms, pairs, valid, y, source = buckets[bucket]
        ids = torch.as_tensor(ids, device=device)
        yield (atoms[ids, :n], pairs[ids, :n, :n], valid[ids, :n]), y[ids], source[ids]


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
    tmp.replace(path)


def save_json(path, value):
    atomic(path, lambda stream: stream.write((json.dumps(value, indent=2) + "\n").encode()))


def publish(directory, state):
    for name, key in (("best_model.pt", "best"), ("final_ema.pt", "final")):
        if key in state:
            atomic(directory / name, lambda stream: torch.save(state[key], stream))
    for name, key in (("dev_preds_best.npy", "best_preds"), ("dev_preds_pass60.npy", "final_preds")):
        if key in state:
            atomic(directory / name, lambda stream: np.save(stream, state[key].cpu().numpy()))
    atomic(directory / "train_log.jsonl", lambda stream: stream.write(
        "".join(json.dumps(row) + "\n" for row in state["log"]).encode()))


@torch.inference_mode()
def evaluate(model, dev, device):
    preds, labels, indices = [], [], []
    for inputs, y, idx in batches(dev, device):
        preds.append(model(*inputs))
        labels.append(y)
        indices.append(idx)
    ids = torch.cat(indices)
    order = ids.argsort()
    pred = torch.cat(preds)[order]
    mae = (pred - torch.cat(labels)[order]).abs().mean().item()
    return mae, pred


def train_arm(model, train, dev, directory, device, passes, smoke, resume):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pt"
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.05, fused=True)
    source_order = torch.cat([bucket[-1] for bucket in dev]).sort().values.cpu().numpy()
    atomic(directory / "dev_source_idx.npy", lambda stream: np.save(stream, source_order))
    state = {"log": [], "best_mae": math.inf, "params": sum(p.numel() for p in model.parameters()),
             "passes": passes, "arm": directory.name}
    if checkpoint.exists():
        if not resume:
            raise FileExistsError(checkpoint)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if (state["passes"], state["arm"]) != (passes, directory.name):
            raise ValueError("Checkpoint arm or pass horizon differs")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        publish(directory, state)
    steps = sum(math.ceil(len(bucket[0]) / BATCH) for bucket in train)
    train_rows = sum(len(bucket[0]) for bucket in train)
    dev_rows = len(source_order)
    elapsed = state["log"][-1]["elapsed_s"] if state["log"] else 0.0
    origin = time.perf_counter() - elapsed
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(state["log"]), passes):
        torch.manual_seed(SEED + epoch)
        error = torch.zeros((), device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for step, (inputs, target, _) in enumerate(batches(train, device, SEED + epoch)):
            update = epoch * steps + step + 1
            if epoch < WARMUP:
                ratio = update / (WARMUP * steps)
            else:
                progress = (update - WARMUP * steps) / ((PASSES - WARMUP) * steps)
                ratio = (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = 0.002 * ratio
            optimizer.zero_grad(set_to_none=True)
            residual = (model(*inputs) - target).abs()
            loss = residual.mean()
            loss.backward()
            if smoke:
                grads = torch._foreach_norm([p.grad for p in model.parameters()], float("inf"))
                finite &= torch.stack(grads).isfinite().all()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.001)
                error += residual.detach().sum()
        dev_mae, predictions = evaluate(ema, dev, device)
        train_mae = error.item() / train_rows
        if not (math.isfinite(train_mae) and math.isfinite(dev_mae) and finite.item()):
            raise FloatingPointError(f"Nonfinite training, gradients or development at pass {epoch + 1}")
        if dev_mae < state["best_mae"]:
            state.update(best_mae=dev_mae, best_pass=epoch + 1,
                         best=copy.deepcopy(ema.state_dict()), best_preds=predictions)
        if epoch + 1 == PASSES:
            state.update(final=ema.state_dict(), final_preds=predictions)
        atomic(directory / f"dev_preds_pass{epoch + 1:02d}.npy",
               lambda stream: np.save(stream, predictions.cpu().numpy()))
        seconds = time.perf_counter() - origin - elapsed
        elapsed += seconds
        row = dict(pass_index=epoch + 1, elapsed_s=elapsed, pass_wall_s=seconds,
                   train_mae_eV=train_mae, dev_mae_eV=dev_mae, best_dev_mae_eV=state["best_mae"])
        state["log"].append(row)
        state.update(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict())
        atomic(checkpoint, lambda stream: torch.save(state, stream))
        publish(directory, state)
        print(json.dumps(dict(arm=directory.name, **row)), flush=True)
    summary = dict(arm=directory.name, params=state["params"], passes=passes, train_rows=train_rows,
                   dev_rows=dev_rows, best_pass=state["best_pass"], best_dev_mae_eV=state["best_mae"],
                   last_pass=state["log"][-1], log=state["log"], device=torch.cuda.get_device_name(),
                   gpu_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                   gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    save_json(directory / "summary.json", summary)
    return summary


@torch.inference_mode()
def invariance(device):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    n = 17
    valid = (torch.arange(n)[None, :] < torch.tensor([1, 8, 17])[:, None]).to(device)
    atoms = torch.stack([torch.randint(limit, (3, n), generator=gen) for limit in ATOMS], -1).to(device)
    pairs = torch.stack([torch.randint(limit, (3, n, n), generator=gen) for limit in (10, 61)], -1).to(device)
    atoms *= valid[..., None]
    pairs *= (valid[:, :, None] & valid[:, None, :])[..., None]
    baseline = (atoms, pairs, valid)
    results = {}
    for arm in ARMS:
        model = PPGN(arm).to(device).eval()
        expected = model(*baseline)
        permutation_diffs, padding_diffs = [], []
        for extra in (1, 6, 17):
            padded = (nn.functional.pad(atoms, (0, 0, 0, extra)),
                      nn.functional.pad(pairs, (0, 0, 0, extra, 0, extra)),
                      nn.functional.pad(valid, (0, extra)))
            padding_diffs.append((expected - model(*padded)).abs().max())
            for a, p, v in (baseline, padded):
                order = torch.stack([torch.randperm(a.shape[1], generator=gen) for _ in a]).to(device)
                batch = torch.arange(len(a), device=device)[:, None]
                result = model(a[batch, order], p[batch[:, :, None], order[:, :, None], order[:, None, :]],
                               v[batch, order])
                permutation_diffs.append((expected - result).abs().max())
        perm_diff = torch.stack(permutation_diffs).max().item()
        pad_diff = torch.stack(padding_diffs).max().item()
        if not (perm_diff < 1e-5 and pad_diff < 1e-5):
            raise AssertionError((arm, perm_diff, pad_diff))
        results[arm] = dict(permutation_max_abs_diff=perm_diff, padding_max_abs_diff=pad_diff)
    return results


def mount(slug):
    paths = (KAGGLE_INPUT / slug, Path("/kaggle/input") / slug)
    matches = [p for p in paths if (p / "manifest.json").is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one Kaggle mount for {slug}: {paths}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--dev-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/independent_ppgn"))
    parser.add_argument("--verify", action="store_true", help="Run the CUDA invariance check only")
    parser.add_argument("--smoke", action="store_true", help="Two local CUDA passes with gradient checks")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.verify:
        print(json.dumps(invariance(device), indent=2))
        return

    started = time.perf_counter()
    train = load_role(args.train_root or mount(TRAIN_DATA), "train", TRAIN_PIN, 0, 100_000, device)
    dev = load_role(args.dev_root or mount(DEV_DATA), "development", DEV_PIN, 500_000, 550_000, device)
    print(json.dumps(dict(event="data_ready", seconds=time.perf_counter() - started,
                          gpu_resident_mib=torch.cuda.memory_allocated() / 2**20)), flush=True)
    torch.manual_seed(SEED)
    initial = PPGN(ARMS[0]).state_dict()
    summaries = []
    for arm in ARMS:
        model = PPGN(arm).to(device)
        model.load_state_dict(initial)
        summary = train_arm(model, train, dev, args.output / arm, device,
                            2 if args.smoke else PASSES, args.smoke, args.resume)
        if args.smoke and not summary["log"][-1]["train_mae_eV"] < summary["log"][0]["train_mae_eV"]:
            raise AssertionError(f"{arm} smoke did not reduce training MAE")
        summaries.append(summary)
    candidate, control = summaries
    if args.smoke:
        print(json.dumps(dict(event="smoke_complete", arms=summaries)), flush=True)
    else:
        cutoff = min(a["last_pass"]["elapsed_s"] for a in summaries)
        matched = [next((row for row in reversed(a["log"]) if row["elapsed_s"] <= cutoff), None)
                   for a in summaries]
        result = dict(pass60_delta_eV=candidate["last_pass"]["dev_mae_eV"] - control["last_pass"]["dev_mae_eV"],
                      walltime_cutoff_s=cutoff, walltime_matched_passes=matched,
                      walltime_delta_eV=matched[0]["dev_mae_eV"] - matched[1]["dev_mae_eV"] if all(matched) else None)
        save_json(args.output / "paired_summary.json", result)


if __name__ == "__main__":
    main()
