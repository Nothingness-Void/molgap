"""Hard-molecule backbone, 100K screen: train rows 0-99,999 (fixed 100K mount), development rows 500,000-549,999
(fixed 500K mount). Four runs on one T4x2 session: primitive and atom arms, each with an LR-hold branch from its
pass-40 snapshot. Adapted from experiments/pcqm_ppgn_sswl_500k_20261203/run.py (loader, resume, hold, dual-T4 launch).
Kaggle runs one script assembled by build.py (models.py + this file)."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

if "HardMolBackbone" not in globals():
    from models import ATOMS, HardMolBackbone

SEED, BATCH, WARMUP, EMA = 42, 128, 4, 0.999
PASSES = 60
TRAIN_SLUG, TRAIN_SHA = "pcqm4mv2-ogb-fixed-100k-v1", "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
DEV_SLUG, DEV_SHA = "pcqm4mv2-ogb-fixed-500k-scnet-v1", "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
DEV_START, DEV_ROWS = 500_000, 50_000  # rehearsal may move DEV_START to the 100K mount's own dev shard (--rehearsal-dev)
# arm -> (model arm, peak LR, hold-from arm). A "_hold" arm resumes its base arm's pass-2P/3 snapshot and keeps that
# pass's LR for the last third instead of annealing to zero.
RUN_ARMS = {
    "primitive": ("primitive", 0.001, None),
    "atom": ("atom", 0.001, None),
    "primitive_hold": ("primitive", 0.001, "primitive"),
    "atom_hold": ("atom", 0.001, "atom"),
}
KERNEL_GPUS = None  # build.py pins one arm chain per GPU: [["primitive", "primitive_hold"], ["atom", "atom_hold"]]


class PackedState:
    """State-only stand-in for the pinned packed PyG shard serialization."""


SHARD_GLOBALS = [(PackedState, name) for name in (
    "molgap.pcqm_wedge.WedgeData", "torch_geometric.data.storage.GlobalStorage",
    "torch_geometric.data.data.DataEdgeAttr", "torch_geometric.data.data.DataTensorAttr")]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mount(slug):
    root = Path("/kaggle/input")
    found = [p for p in (*root.glob(f"datasets/*/{slug}"), root / slug) if (p / "manifest.json").is_file()]
    if len(found) != 1:
        raise RuntimeError(f"Expected one mount for {slug}, got {found}")
    return found[0]


def pack_shard(path, start, limit, atom_sizes):
    with torch.serialization.safe_globals(SHARD_GLOBALS):
        graph, slices = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    data = graph._store._mapping
    source = data["source_idx"].numpy()
    if not np.array_equal(source, np.arange(start, start + 50000)):
        raise ValueError(f"Source row contract violated: {path}")
    x, edge_index, edge_attr = data["x"].numpy(), data["edge_index"].numpy(), data["edge_attr"].numpy()
    targets = data["y"].numpy()
    x_offsets, edge_offsets = slices["x"].numpy(), slices["edge_index"].numpy()
    sizes = np.diff(x_offsets)[:limit]
    if not np.isfinite(targets[:limit]).all() or np.any(sizes < 1):
        raise ValueError(f"Invalid graph sizes or gap targets: {path}")
    bucket_sizes = (sizes + 3) // 4 * 4  # four-node buckets bound padding and resident data
    for width in np.unique(bucket_sizes):
        rows = np.flatnonzero(bucket_sizes == width)
        for selected in np.array_split(rows, (len(rows) + 4095) // 4096):
            valid = np.arange(width)[None, :] < sizes[selected, None]
            owner, node = np.nonzero(valid)
            raw_atom = x[x_offsets[selected[owner]] + node]
            if (raw_atom < 0).any() or (raw_atom >= atom_sizes).any():
                raise ValueError(f"OGB atom feature outside the models' embedding range: {path}")
            atom = np.zeros((*valid.shape, len(atom_sizes)), dtype=np.uint8)
            atom[owner, node] = raw_atom
            counts = edge_offsets[selected + 1] - edge_offsets[selected]
            owner = np.repeat(np.arange(len(selected)), counts)
            rel = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
            edge_rows = edge_offsets[selected[owner]] + rel
            u, v = edge_index[:, edge_rows]
            edge = edge_attr[edge_rows]
            if ((u == v).any() or (edge < 0).any() or (edge >= (5, 6, 2)).any()
                    or (u < 0).any() or (v >= sizes[selected[owner]]).any()):
                raise ValueError(f"Invalid OGB bond: {path}")
            bond = np.zeros((len(selected), width, width), dtype=np.uint8)
            bond[owner, u, v] = 1 + edge @ np.array([12, 2, 1])
            if not np.array_equal(bond, bond.transpose(0, 2, 1)):
                raise ValueError(f"Asymmetric chemical bonds: {path}")
            distance = np.where(bond, 1, 100).astype(np.uint8)
            diag = np.arange(width)
            distance[:, diag, diag] = 0
            for pivot in range(width):
                np.minimum(distance, distance[:, :, pivot, None] + distance[:, None, pivot, :], out=distance)
            distance = np.where(distance == 100, 9, np.minimum(distance, 8)).astype(np.uint8)
            yield width, (atom, bond, distance, valid, targets[selected], source[selected])


def load_role(root, manifest, shard_ids, limit, atom_sizes, dev):
    entries = {e["file"]: e for e in manifest["geometry_shards"]}
    chunks = {}
    for shard in shard_ids:
        name = f"train/train_shard_{shard:04d}.pt"
        entry = entries[name]
        role = "development" if dev else "train"
        start = shard * 50000
        if (entry["role"], entry["source_idx_min"], entry["source_idx_max"]) != (role, start, start + 49999):
            raise ValueError(f"Unexpected manifest entry: {name}")
        if sha256(root / name) != entry["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch: {name}")
        for width, arrays in pack_shard(root / name, start, limit, atom_sizes):
            chunks.setdefault(width, []).append([torch.as_tensor(a, device="cuda") for a in arrays])
    return [[torch.cat(parts) for parts in zip(*chunks[w])] for w in sorted(chunks)]  # atom, bond, dist, valid, y, row


def batches(buckets, epoch=None):
    rng = np.random.default_rng(None if epoch is None else SEED + epoch)
    plan = []
    for b, bucket in enumerate(buckets):
        n = len(bucket[4])
        order = rng.permutation(n) if epoch is not None else np.arange(n)
        plan.extend((b, ids) for ids in np.array_split(order, math.ceil(n / BATCH)))
    if epoch is not None:
        rng.shuffle(plan)
    for b, ids in plan:
        atom, bond, dist, valid, y, row = buckets[b]
        i = torch.as_tensor(ids, device="cuda")
        yield (atom[i], bond[i], dist[i], valid[i]), y[i], row[i]


def lr_multiplier(update, steps, passes, hold):
    if update <= WARMUP * steps:
        return update / (WARMUP * steps)
    if hold:
        update = min(update, hold * steps)
    return (1 + math.cos(math.pi * (update - WARMUP * steps) / ((passes - WARMUP) * steps))) / 2


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
    tmp.replace(path)


def find_resume(name, roots):
    for root in roots:
        for pattern in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}"):
            for found in Path(root).glob(pattern):
                if (found / "checkpoint.pt").is_file():
                    return found
    return None


@torch.inference_mode()
def evaluate(model, dev, center):
    preds = torch.empty(sum(len(b[4]) for b in dev), device="cuda")
    for inputs, y, row in batches(dev):
        preds[row - DEV_START] = model(*inputs) + center
    return preds


def train_arm(name, train, dev, center, out, passes, roots, wall):
    kind, lr, base = RUN_ARMS[name]
    hold = passes * 2 // 3 if base else 0
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "PAUSED.json").unlink(missing_ok=True)
    checkpoint = directory / "checkpoint.pt"
    previous = find_resume(name, roots)
    if previous and not checkpoint.exists() and previous != directory:
        shutil.copytree(previous, directory, dirs_exist_ok=True)
    if (directory / "summary.json").exists():
        return json.loads((directory / "summary.json").read_text())
    torch.manual_seed(SEED)
    model = HardMolBackbone(kind).cuda()
    ema = HardMolBackbone(kind).cuda().eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    state = {"arm": name, "passes": passes, "log": []}
    source = checkpoint if checkpoint.exists() else (out / base / f"snapshot_pass{hold}.pt" if base else None)
    if source:
        state = torch.load(source, map_location="cuda", weights_only=True)
        if (state["passes"], state["center"]) != (passes, center.item()) or not (
                state["arm"] == name or source.name.startswith("snapshot")):
            raise ValueError(f"Checkpoint contract mismatch: {source}")
        state["arm"] = name
        for target, key in ((model, "model"), (ema, "ema"), (optimizer, "optimizer")):
            target.load_state_dict(state[key])
    state["center"] = center.item()
    params, ema_params = list(model.parameters()), list(ema.parameters())
    dev_y = torch.empty(sum(len(b[4]) for b in dev), device="cuda")
    for _, y, row in batches(dev):
        dev_y[row - DEV_START] = y
    steps = sum(math.ceil(len(b[4]) / BATCH) for b in train)
    train_rows = sum(len(b[4]) for b in train)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(state["log"]), passes):
        began = time.perf_counter()
        torch.manual_seed(SEED + epoch)
        total = torch.zeros((), device="cuda")
        for step, (inputs, y, _) in enumerate(batches(train, epoch), 1):
            optimizer.param_groups[0]["lr"] = lr * lr_multiplier(epoch * steps + step, steps, passes, hold)
            optimizer.zero_grad(set_to_none=True)
            residual = (model(*inputs) + center - y).abs()
            residual.mean().backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1 - EMA)
                total += residual.detach().sum()
        preds = evaluate(ema, dev, center)
        dev_mae, train_mae = (preds - dev_y).abs().mean().item(), total.item() / train_rows
        if not (math.isfinite(train_mae) and math.isfinite(dev_mae)):
            raise FloatingPointError(f"{name}: non-finite MAE at pass {epoch + 1}")
        np.save(directory / f"dev_preds_pass{epoch + 1:02d}.npy", preds.cpu().numpy())
        row = dict(pass_index=epoch + 1, pass_wall_s=time.perf_counter() - began, train_mae_eV=train_mae,
                   dev_mae_eV=dev_mae, lr_multiplier=lr_multiplier((epoch + 1) * steps, steps, passes, hold))
        state["log"].append(row)
        state.update(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict())
        atomic(checkpoint, lambda f: torch.save(state, f))
        if epoch + 1 == passes * 2 // 3 and any(v[2] == name for v in RUN_ARMS.values()):
            shutil.copyfile(checkpoint, directory / f"snapshot_pass{epoch + 1}.pt")
        atomic(directory / "train_log.jsonl", lambda f: f.write("".join(json.dumps(r) + "\n" for r in state["log"]).encode()))
        print(json.dumps({"arm": name, **row}), flush=True)
        if time.perf_counter() - wall[0] > wall[1] and epoch + 1 < passes:
            (directory / "PAUSED.json").write_text(json.dumps({"arm": name, "pass": epoch + 1}))
            raise SystemExit(0)
    summary = dict(arm=name, params=sum(p.numel() for p in params), passes=passes, train_rows=train_rows,
                   final_dev_mae_eV=state["log"][-1]["dev_mae_eV"], seconds=time.perf_counter() - started,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, device=torch.cuda.get_device_name())
    atomic(directory / "summary.json", lambda f: f.write(json.dumps(summary, indent=2).encode()))
    print(json.dumps(summary), flush=True)
    return summary


def probe(train, arms):
    """One fwd/bwd on the largest padded batch of every arm: peak GPU memory at the worst molecule size."""
    big = max(train, key=lambda b: b[0].shape[1])
    index = torch.arange(min(BATCH, len(big[4])), device="cuda")
    for name in arms:
        kind = RUN_ARMS[name][0]
        torch.cuda.reset_peak_memory_stats()
        model = HardMolBackbone(kind).cuda()
        (model(big[0][index], big[1][index], big[2][index], big[3][index]) - big[4][index]).abs().mean().backward()
        print(json.dumps(dict(probe=name, n=big[0].shape[1], batch=len(index),
                              peak_mib=torch.cuda.max_memory_allocated() / 2**20)), flush=True)
        del model


def launch(chains, args):
    """Kaggle T4x2 convention (as stage1b launch.py and gptrans run_candidates.py): this parent checks the two
    GPUs, starts one worker per GPU with CUDA_VISIBLE_DEVICES, and fails the pair if either worker fails."""
    if args.local_split:  # rehearsal only: every worker shares the single local GPU
        names = ["local"] * len(chains)
    else:
        names = [n.strip() for n in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()]
        if names != ["Tesla T4", "Tesla T4"] or len(chains) != 2:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs and two arm chains, observed {names}")
    print("GPU allocation:", names, dict(enumerate(chains)), flush=True)
    forwarded = [x for flag, v in (("--passes", args.passes), ("--data-root", args.data_root), ("--output", args.output),
                 ("--tiny", args.tiny), ("--wall-limit-s", args.wall_limit_s), ("--dev-root", args.dev_root)) if v is not None for x in (flag, str(v))]
    forwarded += ["--resume-from", *args.resume_from] + (["--rehearsal-dev"] if args.rehearsal_dev else [])
    workers = []
    try:
        for gpu, chain in enumerate(chains):
            env = os.environ | dict(CUDA_VISIBLE_DEVICES="0" if args.local_split else str(gpu), PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            workers.append(subprocess.Popen([sys.executable, "-u", __file__, *forwarded, "--arms", *chain], env=env))
        while True:
            codes = [w.poll() for w in workers]
            if any(c not in (None, 0) for c in codes):
                raise RuntimeError(f"Dual-T4 worker failure: {codes}")
            if all(c == 0 for c in codes):
                return
            time.sleep(2)
    finally:
        for w in workers:
            if w.poll() is None:
                w.terminate()
                w.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", help="Worker mode: train these arms in order on this process's GPU")
    parser.add_argument("--chains", help="Arm chains per GPU, ';' between GPUs and ',' between arms (default: the pinned kernel)")
    parser.add_argument("--local-split", action="store_true", help="Rehearsal: skip the two-T4 check, share one GPU")
    parser.add_argument("--passes", type=int, default=PASSES)
    parser.add_argument("--data-root", type=Path, help="100K mount (or the only mount with --rehearsal-dev)")
    parser.add_argument("--dev-root", type=Path, help="500K mount")
    parser.add_argument("--rehearsal-dev", action="store_true", help="Local rehearsal: dev rows from the 100K mount shard 2")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--resume-from", nargs="*", default=["/kaggle/input"])
    parser.add_argument("--tiny", type=int, help="Rehearsal view: first N rows of train shard 0 and of the dev shard")
    parser.add_argument("--probe", action="store_true", help="Load all rows, probe peak memory, stop")
    parser.add_argument("--wall-limit-s", type=float, default=9.5 * 3600, help="Stop cleanly after the pass that crosses this")
    args = parser.parse_args()
    chains = [c.split(",") for c in args.chains.split(";")] if args.chains else KERNEL_GPUS
    if args.arms is None and chains and not args.probe:
        return launch(chains, args)
    args.arms = args.arms or [a for c in (chains or [list(RUN_ARMS)]) for a in c]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)  # scatter/gather backward must not reorder float adds (resume equals uninterrupted)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    wall = (time.perf_counter(), args.wall_limit_s)
    global DEV_START
    if args.rehearsal_dev:  # local rehearsal only: the 100K mount's own dev shard (rows 100,000-149,999) stands in
        DEV_START = 100_000
        train_root = dev_root = args.data_root
    else:
        train_root, dev_root = args.data_root or mount(TRAIN_SLUG), args.dev_root or mount(DEV_SLUG)
    manifests = []
    for root, sha in ((train_root, TRAIN_SHA), (dev_root, DEV_SHA)):
        if sha256(root / "manifest.json") != sha and not args.rehearsal_dev:
            raise ValueError(f"Unexpected manifest: {root}")
        manifests.append(json.loads((root / "manifest.json").read_text()))
    sizes = np.array(ATOMS)
    limit = args.tiny or 50000
    train = load_role(train_root, manifests[0], [0] if args.tiny else [0, 1], limit, sizes, False)
    dev = load_role(dev_root, manifests[1], [2] if args.rehearsal_dev else [10], limit, sizes, True)
    center = sum(b[4].sum() for b in train) / sum(len(b[4]) for b in train)
    print(json.dumps(dict(event="data_ready", seconds=time.perf_counter() - wall[0], train=sum(len(b[4]) for b in train),
                          dev=sum(len(b[4]) for b in dev), resident_mib=sum(t.nbytes for b in train + dev for t in b) / 2**20,
                          center=center.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    order = torch.cat([b[5] for b in dev]).argsort()
    np.save(args.output / "dev_targets.npy", torch.cat([b[4] for b in dev])[order].cpu().numpy())
    np.save(args.output / "dev_source_idx.npy", torch.cat([b[5] for b in dev])[order].cpu().numpy())
    if args.probe:
        return probe(train, args.arms)
    for name in args.arms:
        torch.cuda.empty_cache()
        train_arm(name, train, dev, center, args.output, args.passes, args.resume_from, wall)


if __name__ == "__main__":
    main()
