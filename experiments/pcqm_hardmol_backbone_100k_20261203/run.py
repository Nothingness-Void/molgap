"""Hard-molecule backbone, 100K screen: train rows 0-99,999 (fixed 100K mount), development rows 500,000-549,999
(fixed 500K mount). Four runs on one T4x2 session: primitive and atom arms, each with an LR-hold branch from its
pass-40 snapshot. Adapted from experiments/pcqm_ppgn_sswl_500k_20261203/run.py (loader, resume, hold, dual-T4 launch).
Kaggle runs one script assembled by build.py (models.py + this file)."""
import argparse
from collections import Counter
from copy import copy
from functools import partial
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
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import ATOMS, DEPTH, HEADS, HEAD_DIM, WIDTH, Context, HardMolBackbone

SEED, BATCH, WARMUP, EMA = 42, 128, 4, 0.999
PASSES = 60
TRAIN_SLUG, TRAIN_SHA = "pcqm4mv2-ogb-fixed-100k-v1", "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
DEV_SLUG, DEV_SHA = "pcqm4mv2-ogb-fixed-500k-scnet-v1", "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
DEV_START, DEV_ROWS = 500_000, 50_000
# arm -> (model arm, peak LR, hold-from arm). A "_hold" arm resumes its base arm's pass-2P/3 snapshot and keeps that
# pass's LR for the last third instead of annealing to zero.
RUN_ARMS = {
    "primitive": ("primitive", 0.001, None),
    "atom": ("atom", 0.001, None),
    "primitive_hold": ("primitive", 0.001, "primitive"),
    "atom_hold": ("atom", 0.001, "atom"),
}
KERNEL_GPUS = None  # build.py pins one arm chain per GPU: [["primitive", "primitive_hold"], ["atom", "atom_hold"]]
KERNEL_RESUME_OF = None
KAGGLE_OWNER = "kaseichou"
GRAPH_SHAPES = {"primitive": 9, "atom": 8}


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


def mount(slug, *, root=Path("/kaggle/input")):
    for candidate in (root / "datasets" / KAGGLE_OWNER / slug, root / slug):
        if (candidate / "manifest.json").is_file():
            return candidate
    raise FileNotFoundError(f"Expected Kaggle dataset mount {KAGGLE_OWNER}/{slug} under {root}")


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
            edge_sizes = sizes[selected[owner]]
            if ((u == v).any() or (edge < 0).any() or (edge >= (5, 6, 2)).any()
                    or (u < 0).any() or (v < 0).any() or (u >= edge_sizes).any() or (v >= edge_sizes).any()):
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


def batch_plan(buckets, epoch):
    rng = np.random.default_rng(None if epoch is None else SEED + epoch)
    plan = []
    for b, bucket in enumerate(buckets):
        n = len(bucket[4])
        order = rng.permutation(n) if epoch is not None else np.arange(n)
        plan.extend((b, ids) for ids in np.array_split(order, math.ceil(n / BATCH)))
    if epoch is not None:
        rng.shuffle(plan)
    return plan


def batches(buckets, kind, epoch=None, upper_bonds=None):
    plan = batch_plan(buckets, epoch)
    if epoch is not None:
        indices, widths = [], []
        for b, ids in plan:
            if upper_bonds is None:
                indices.append(ids)
                continue
            # Keep the original (molecule, u, v) order and per-batch token width.
            mol, u, v = upper_bonds[b][ids].nonzero()
            counts = np.bincount(mol, minlength=len(ids))
            slot = np.arange(len(mol)) - (counts.cumsum() - counts)[mol]
            indices.append(np.concatenate((ids, mol, u, v, slot)))
            widths.append(max(int(counts.max()), 1))
        # One transfer per pass keeps the pageable host copies off the per-step CUDA stream.
        packed_batches = torch.as_tensor(np.concatenate(indices), device="cuda").split([len(i) for i in indices])
    for step, (b, ids) in enumerate(plan):
        atom, bond, dist, valid, y, row = buckets[b]
        edges = None
        if epoch is None:
            i = slice(ids[0], ids[-1] + 1)
        else:
            packed = packed_batches[step]
            i = packed[:len(ids)]
            if upper_bonds is not None:
                edges = (widths[step], packed[len(ids):].view(4, -1))
        inputs = atom[i], bond[i], dist[i], valid[i]
        yield inputs, Context(inputs[3], inputs[1], inputs[2], kind, edges), y[i], row[i] if epoch is None else None


def lr_multiplier(update, steps, passes, hold):
    if update <= WARMUP * steps:
        return update / (WARMUP * steps)
    if hold:
        update = min(update, hold * steps)
    return (1 + math.cos(math.pi * (update - WARMUP * steps) / ((passes - WARMUP) * steps))) / 2


def atomic(path, write):
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        write(stream)
    tmp.replace(path)


def find_resume(name, roots):
    found = [root / name for root in roots if (root / name / "checkpoint.pt").is_file()]
    if len(found) > 1:
        raise ValueError(f"Multiple checkpoints for {name}: {found}")
    return found[0] if found else None


@torch.inference_mode()
def evaluate(model, dev, center):
    preds = torch.empty(sum(len(y) for _, _, y, _ in dev), device="cuda")
    for inputs, ctx, _, row in dev:
        preds[row - DEV_START] = model(*inputs, context=ctx) + center
    return preds


def draw_drop_paths(draws):
    # Match the eager RNG calls, including each call's shape and Philox offset advance.
    for layer_draws in draws:
        for draw in layer_draws:
            torch.rand(draw.shape, out=draw)


class AtomStepGraph:
    def __init__(self, model, inputs, y, center, pool, stream):
        self.inputs = tuple(t.clone() for t in (*inputs, y))
        self.draws = torch.ones((DEPTH, 2, len(y), 1, 1), device=y.device)
        self.params = list(model.parameters())
        atoms, bond, distance, valid, target = self.inputs

        def forward_backward():
            for param in self.params:
                param.grad = None
            prediction = model(atoms, bond, distance, valid, draws=self.draws)
            residual = (prediction + center - target).abs()
            residual.mean().backward()
            return prediction.detach(), residual.detach()

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward_backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.prediction, self.residual = forward_backward()
        self.grads = tuple(p.grad for p in self.params)

    def __call__(self, inputs, y):
        torch._foreach_copy_(self.inputs, (*inputs, y))
        draw_drop_paths(self.draws)
        for param, grad in zip(self.params, self.grads):
            param.grad = grad
        self.graph.replay()
        return self.prediction, self.residual


class PrimitiveStepGraph:
    # The number of edges varies independently of the attention width. Capture the
    # dense attention/FFN while leaving the original edge GEMMs and scatter eager.
    fields = ("valid", "atom_dist", "token_valid", "bond_dist", "bond_side")

    def __init__(self, model, ctx, pool):
        self.context = copy(ctx)
        self.buffers = tuple(getattr(ctx, field).clone() for field in self.fields)
        for field, buffer in zip(self.fields, self.buffers):
            setattr(self.context, field, buffer)
        b, n, m = ctx.b, ctx.n, ctx.m
        self.draws = torch.ones((DEPTH, 2, b, 1, 1), device=ctx.valid.device)
        functions, examples, tail_params = [], [], []
        for layer, draws in zip(model.layers, self.draws):
            tail = partial(layer.attention_ffn, ctx=self.context, draws=draws)
            params = tuple(param for name, param in layer.named_parameters() if name.startswith(
                ("out.", "key.", "value.", "dist_bias.", "side_bias.", "ffn.", "sink", "env_mix.", "token_norm.")))
            functions.append(lambda h, q, a, c, *_, tail=tail: tail(h, q, a, c))
            examples.append(tuple(torch.zeros(shape, device=ctx.valid.device, requires_grad=True) for shape in (
                (b, n, WIDTH), (b, n, HEADS, HEAD_DIM), (b, m, WIDTH), (b, n, WIDTH))) + params)
            tail_params.append(params)
        graphs = torch.cuda.make_graphed_callables(tuple(functions), tuple(examples), num_warmup_iters=1, pool=pool)
        self.tails = tuple(partial(self.replay, graph, params) for graph, params in zip(graphs, tail_params))

    @staticmethod
    def replay(graph, params, h, q, bonds, groups):
        return graph(h, q, bonds, groups, *params)

    def prepare(self, ctx):
        torch._foreach_copy_(self.buffers, tuple(getattr(ctx, field) for field in self.fields))
        draw_drop_paths(self.draws)
        return self.tails


class TrainingStep:
    def __init__(self, model, center, train, upper_bonds, enabled):
        self.model, self.center = model, center
        self.graphs, self.shapes, self.hits = {}, set(), 0
        if enabled:
            counts = Counter()
            bond_counts = [b.sum(axis=(1, 2)) for b in upper_bonds] if upper_bonds is not None else None
            for i, ids in batch_plan(train, 0):
                m = 0 if bond_counts is None else max(int(bond_counts[i][ids].max()), 1)
                counts[len(ids), train[i][0].shape[1], m] += 1
            self.shapes = {shape for shape, count in counts.most_common(GRAPH_SHAPES[model.arm]) if count > 1}
            self.pool = torch.cuda.graph_pool_handle()
            if model.arm == "atom":
                self.stream = torch.cuda.Stream()

    def shape(self, ctx):
        return ctx.b, ctx.n, ctx.m if self.model.arm == "primitive" else 0

    def capture(self, train, upper_bonds):
        if not self.shapes:
            return
        # Record on fresh autograd leaves before an eager backward can bind them to the default stream.
        for inputs, ctx, y, _ in batches(train, self.model.arm, 0, upper_bonds):
            key = self.shape(ctx)
            if key in self.shapes and key not in self.graphs:
                self.graphs[key] = (PrimitiveStepGraph(self.model, ctx, self.pool) if self.model.arm == "primitive"
                                    else AtomStepGraph(self.model, inputs, y, self.center, self.pool, self.stream))
                if len(self.graphs) == len(self.shapes):
                    return
        raise RuntimeError(f"Missing training examples for CUDA graph shapes: {self.shapes - self.graphs.keys()}")

    def __call__(self, inputs, ctx, y):
        graph = self.graphs.get(self.shape(ctx))
        tails = None
        if graph is not None:
            self.hits += 1
            if self.model.arm == "atom":
                return graph(inputs, y)
            tails = graph.prepare(ctx)
        prediction = self.model(*inputs, context=ctx, tails=tails)
        residual = (prediction + self.center - y).abs()
        residual.mean().backward()
        return prediction.detach(), residual.detach()


def train_arm(name, train, dev, center, out, passes, roots, wall, cuda_graph=True):
    kind, lr, base = RUN_ARMS[name]
    hold = passes * 2 // 3 if base else 0
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.pt"
    previous = find_resume(name, roots)
    if previous and not checkpoint.exists() and previous != directory:
        shutil.copytree(previous, directory, dirs_exist_ok=True, ignore=shutil.ignore_patterns("checkpoint.pt", "*.tmp"))
        with (previous / checkpoint.name).open("rb") as staged:
            atomic(checkpoint, lambda f: shutil.copyfileobj(staged, f))
    (directory / "PAUSED.json").unlink(missing_ok=True)
    train_rows = sum(len(b[4]) for b in train)
    dev_rows = sum(len(b[4]) for b in dev)
    contract = dict(passes=passes, train_rows=train_rows, dev_rows=dev_rows, center=center.item())
    state = {"arm": name, "log": [], **contract}
    source = checkpoint if checkpoint.exists() else (out / base / f"snapshot_pass{hold}.pt" if base else None)
    if roots and source is None:
        raise FileNotFoundError(f"No checkpoint in the selected resume output for {name}")
    if source:
        state = torch.load(source, map_location="cuda", weights_only=True)
        expected_arm = name if source == checkpoint else base
        if (state["arm"] != expected_arm or any(state[key] != value for key, value in contract.items())
                or (source != checkpoint and len(state["log"]) != hold)):
            raise ValueError(f"Checkpoint contract mismatch: {source}")
        state["arm"] = name
    summary_path = directory / "summary.json"
    if summary_path.exists():
        if source != checkpoint or len(state["log"]) != passes:
            raise ValueError(f"Summary without a complete checkpoint: {summary_path}")
        return json.loads(summary_path.read_text())
    torch.manual_seed(SEED)
    model = HardMolBackbone(kind).cuda()
    ema = HardMolBackbone(kind).cuda().eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    if source:
        for target, key in ((model, "model"), (ema, "ema"), (optimizer, "optimizer")):
            target.load_state_dict(state[key])
    params, ema_params = list(model.parameters()), list(ema.parameters())
    upper_bonds = [np.triu(b[1].cpu().numpy() > 0, k=1) for b in train] if kind == "primitive" else None
    train_step = TrainingStep(model, center, train, upper_bonds, cuda_graph)
    dev_y = torch.empty(dev_rows, device="cuda")
    dev = list(batches(dev, kind))
    for _, _, y, row in dev:
        dev_y[row - DEV_START] = y
    steps = sum(math.ceil(len(b[4]) / BATCH) for b in train)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    first_epoch = len(state["log"])
    if first_epoch < passes:
        train_step.capture(train, upper_bonds)
    for epoch in range(first_epoch, passes):
        began = started if epoch == first_epoch else time.perf_counter()
        torch.manual_seed(SEED + epoch)
        total = torch.zeros((), device="cuda")
        for step, (inputs, ctx, y, _) in enumerate(batches(train, kind, epoch, upper_bonds), 1):
            optimizer.param_groups[0]["lr"] = lr * lr_multiplier(epoch * steps + step, steps, passes, hold)
            optimizer.zero_grad(set_to_none=True)
            _, residual = train_step(inputs, ctx, y)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 1 - EMA)
                total += residual.detach().sum()
        preds = evaluate(ema, dev, center)
        dev_mae, train_mae = (preds - dev_y).abs().mean().item(), total.item() / train_rows
        if not (math.isfinite(train_mae) and math.isfinite(dev_mae)):
            raise FloatingPointError(f"{name}: non-finite MAE at pass {epoch + 1}")
        atomic(directory / f"dev_preds_pass{epoch + 1:02d}.npy", lambda f: np.save(f, preds.cpu().numpy()))
        row = dict(pass_index=epoch + 1, pass_wall_s=time.perf_counter() - began, train_mae_eV=train_mae,
                   dev_mae_eV=dev_mae, lr_multiplier=lr_multiplier((epoch + 1) * steps, steps, passes, hold))
        state["log"].append(row)
        state.update(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict())
        if epoch + 1 == passes * 2 // 3 and any(v[2] == name for v in RUN_ARMS.values()):
            atomic(directory / f"snapshot_pass{epoch + 1}.pt", lambda f: torch.save(state, f))
        atomic(checkpoint, lambda f: torch.save(state, f))
        atomic(directory / "train_log.jsonl", lambda f: f.write("".join(json.dumps(r) + "\n" for r in state["log"]).encode()))
        print(json.dumps({"arm": name, **row}), flush=True)
        if time.perf_counter() - wall[0] > wall[1] and epoch + 1 < passes:
            (directory / "PAUSED.json").write_text(json.dumps({"arm": name, "pass": epoch + 1}))
            raise SystemExit(0)
    atomic(directory / "train_log.jsonl", lambda f: f.write("".join(json.dumps(r) + "\n" for r in state["log"]).encode()))
    summary = dict(arm=name, params=sum(p.numel() for p in params), passes=passes, train_rows=train_rows, steps_per_pass=steps,
                   cuda_graph_batches=train_step.hits, cuda_graph_shapes=len(train_step.graphs),
                   final_dev_mae_eV=state["log"][-1]["dev_mae_eV"], seconds=time.perf_counter() - started,
                   peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, device=torch.cuda.get_device_name())
    atomic(summary_path, lambda f: f.write(json.dumps(summary, indent=2).encode()))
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
        devices = ["0"] * len(chains)
    else:
        devices_and_names = [line.strip().split(", ", 1) for line in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).splitlines()]
        names = [name for _, name in devices_and_names]
        devices = [uuid for uuid, _ in devices_and_names]
        if names != ["Tesla T4", "Tesla T4"] or len(set(devices)) != 2 or len(chains) != 2:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs and two arm chains, observed {names}")
    print("GPU allocation:", names, dict(zip(devices if not args.local_split else range(len(chains)), chains)), flush=True)
    forwarded = [x for flag, v in (("--passes", args.passes), ("--data-root", args.data_root), ("--output", args.output),
                 ("--tiny", args.tiny), ("--wall-limit-s", args.wall_limit_s), ("--dev-root", args.dev_root)) if v is not None for x in (flag, str(v))]
    forwarded += ["--resume-from", *args.resume_from]
    if args.local_split:
        forwarded.append("--local-split")
    if args.no_cuda_graph:
        forwarded.append("--no-cuda-graph")
    workers = []
    try:
        for worker, (device, chain) in enumerate(zip(devices, chains)):
            env = os.environ | dict(CUDA_VISIBLE_DEVICES=device, PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            output_arg = ["--skip-dev-output"] if worker else []
            workers.append(subprocess.Popen([sys.executable, "-u", __file__, *forwarded, *output_arg, "--arms", *chain], env=env))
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
    parser.add_argument("--skip-dev-output", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--passes", type=int, default=PASSES)
    parser.add_argument("--data-root", type=Path, help="Fixed 100K training mount")
    parser.add_argument("--dev-root", type=Path, help="500K mount")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--resume-from", nargs="*", default=[], help="Exact prior output directories")
    parser.add_argument("--tiny", type=int, help="Rehearsal view: first N rows of train shard 0 and of the dev shard")
    parser.add_argument("--probe", action="store_true", help="Load all rows, probe peak memory, stop")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Use eager FP32 training for every batch")
    parser.add_argument("--wall-limit-s", type=float, default=9.5 * 3600, help="Stop cleanly after the pass that crosses this")
    args = parser.parse_args()
    if args.tiny is not None and not 1 <= args.tiny <= DEV_ROWS:
        parser.error(f"--tiny must be between 1 and {DEV_ROWS}")
    args.resume_from = [Path(root) for root in args.resume_from]
    chains = [c.split(",") for c in args.chains.split(";")] if args.chains else KERNEL_GPUS
    if args.arms is None and chains and not args.probe:
        return launch(chains, args)
    if KERNEL_GPUS and not args.local_split and (torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "Tesla T4"):
        raise RuntimeError("Each packaged worker must see exactly one Tesla T4")
    if KERNEL_RESUME_OF and not args.resume_from:
        owner, slug = KERNEL_RESUME_OF.split("/")
        root = Path("/kaggle/input")
        candidates = (root / "notebooks" / owner / slug, root / slug)
        args.resume_from = [candidate for candidate in candidates if (candidate / "dev_source_idx.npy").is_file()][:1]
        if not args.resume_from:
            raise FileNotFoundError(f"Expected resume output for {KERNEL_RESUME_OF} under {root}")
    args.arms = args.arms or [a for c in (chains or [list(RUN_ARMS)]) for a in c]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)  # scatter/gather backward must not reorder float adds (resume equals uninterrupted)
    # Every training input and scratch output is initialized before use. Skip debug fills on the graph path.
    torch.utils.deterministic.fill_uninitialized_memory = args.no_cuda_graph
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    wall = (time.perf_counter(), args.wall_limit_s)
    train_root, dev_root = args.data_root or mount(TRAIN_SLUG), args.dev_root or mount(DEV_SLUG)
    manifests = []
    for root, sha in ((train_root, TRAIN_SHA), (dev_root, DEV_SHA)):
        if sha256(root / "manifest.json") != sha:
            raise ValueError(f"Unexpected manifest: {root}")
        manifests.append(json.loads((root / "manifest.json").read_text()))
    sizes = np.array(ATOMS)
    limit = args.tiny or DEV_ROWS
    train = load_role(train_root, manifests[0], [0] if args.tiny else [0, 1], limit, sizes, False)
    dev = load_role(dev_root, manifests[1], [DEV_START // DEV_ROWS], limit, sizes, True)
    center = sum(b[4].sum() for b in train) / sum(len(b[4]) for b in train)
    print(json.dumps(dict(event="data_ready", seconds=time.perf_counter() - wall[0], train=sum(len(b[4]) for b in train),
                          dev=sum(len(b[4]) for b in dev), resident_mib=sum(t.nbytes for b in train + dev for t in b) / 2**20,
                          center=center.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.skip_dev_output:
        order = torch.cat([b[5] for b in dev]).argsort()
        atomic(args.output / "dev_targets.npy", lambda f: np.save(f, torch.cat([b[4] for b in dev])[order].cpu().numpy()))
        atomic(args.output / "dev_source_idx.npy", lambda f: np.save(f, torch.cat([b[5] for b in dev])[order].cpu().numpy()))
    if args.probe:
        return probe(train, args.arms)
    for name in args.arms:
        torch.cuda.empty_cache()
        train_arm(name, train, dev, center, args.output, args.passes, args.resume_from, wall, not args.no_cuda_graph)


if __name__ == "__main__":
    main()
