"""SSWL capacity scale-up at 500K (two candidate arms, one per T4, no reference arm): train rows 0-499,999, development rows 500,000-549,999.

Same loader, recipe and batch order as experiments/pcqm_ppgn_sswl_500k_20261203/run.py (branch
codex/exp/ppgn-sswl-500k-20261203). Differences are listed in protocol.md ("Preregistered differences"):
whole-step CUDA graphs (bit-exact), batched evaluation, and an optional fp16 path that is off by default.
Kaggle runs one script assembled by build.py (models.py + this file)."""
import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

if "SSWL" not in globals():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import SSWL, SSWL_ATOMS, SSWL_CONFIGS

SEED, BATCH, WARMUP, EMA = 42, 128, 4, 0.999
EVAL_BATCH = 512
AMP = False  # default fp32 (the reference mode); build.py --fp16 pins True
PASSES = 60
MANIFEST_SHA = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
DATA_SLUG = "pcqm4mv2-ogb-fixed-500k-scnet-v1"
RESUME_SLUG = "molgap-sswl-scale-500k-resume-v1"
RESUME_MANIFEST_SHA = None  # build.py pins the verified resume payload
RESUME_PASSES = {"sswl_m": 33, "sswl_x": 22}
RESUME_EXTRA_FILES = ("dev_targets.npy", "dev_source_idx.npy")
DEV_START, DEV_ROWS = 500_000, 50_000
# run name -> (config, peak LR, hold-from run). One chain on one T4 is one arm; a "_hold" run is that arm's hold stage: it resumes its base arm's pass-2P/3 snapshot and keeps that
# pass's LR for the last third instead of annealing to zero. Recipe constants are those of the 500K SSWL arms.
ARMS = {
    "sswl_m": ("m", 0.001, None),
    "sswl_m_hold": ("m", 0.001, "sswl_m"),
    "sswl_x": ("x", 0.001, None),
    "sswl_x_hold": ("x", 0.001, "sswl_x"),
    # Only for the optional fp16 path (same-kernel control); the default kernel does not run them.
    "sswl_small": ("small", 0.001, None),
    "sswl_small_hold": ("small", 0.001, "sswl_small"),
}
KERNEL_GPUS = None  # build.py pins one chain per GPU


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


def mount(slug, manifest):
    root = Path("/kaggle/input")
    nested = root.glob(f"datasets/*/{slug}") if RESUME_MANIFEST_SHA is None else [root / "datasets" / "nvoid912" / slug]
    found = [p for p in (*nested, root / slug) if (p / manifest).is_file()]
    if len(found) != 1:
        raise RuntimeError(f"Expected one mount for {slug}, got {found}")
    return found[0]


def seed_resume(root, output, manifest_sha):
    manifest = root / "resume_manifest.json"
    if sha256(manifest) != manifest_sha:
        raise ValueError(f"Resume manifest SHA-256 mismatch: {manifest}")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    expected = set(RESUME_EXTRA_FILES)
    for name, completed in RESUME_PASSES.items():
        expected.update({f"{name}/checkpoint.pt", f"{name}/train_log.jsonl"})
        expected.update(f"{name}/dev_preds_pass{p:02d}.npy" for p in range(1, completed + 1))
    if files.keys() != expected:
        raise ValueError("Resume manifest does not cover exactly the pinned checkpoints and analysis files")
    for rel, digest in files.items():
        source = root / rel.replace("/", "__")
        if sha256(source) != digest:
            raise ValueError(f"Resume file SHA-256 mismatch: {source}")
        target = output / rel
        if target.exists() and sha256(target) != digest:
            raise ValueError(f"Resume would overwrite a different output: {target}")
    for rel in files:
        target = output / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_atomic(root / rel.replace("/", "__"), target)
    print(json.dumps(dict(event="resume_verified", completed_passes=RESUME_PASSES,
                          files=len(files), manifest_sha256=manifest_sha)), flush=True)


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
            distance = np.where(bond, np.uint8(1), np.uint8(100))
            diag = np.arange(width)
            distance[:, diag, diag] = 0
            for pivot in range(width):
                np.minimum(distance, distance[:, :, pivot, None] + distance[:, None, pivot, :], out=distance)
            distance = np.where(distance == 100, np.uint8(9), np.minimum(distance, np.uint8(8)))
            yield width, (atom, bond, distance, valid, targets[selected], source[selected])
            del atom, bond, distance, valid


def load_role(root, manifest, shard_ids, limit, atom_sizes):
    entries = {e["file"]: e for e in manifest["geometry_shards"]}
    chunks = {}
    for shard in shard_ids:
        name = f"train/train_shard_{shard:04d}.pt"
        entry = entries[name]
        role = "development" if shard == 10 else "train"
        start = shard * 50000
        if (entry["role"], entry["source_idx_min"], entry["source_idx_max"]) != (role, start, start + 49999):
            raise ValueError(f"Unexpected manifest entry: {name}")
        if sha256(root / name) != entry["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch: {name}")
        for width, arrays in pack_shard(root / name, start, limit, atom_sizes):
            chunks.setdefault(width, []).append([torch.as_tensor(a, device="cuda") for a in arrays])
            del arrays
    return [[torch.cat(parts) for parts in zip(*chunks[w])] for w in sorted(chunks)]  # atom, bond, dist, valid, y, row


def plan_of(buckets, batch, epoch=None):
    """[(bucket, row ids)] in training order. epoch=None: sequential (evaluation)."""
    rng = np.random.default_rng(None if epoch is None else SEED + epoch)
    plan = []
    for b, bucket in enumerate(buckets):
        n = len(bucket[4])
        order = rng.permutation(n) if epoch is not None else np.arange(n)
        plan.extend((b, ids) for ids in np.array_split(order, math.ceil(n / batch)))
    if epoch is not None:
        rng.shuffle(plan)
    return plan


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


def copy_atomic(source, target):
    with source.open("rb") as stream:
        atomic(target, lambda f: shutil.copyfileobj(stream, f))


def host_telemetry(output):
    if sys.platform == "linux":
        values = {}
        for path, fields in (("/proc/self/status", {"VmRSS": "rss_kib", "VmHWM": "peak_rss_kib"}),
                             ("/proc/meminfo", {"MemAvailable": "host_mem_available_kib"})):
            for line in Path(path).read_text().splitlines():
                key, _, value = line.partition(":")
                if key in fields:
                    values[fields[key]] = int(value.split()[0])
        cgroup = Path("/sys/fs/cgroup")
        for filename, field in (("memory.current", "cgroup_mem_bytes"), ("memory.max", "cgroup_limit_bytes"),
                                ("memory/memory.usage_in_bytes", "cgroup_mem_bytes"),
                                ("memory/memory.limit_in_bytes", "cgroup_limit_bytes"),
                                ("memory/memory.failcnt", "cgroup_memory_failcnt")):
            path = cgroup / filename
            if path.is_file():
                value = path.read_text().strip()
                values[field] = None if value == "max" else int(value)
        events = cgroup / "memory.events"
        if events.is_file():
            values["cgroup_memory_events"] = {k: int(v) for k, v in
                                              (line.split() for line in events.read_text().splitlines())}
    else:  # Windows rehearsal: working set and peak working set
        import psutil

        memory = psutil.Process().memory_info()
        values = dict(rss_kib=memory.rss // 1024, peak_rss_kib=memory.peak_wset // 1024,
                      host_mem_available_kib=psutil.virtual_memory().available // 1024)
    return dict(**values, working_free_gb=shutil.disk_usage(output).free / 1e9)


def telemetry(output):
    return dict(**host_telemetry(output), gpu_allocated_mib=torch.cuda.memory_allocated() / 2**20,
                gpu_reserved_mib=torch.cuda.memory_reserved() / 2**20)


def write_status(path, report):
    atomic(path, lambda f: f.write(json.dumps(report).encode()))


def write_log(directory, rows):
    atomic(directory / "train_log.jsonl", lambda f: f.write("".join(json.dumps(r) + "\n" for r in rows).encode()))


def find_resume(name, roots):
    for root in roots:
        for pattern in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}"):
            for found in Path(root).glob(pattern):
                if (found / "checkpoint.pt").is_file():
                    return found
    return None


@torch.inference_mode()
def evaluate(model, dev, center, amp):
    preds = torch.empty(sum(len(b[4]) for b in dev), device="cuda")
    for b, ids in plan_of(dev, EVAL_BATCH):
        atom, bond, dist, valid, y, row = dev[b]
        i = torch.as_tensor(ids, device="cuda")
        with torch.autocast("cuda", torch.float16, enabled=amp):
            out = model(atom[i], bond[i], dist[i], valid[i])
        preds[row[i] - DEV_START] = out.float() + center
    return preds


class Stepper:
    """One whole training step (gather, forward, backward, optimizer, EMA, train-loss sum) per CUDA graph, one graph per
    (padded size, batch size) shape; all graphs share one memory pool. The step's maths is that of the 500K SSWL
    arms: L1 loss on centered targets, AdamW wd 0.05, EMA 0.999. fp16 mode adds autocast, a device-side dynamic loss
    scaler and a device-side skip of non-finite steps (no host sync)."""

    def __init__(self, model, ema, optimizer, train, center, amp, graph=True):
        self.model, self.ema, self.opt, self.train, self.center, self.amp, self.use_graph = model, ema, optimizer, train, center, amp, graph
        self.params, self.ema_params = list(model.parameters()), list(ema.parameters())
        self.total = torch.zeros((), device="cuda")
        self.skips = torch.zeros((), device="cuda")
        self.scale = torch.full((), 2.0 ** 12, device="cuda")
        self.tracker = torch.zeros((), dtype=torch.int32, device="cuda")
        self.found = torch.zeros((), device="cuda")
        self.graphs, self.idx = {}, {}
        self.pool = torch.cuda.graph_pool_handle() if graph else None

    def _forward_backward(self, b, idx):
        """Graph part: zero the persistent gradient buffers, gather, forward, backward, loss sum. Same kernels as eager."""
        atom, bond, dist, valid, y, _ = self.train[b]
        torch._foreach_zero_([p.grad for p in self.params])
        with torch.autocast("cuda", torch.float16, enabled=self.amp):
            out = self.model(atom[idx], bond[idx], dist[idx], valid[idx])
        residual = (out.float() + self.center - y[idx]).abs()
        loss = residual.mean()
        (loss * self.scale if self.amp else loss).backward()
        self.total += residual.detach().sum()

    def _update(self):
        """Eager part (a few fused launches): optional unscale/skip, AdamW, EMA. Not captured, so AdamW is the
        reference non-capturable fused kernel and the step is numerically the same as the 500K SSWL arms."""
        if self.amp:
            self.found.zero_()
            torch._amp_foreach_non_finite_check_and_unscale_([p.grad for p in self.params], self.found,
                                                             self.scale.reciprocal())
            self.opt.found_inf = self.found
        self.opt.step()
        if self.amp:
            self.skips += self.found
            torch._amp_update_scale_(self.scale, self.tracker, self.found, 2.0, 0.5, 2000)
        with torch.no_grad():
            torch._foreach_lerp_(self.ema_params, self.params, 1 - EMA)

    def prepare(self, shapes):
        """Warm up and capture every (bucket, batch size) shape, then put all state back exactly as it was."""
        for p in self.params:
            p.grad = torch.zeros_like(p)
        snap = [t.detach().clone() for t in self.params + self.ema_params]
        opt_snap = None if not self.opt.state else {id(p): {k: v.clone() for k, v in self.opt.state[p].items()} for p in self.params}
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for b, size in shapes:
                idx = torch.arange(size, device="cuda")
                self.idx[b, size] = idx
                for _ in range(2):  # warm-up: allocator, cuBLAS, optimizer state
                    self._forward_backward(b, idx)
                    self._update()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if self.use_graph:
            for b, size in shapes:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool):
                    self._forward_backward(b, self.idx[b, size])
                self.graphs[b, size] = graph
        with torch.no_grad():
            for t, s in zip(self.params + self.ema_params, snap):
                t.copy_(s)
            for p in self.params:
                for k, v in self.opt.state[p].items():
                    v.copy_(opt_snap[id(p)][k]) if opt_snap else v.zero_()
        self.total.zero_(), self.skips.zero_(), self.tracker.zero_(), self.scale.fill_(2.0 ** 12)
        torch.cuda.synchronize()

    def run_pass(self, epoch, steps, passes, hold, peak):
        plan = plan_of(self.train, BATCH, epoch)
        ids = torch.as_tensor(np.concatenate([i for _, i in plan]), device="cuda")
        self.total.zero_()
        self.model.train()
        offset = 0
        for step, (b, rows) in enumerate(plan, 1):
            size = len(rows)
            self.opt.param_groups[0]["lr"] = peak * lr_multiplier(epoch * steps + step, steps, passes, hold)
            idx = self.idx[b, size]
            idx.copy_(ids[offset:offset + size])
            offset += size
            if self.use_graph:
                self.graphs[b, size].replay()
            else:
                self._forward_backward(b, idx)
            self._update()
        return self.total


def train_arm(name, train, dev, center, out, passes, roots, wall, amp, graph, status=None):
    config, lr, base = ARMS[name]
    hold = passes * 2 // 3 if base else 0
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "PAUSED.json").unlink(missing_ok=True)
    checkpoint = directory / "checkpoint.pt"
    if not checkpoint.exists():
        if RESUME_MANIFEST_SHA is not None and name in RESUME_PASSES:
            raise FileNotFoundError(f"Missing verified resume checkpoint: {checkpoint}")
        previous = find_resume(name, roots)
        if previous and previous != directory:
            shutil.copytree(previous, directory, dirs_exist_ok=True)
    if (directory / "summary.json").exists():
        return json.loads((directory / "summary.json").read_text())
    torch.manual_seed(SEED)
    model = SSWL("dual", config).cuda()
    ema = SSWL("dual", config).cuda().eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    state = {"arm": name, "passes": passes, "log": []}
    fork_pass = passes * 2 // 3
    snapshot = directory / f"snapshot_pass{fork_pass}.pt"
    forks = any(v[2] == name for v in ARMS.values())
    source = checkpoint if checkpoint.exists() else (out / base / f"snapshot_pass{hold}.pt" if base else None)
    if source:
        state = torch.load(source, map_location="cuda", weights_only=True)
        completed = len(state["log"])
        if ((state["passes"], state["center"], state["arm"]) != (passes, center.item(), name if source == checkpoint else base)
                or [r["pass_index"] for r in state["log"]] != list(range(1, completed + 1))
                or not (1 <= completed <= passes) or (source != checkpoint and completed != hold)):
            raise ValueError(f"Checkpoint contract mismatch: {source}")
        state["arm"] = name
        for target, key in ((model, "model"), (ema, "ema"), (optimizer, "optimizer")):
            target.load_state_dict(state.pop(key))
        if forks and completed == fork_pass and not snapshot.is_file():
            copy_atomic(checkpoint, snapshot)  # recover an interruption between checkpoint and fork copy
        if forks and completed > fork_pass and not snapshot.is_file():
            raise FileNotFoundError(f"Missing hold-stage snapshot: {snapshot}")
        if source == checkpoint:
            write_log(directory, state["log"])  # the atomic checkpoint owns the committed pass index
    state["center"] = center.item()
    params = list(model.parameters())
    dev_y = torch.empty(sum(len(b[4]) for b in dev), device="cuda")
    for b in dev:
        dev_y[b[5] - DEV_START] = b[4]
    plan0 = plan_of(train, BATCH)
    steps, train_rows = len(plan0), sum(len(b[4]) for b in train)
    stepper = Stepper(model, ema, optimizer, train, center, amp, graph)
    stepper.prepare(sorted({(b, len(i)) for b, i in plan0}))
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(state["log"]), passes):
        began = time.perf_counter()
        torch.manual_seed(SEED + epoch + int(os.environ.get("SSWL_DROP_OFFSET", "0")))  # offset only for the noise yardstick
        total = stepper.run_pass(epoch, steps, passes, hold, lr)
        preds = evaluate(ema, dev, center, amp)
        dev_mae, train_mae = (preds - dev_y).abs().mean().item(), total.item() / train_rows
        if not (math.isfinite(train_mae) and math.isfinite(dev_mae)):
            raise FloatingPointError(f"{name}: non-finite MAE at pass {epoch + 1}")
        atomic(directory / f"dev_preds_pass{epoch + 1:02d}.npy", lambda f: np.save(f, preds.cpu().numpy()))
        del preds
        row = dict(pass_index=epoch + 1, pass_wall_s=time.perf_counter() - began, train_mae_eV=train_mae,
                   dev_mae_eV=dev_mae, lr_multiplier=lr_multiplier((epoch + 1) * steps, steps, passes, hold),
                   skipped_steps=int(stepper.skips.item()), loss_scale=stepper.scale.item() if amp else None,
                   **telemetry(out))
        state["log"].append(row)
        atomic(checkpoint, lambda f: torch.save(dict(**state, model=model.state_dict(), ema=ema.state_dict(),
                                                     optimizer=optimizer.state_dict()), f))
        if forks and epoch + 1 == fork_pass:
            copy_atomic(checkpoint, snapshot)
        gc.collect()
        write_log(directory, state["log"])
        if status:
            write_status(status, dict(event="pass_committed", arm=name, pass_index=epoch + 1, **telemetry(out)))
        print(json.dumps({"arm": name, **row}), flush=True)
        if time.perf_counter() - wall[0] > wall[1] and epoch + 1 < passes:
            (directory / "PAUSED.json").write_text(json.dumps({"arm": name, "pass": epoch + 1}))
            raise SystemExit(0)
    summary = dict(arm=name, config=config, params=sum(p.numel() for p in params), passes=passes, train_rows=train_rows,
                   amp=amp, cuda_graph=graph, final_dev_mae_eV=state["log"][-1]["dev_mae_eV"],
                   seconds=time.perf_counter() - started, peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                   device=torch.cuda.get_device_name())
    atomic(directory / "summary.json", lambda f: f.write(json.dumps(summary, indent=2).encode()))
    print(json.dumps(summary), flush=True)
    return summary


def probe(train, arms, amp):
    """One fwd/bwd on the largest padded batch of every arm: peak GPU memory at the worst molecule size."""
    big = max(train, key=lambda b: b[0].shape[1])
    index = torch.arange(min(BATCH, len(big[4])), device="cuda")
    for name in arms:
        torch.cuda.reset_peak_memory_stats()
        model = SSWL("dual", ARMS[name][0]).cuda()
        with torch.autocast("cuda", torch.float16, enabled=amp):
            out = model(big[0][index], big[1][index], big[2][index], big[3][index])
        (out.float() - big[4][index]).abs().mean().backward()
        print(json.dumps(dict(probe=name, n=big[0].shape[1], batch=len(index), amp=amp,
                              peak_mib=torch.cuda.max_memory_allocated() / 2**20)), flush=True)
        del model


def launch(chains, args):
    """Load one worker at a time and let every launched chain reach its own terminal state."""
    if args.local_split:  # rehearsal only: every worker shares the single local GPU
        names = ["local"] * len(chains)
    else:
        names = [n.strip() for n in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()]
        if names != ["Tesla T4", "Tesla T4"] or len(chains) != 2:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs and two arm chains, observed {names}")
    print("GPU allocation:", names, dict(enumerate(chains)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if RESUME_MANIFEST_SHA is not None:
        seed_resume(mount(RESUME_SLUG, "resume_manifest.json"), args.output, RESUME_MANIFEST_SHA)
    forwarded = [x for flag, v in (("--passes", args.passes), ("--data-root", args.data_root), ("--output", args.output),
                 ("--tiny", args.tiny), ("--wall-limit-s", args.wall_limit_s)) if v is not None for x in (flag, str(v))]
    forwarded += (["--amp"] if args.amp else []) + (["--no-graph"] if args.no_graph else [])
    forwarded += ["--resume-from", *args.resume_from]
    workers = []
    codes = {}
    with tempfile.TemporaryDirectory() as scratch:
        status = [Path(scratch) / f"worker-{i}.json" for i in range(len(chains))]
        try:
            while len(codes) < len(chains):
                for gpu, worker in enumerate(workers):
                    code = worker.poll()
                    if code is not None and gpu not in codes:
                        codes[gpu] = code
                        last = json.loads(status[gpu].read_text()) if status[gpu].is_file() else None
                        print(json.dumps(dict(event="worker_exit", worker=gpu, arms=chains[gpu], exit_code=code,
                                              last_worker_telemetry=last, launcher_host=host_telemetry(args.output))),
                              flush=True)
                gpu = len(workers)
                if gpu < len(chains) and (gpu == 0 or gpu - 1 in codes or status[gpu - 1].with_suffix(".ready").is_file()):
                    env = os.environ | dict(CUDA_VISIBLE_DEVICES="0" if args.local_split else str(gpu),
                                            PYTHONHASHSEED="42", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                    if sys.platform == "linux":
                        env["MALLOC_ARENA_MAX"] = "2"
                    worker = subprocess.Popen([sys.executable, "-u", __file__, *forwarded, "--worker-status",
                                               str(status[gpu]), "--arms", *chains[gpu]], env=env)
                    workers.append(worker)
                    print(json.dumps(dict(event="worker_started", worker=gpu, pid=worker.pid, arms=chains[gpu])),
                          flush=True)
                if len(codes) < len(chains):
                    time.sleep(0.25)
        finally:
            for worker in workers:  # cancellation or launcher error
                if worker.poll() is None:
                    worker.terminate()
                    worker.wait()
    exit_codes = [codes[i] for i in range(len(chains))]
    print(json.dumps(dict(event="launcher_summary", worker_exit_codes=exit_codes)), flush=True)
    return int(any(exit_codes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", help="Worker mode: train these arms in order on this process's GPU")
    parser.add_argument("--chains", help="Arm chains per GPU, ';' between GPUs and ',' between arms (default: the pinned kernel)")
    parser.add_argument("--local-split", action="store_true", help="Rehearsal: skip the two-T4 check, share one GPU")
    parser.add_argument("--passes", type=int, default=PASSES)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--resume-from", nargs="*", default=["/kaggle/input"])
    parser.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--tiny", type=int, help="Rehearsal view: first N rows of train shard 0 and of the dev shard")
    parser.add_argument("--amp", action="store_true", default=AMP, help="fp16 autocast with a device-side loss scaler")
    parser.add_argument("--no-graph", action="store_true", help="Eager steps (reference path for equivalence checks)")
    parser.add_argument("--probe", action="store_true", help="Load all rows, probe peak memory, stop")
    parser.add_argument("--wall-limit-s", type=float, default=9.5 * 3600, help="Stop cleanly after the pass that crosses this")
    args = parser.parse_args()
    if RESUME_MANIFEST_SHA is not None and (args.amp or args.no_graph or args.passes != PASSES or args.tiny is not None
                                            or int(os.environ.get("SSWL_DROP_OFFSET", "0"))):
        parser.error("Pinned continuation requires FP32 CUDA graphs, a 60-pass schedule, and the unshifted DropPath seed")
    chains = [c.split(",") for c in args.chains.split(";")] if args.chains else KERNEL_GPUS
    if args.arms is None and chains and not args.probe:
        return launch(chains, args)
    args.arms = args.arms or [a for c in (chains or [list(ARMS)]) for a in c]
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    wall = (time.perf_counter(), args.wall_limit_s)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker_status:
        write_status(args.worker_status, dict(event="data_loading", **telemetry(args.output)))
    root = args.data_root or mount(DATA_SLUG, "manifest.json")
    if sha256(root / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Unexpected manifest")
    manifest = json.loads((root / "manifest.json").read_text())
    sizes = np.array(SSWL_ATOMS)
    limit = args.tiny or 50000
    train = load_role(root, manifest, [0] if args.tiny else range(10), limit, sizes)
    dev = load_role(root, manifest, [10], limit, sizes)
    gc.collect()  # pack_shard's mmap and NumPy staging die before the next worker loads
    center = sum(b[4].sum() for b in train) / sum(len(b[4]) for b in train)
    order = torch.cat([b[5] for b in dev]).argsort()
    for filename, field in (("dev_targets.npy", 4), ("dev_source_idx.npy", 5)):
        path = args.output / filename
        values = torch.cat([b[field] for b in dev])[order].cpu().numpy()
        if path.exists():
            if not np.array_equal(np.load(path), values):
                raise ValueError(f"Stored development array differs from the loaded data: {path}")
        else:
            atomic(path, lambda f: np.save(f, values))
        del values
    del order
    ready = dict(event="data_ready", seconds=time.perf_counter() - wall[0], train=sum(len(b[4]) for b in train),
                 dev=sum(len(b[4]) for b in dev), resident_mib=sum(t.nbytes for b in train + dev for t in b) / 2**20,
                 center=center.item(), **telemetry(args.output))
    print(json.dumps(ready), flush=True)
    if args.worker_status:
        write_status(args.worker_status, ready)
        args.worker_status.with_suffix(".ready").touch()
    if args.probe:
        return probe(train, args.arms, args.amp)
    roots = args.resume_from if RESUME_MANIFEST_SHA is None else ()
    for name in args.arms:
        torch.cuda.empty_cache()
        train_arm(name, train, dev, center, args.output, args.passes, roots, wall, args.amp, not args.no_graph,
                  args.worker_status)


if __name__ == "__main__":
    raise SystemExit(main())
