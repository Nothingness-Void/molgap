"""A2: exact-only DeMol-CIN speed tests (profile, resident workers, batch-level indices).

Usage: run.py STAGE OUT_DIR   (STAGE: profile | eq | abba)
Source overlays rewrite the frozen model text; nothing in src/ changes.
"""
import ctypes
import sys
from pathlib import Path as _P
if len(sys.argv) > 1 and sys.argv[1] == "profile":
    # CUPTI 12.8 in torch 2.7.1 fails on this RTX 5060 (INVALID_DEVICE); load the 12.9 library under the same name.
    ctypes.WinDLL(str(_P(sys.argv[2]) / "cupti_12_9" / "cupti64_2025.1.0.dll"))
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import ModuleType
from unittest.mock import patch
import gc
import importlib.util
import json
import random
import re
import statistics
import subprocess
import sys

import torch

from molgap import demol_cin
from molgap.family_execution_diagnostic import tree_digest
from molgap.family_training_data import load_training_data
from molgap.family_training_kernel import ContractSchedule, FamilyKernel
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_runner import read_recipe
from molgap.gptrans_execution_tuning import ExecutionTuning
from molgap.training.core import UpdateObserver
from molgap.training_reproducibility import atomic_json, configure_fp32_determinism
from molgap.v4_runtime import state_dict_sha256

HERE = Path(__file__).resolve().parent
RETAINED = Path("D:/molgap-artifacts/recovery/demol-cin-100k-20261118-target-binding/bundle/files")
_spec = importlib.util.spec_from_file_location("a1", HERE.parent / "demol_cin_execution_5060" / "benchmark.py")
a1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a1)


def idx_overlay(source, counted):
    """Compute the line-graph neighbour atoms once per batch, not once per block."""
    def edit(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    edit("            other_src = u[src] + v[src] - c\n            other_dst = u[dst] + v[dst] - c\n",
         "            other_src, other_dst = other\n")
    tail = ", counts" if counted else ""
    edit("batch, bsz: int%s):" % tail, "batch, bsz: int%s, other):" % tail)
    edit("block(h_a, h_b, h_r, h_v, batch, bsz%s)" % tail, "block(h_a, h_b, h_r, h_v, batch, bsz%s, other)" % tail)
    edit("        for block in self.blocks:\n", """        other = None
        if batch.lg_edge_index.numel() > 0:
            bu, bv = batch.bond_to_atom[0], batch.bond_to_atom[1]
            ls, ld = batch.lg_edge_index[0], batch.lg_edge_index[1]
            lc = batch.lg_center_atom
            other = (bu[ls] + bv[ls] - lc, bu[ld] + bv[ld] - lc)
        for block in self.blocks:
""")
    return source


class LazyCellDataset(torch.utils.data.Dataset):
    """Same graphs as the cached view, built on demand: spawn workers cannot share the 6 GB cache."""
    transform = None

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        return demol_cin.extract_cellular_complex(self.base[idx])


def make_class(source, mode, out):
    if mode == "original":
        return demol_cin.DeMolCIN, None
    text = source
    if mode in ("count", "count_idx"):
        text = a1.overlay(text, "count_cache")
    if mode in ("idx", "count_idx"):
        text = idx_overlay(text, mode == "count_idx")
    path = out / (mode + ".py")
    path.write_text(text, encoding="utf-8", newline="\n")
    module = ModuleType("molgap._a2_" + mode)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module.DeMolCIN, path


def setup(out):
    """Recipe, train-only data and a fixed initial state; reports cold costs."""
    out.mkdir(parents=True, exist_ok=True)
    initial = out / "initial_demol_cin.pt"
    if not initial.exists():
        torch.manual_seed(42)
        torch.save(demol_cin.DeMolCIN().state_dict(), initial)
    state = torch.load(initial, weights_only=True)
    recipe_json = json.loads((RETAINED / "training_contract.json").read_text())
    recipe_json["dataset"]["development"] = False
    recipe_json.update(torch_version="2.7.1", development_rows=0, development_role_identity=None,
        selection="final-ema", optimizer_steps=144, initialization_sha256=state_dict_sha256(state))
    recipe_json["execution_policy"]["torch_version"] = "2.7.1"
    recipe_json["acceptance_requirements"].update(optimizer_steps=144, sample_presentations=18432,
        completed_passes=0, next_batch=144, development_rows=0, source_idx_sha256=None, target_sha256=None)
    atomic_json(out / "diagnostic_recipe.json", recipe_json)
    _, recipe = read_recipe(out / "diagnostic_recipe.json")
    configure_fp32_determinism(recipe.seed)
    torch.set_num_threads(4)
    t = perf_counter()
    data = load_training_data(Path("D:/molgap-data"), recipe.dataset)
    cold = {"raw_input_seconds": perf_counter() - t}
    raw_train = data.train
    t = perf_counter()
    data = demol_cin.attach_inputs(None, None, data)
    cold["cell_cache_seconds"] = perf_counter() - t
    object.__setattr__(data, "lazy", replace(data, train=LazyCellDataset(raw_train)))
    return recipe, data, initial, cold


def loaders_for(recipe, data, workers):
    return FamilyLoaders(recipe, data if workers == 0 else data.lazy, tuning(workers))


def tuning(workers):
    return ExecutionTuning(cpu_threads=4, training_workers=workers, independent_models=1, total_cpu_budget=4 + workers)


@contextmanager
def kernel_for(cls, recipe, initial):
    configure_fp32_determinism(recipe.seed)
    with patch.object(demol_cin, "DeMolCIN", cls):
        kernel = FamilyKernel(recipe, initial, device="cuda:0")
    try:
        yield kernel
    finally:
        kernel.close()


def gpu_state():
    row = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().split(",")
    return {"temp_c": float(row[0]), "sm_mhz": float(row[1]), "power_w": float(row[2])}


# ---------- batch hashing and parity ----------
def batch_hash(batch):
    parts = {}
    for key, value in sorted(batch.to_dict().items()):
        parts[key] = tree_digest(value) if torch.is_tensor(value) else repr(value)
    return json.dumps(parts, sort_keys=True)


def parity(cls, recipe, data, initial, loaders, steps=32):
    preds, grads = [], []
    def after_backward(model):
        grads.append(tree_digest({n: p.grad for n, p in model.named_parameters()}))
    with kernel_for(cls, recipe, initial) as kernel:
        schedule = ContractSchedule(kernel)
        schedule.before_pass(0, 0)
        batches = iter(loaders.train(0, 0))
        handle = kernel.model.register_forward_hook(lambda m, a, p: preds.append(p.detach().cpu()))
        try:
            for i in range(1, steps + 1):
                a1.update(kernel, next(batches), schedule, i, UpdateObserver(after_backward=after_backward))
        finally:
            handle.remove()
        return {"predictions": tree_digest(torch.cat(preds)), "grads_preclip": tree_digest(grads),
            "model": tree_digest(kernel.model.state_dict()), "optimizer": tree_digest(kernel.optimizer.state_dict()),
            "ema": tree_digest(kernel.ema.state_dict()),
            "aux_ema": tree_digest({k: v.state_dict() for k, v in kernel.auxiliary_emas.items()}),
            "scheduler": tree_digest(schedule.state_dict())}


# ---------- timing ----------
def segment(cls, recipe, initial, loaders, warm=32, steps=256):
    with kernel_for(cls, recipe, initial) as kernel:
        schedule = ContractSchedule(kernel)
        schedule.before_pass(0, 0)
        t0 = perf_counter()
        batches = iter(loaders.train(0, 0))
        first = next(batches)
        first_batch_s = perf_counter() - t0
        a1.update(kernel, first, schedule, 1)
        for i in range(2, warm + 1):
            a1.update(kernel, next(batches), schedule, i)
        torch.cuda.synchronize()
        before = gpu_state()
        began = perf_counter()
        for i in range(warm + 1, warm + steps + 1):
            a1.update(kernel, next(batches), schedule, i)
        torch.cuda.synchronize()
        ms = (perf_counter() - began) * 1000 / steps
        return {"ms_per_update": ms, "first_batch_s": first_batch_s, "gpu_before": before, "gpu_after": gpu_state()}


def bootstrap(diffs, n=20000, seed=0):
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n)]


def abba(arm_a, arm_b, arms, recipe, initial, loaders_by_workers, groups, report, key, path):
    """arms: name -> (class, workers). Paired diff = A - B (ms), positive means B is faster."""
    seq = []
    diffs = []
    for g in range(groups):
        times = {arm_a: [], arm_b: []}
        for name in (arm_a, arm_b, arm_b, arm_a):
            cls, workers = arms[name]
            gc.collect()
            torch.cuda.empty_cache()
            r = segment(cls, recipe, initial, loaders_by_workers[workers])
            r.update(group=g, arm=name)
            seq.append(r)
            times[name].append(r["ms_per_update"])
            print(key, g, name, round(r["ms_per_update"], 2), r["gpu_after"], flush=True)
        diffs.append(statistics.mean(times[arm_a]) - statistics.mean(times[arm_b]))
        report[key] = {"a": arm_a, "b": arm_b, "segments": seq, "paired_diff_ms_a_minus_b": diffs}
        atomic_json(path, report)
    med = statistics.median(diffs)
    lo, hi = bootstrap(diffs)
    base = statistics.median(s["ms_per_update"] for s in seq if s["arm"] == arm_a)
    report[key].update(median_diff_ms=med, ci95_ms=[lo, hi], a_median_ms=base,
        speedup_pct=100 * med / base, ci95_pct=[100 * lo / base, 100 * hi / base],
        verdict="no gain (interval crosses 0)" if lo <= 0 <= hi else ("B faster" if lo > 0 else "B slower"))
    print(key, {k: report[key][k] for k in ("median_diff_ms", "ci95_ms", "speedup_pct", "ci95_pct", "verdict")}, flush=True)
    atomic_json(path, report)


# ---------- stages ----------
def stage_profile(out, recipe, data, initial):
    from torch.profiler import ProfilerActivity, profile
    loaders = loaders_for(recipe, data, 0)
    result = {}
    with kernel_for(demol_cin.DeMolCIN, recipe, initial) as kernel:
        schedule = ContractSchedule(kernel)
        schedule.before_pass(0, 0)
        batches = iter(loaders.train(0, 0))
        for i in range(1, 33):
            a1.update(kernel, next(batches), schedule, i)
        torch.cuda.synchronize()
        n = 16
        began = perf_counter()
        for i in range(33, 33 + n):
            a1.update(kernel, next(batches), schedule, i)
        torch.cuda.synchronize()
        plain_wall = perf_counter() - began
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            began = perf_counter()
            for i in range(33 + n, 33 + 2 * n):
                a1.update(kernel, next(batches), schedule, i)
            torch.cuda.synchronize()
            wall = perf_counter() - began
    trace = out / "profile_trace.json"
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in gpu)
    busy, end = 0.0, None
    start = None
    for s, f in spans:
        if end is None or s > end:
            if end is not None:
                busy += end - start
            start, end = s, f
        else:
            end = max(end, f)
    busy += end - start
    def share(*words):
        t = sum(e["dur"] for e in kernels if any(w in e["name"].lower() for w in words))
        c = sum(1 for e in kernels if any(w in e["name"].lower() for w in words))
        return {"ms_per_step": t / 1000 / n, "kernels_per_step": c / n}
    total_kernel = sum(e["dur"] for e in kernels)
    launch = [e for e in events if e.get("name") in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel")]
    result = {"steps": n, "wall_ms_per_step_unprofiled": plain_wall * 1000 / n, "wall_ms_per_step_profiled": wall * 1000 / n,
        "gpu_busy_union_ms_per_step": busy / 1000 / n, "gpu_busy_pct_of_unprofiled_wall": 100 * busy / 1e6 / plain_wall,
        "kernel_sum_ms_per_step": total_kernel / 1000 / n, "kernels_per_step": len(kernels) / n,
        "memcpy_memset_per_step": (len(gpu) - len(kernels)) / n,
        "launch_calls_per_step": len(launch) / n, "launch_cpu_ms_per_step": sum(e["dur"] for e in launch) / 1000 / n,
        "sort": share("sort", "radix"), "index_put_indexing": share("index_put", "indexing", "index_elementwise", "indexselect", "index_kernel"),
        "scatter_gather_index_add": share("index_add", "scatter", "gather", "put_"),
        "median_kernel_us": statistics.median(e["dur"] for e in kernels),
        "top_kernels": sorted(((k, sum(e["dur"] for e in kernels if e["name"] == k) / 1000 / n,
            sum(1 for e in kernels if e["name"] == k) / n) for k in {e["name"] for e in kernels}),
            key=lambda r: -r[1])[:15]}
    atomic_json(out / "profile.json", result)
    print(json.dumps(result, indent=1), flush=True)
    loaders.close()


def stage_eq(out, recipe, data, initial, source):
    report = {"workers": {}, "idx": {}}
    path = out / "equivalence.json"
    base_loaders = loaders_for(recipe, data, 0)
    base_hashes = [batch_hash(b) for _, b in zip(range(160), iter(base_loaders.train(0, 0)))]
    first = next(iter(base_loaders.train(0, 0)))
    report["workers0_pinned"] = bool(first.x.is_pinned())
    base = parity(demol_cin.DeMolCIN, recipe, data, initial, base_loaders)
    base_loaders.close()
    report["base"] = base
    for w in (1, 2):
        t = perf_counter()
        loaders = loaders_for(recipe, data, w)
        it = iter(loaders.train(0, 0))
        first = next(it)
        spawn = perf_counter() - t
        hashes = [batch_hash(first)] + [batch_hash(b) for _, b in zip(range(159), it)]
        res = parity(demol_cin.DeMolCIN, recipe, data, initial, loaders)
        report["workers"][str(w)] = {"first_batch_incl_spawn_s": spawn, "pinned": bool(first.x.is_pinned()),
            "batch_hash_steps": len(hashes), "batches_identical": hashes == base_hashes[:len(hashes)],
            "checks": {k: res[k] == base[k] for k in base}}
        print("workers", w, report["workers"][str(w)], flush=True)
        loaders.close()
        atomic_json(path, report)
    loaders = loaders_for(recipe, data, 0)
    for mode in ("count", "idx", "count_idx"):
        cls, p = make_class(source, mode, out)
        res = parity(cls, recipe, data, initial, loaders)
        report["idx"][mode] = {"exact": all(res[k] == base[k] for k in base), "checks": {k: res[k] == base[k] for k in base}}
        print(mode, report["idx"][mode], flush=True)
        atomic_json(path, report)
    loaders.close()


def stage_eq_final(out, recipe, data, initial, source):
    """Kept pair together: cached counts + one resident worker, against the original in-process path."""
    base_loaders = loaders_for(recipe, data, 0)
    base = parity(demol_cin.DeMolCIN, recipe, data, initial, base_loaders)
    base_loaders.close()
    cls, _ = make_class(source, "count", out)
    loaders = loaders_for(recipe, data, 1)
    res = parity(cls, recipe, data, initial, loaders)
    loaders.close()
    report = {"exact": all(res[k] == base[k] for k in base), "checks": {k: res[k] == base[k] for k in base}}
    atomic_json(out / "equivalence_final.json", report)
    print("final", report, flush=True)


def stage_abba(out, recipe, data, initial, source, plan, groups):
    path = out / ("abba_%s.json" % "_".join(a + "-" + b for a, b in plan))
    report = {}
    arms = {"orig": (demol_cin.DeMolCIN, 0)}
    names = {p for pair in plan for p in pair}
    spec = {"w1": ("original", 1), "w2": ("original", 2), "count": ("count", 0), "idx": ("idx", 0),
        "count_idx": ("count_idx", 0), "count_w1": ("count", 1), "count_idx_w1": ("count_idx", 1), "count_idx_w2": ("count_idx", 2)}
    for n in names - {"orig"}:
        mode, w = spec[n]
        arms[n] = (make_class(source, mode, out)[0], w)
    loaders = {w: loaders_for(recipe, data, w) for w in {w for _, w in arms.values()}}
    for w, ld in loaders.items():
        t = perf_counter()
        next(iter(ld.train(0, 0)))
        report["startup_w%d_s" % w] = perf_counter() - t
    for a, b in plan:
        abba(a, b, arms, recipe, initial, loaders, groups, report, a + "_vs_" + b, path)
    for ld in loaders.values():
        ld.close()


def main():
    stage, out = sys.argv[1], Path(sys.argv[2])
    recipe, data, initial, cold = setup(out)
    source = Path(demol_cin.__file__).read_text()
    atomic_json(out / "cold.json", {**cold, "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "dataset_sha256": data.manifest_sha256})
    print("cold", cold, flush=True)
    if stage == "profile":
        stage_profile(out, recipe, data, initial)
    elif stage == "eq":
        stage_eq(out, recipe, data, initial, source)
    elif stage == "eq_final":
        stage_eq_final(out, recipe, data, initial, source)
    else:
        plan = [tuple(p.split(":")) for p in sys.argv[3].split(",")]
        stage_abba(out, recipe, data, initial, source, plan, int(sys.argv[4]) if len(sys.argv) > 4 else 6)


if __name__ == "__main__":
    main()
