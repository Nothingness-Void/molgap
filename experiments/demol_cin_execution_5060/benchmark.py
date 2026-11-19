"""Experimental source overlays over the existing DeMol-CIN family kernel."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import ModuleType
from unittest.mock import patch
import gc
import json
import sys

import torch

from molgap import demol_cin, gptrans_execution_backend
from molgap.family_execution_diagnostic import tree_digest
from molgap.family_training_data import load_training_data
from molgap.family_training_kernel import ContractSchedule, FamilyKernel
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_runner import read_recipe
from molgap.gptrans_execution_tuning import ExecutionTuning
from molgap.training.core import UpdateObserver
from molgap.training_reproducibility import atomic_json, configure_fp32_determinism, sha256_file


def overlay(source, mode):
    def edit(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    if mode == "project_first":
        edit("self.r2a(nr2[ra_r])", "self.r2a(nr2)[ra_r]")
        edit("self.r2b(nr2[rb_r])", "self.r2b(nr2)[rb_r]")
    else:
        edit(
            "cnt = src.new_zeros((dim_size, 1))\n        cnt.index_add_(0, index, src.new_ones((src.shape[0], 1)))\n        out = out / cnt.clamp_min(1.0)",
            "out = out / count",
        )
        edit("def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int)",
             "def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int, count)")
        edit("def _mlp(", """def _count(x, idx, size):
    count = x.new_zeros((size, 1))
    count.index_add_(0, idx, x.new_ones((idx.numel(), 1)))
    return count.clamp_min_(1.0)


def _mlp(""")
        edit("batch, bsz: int):", "batch, bsz: int, counts):\n        ca, cb, cr, car, cbr, cra, crb = counts")
        for x, idx, size, name in (
            ("na[ra_a]", "ra_r", "n_r", "car"), ("nb[rb_b]", "rb_r", "n_r", "cbr"),
            ("self.r2a(nr2[ra_r])", "ra_a", "n_a", "cra"), ("self.r2b(nr2[rb_r])", "rb_b", "n_b", "crb"),
            ("na", "batch.batch", "bsz", "ca"), ("nb", "batch.bond_batch", "bsz", "cb"),
            ("nr", "batch.ring_batch", "bsz", "cr"), ("ha", "batch.batch", "bsz", "counts[0]"),
            ("hb", "batch.bond_batch", "bsz", "counts[1]"), ("hr", "batch.ring_batch", "bsz", "counts[2]"),
        ):
            edit(f"_scatter_mean({x}, {idx}, {size})", f"_scatter_mean({x}, {idx}, {size}, {name})")
        edit("for block in self.blocks:\n            h_a, h_b, h_r, h_v = block(h_a, h_b, h_r, h_v, batch, bsz)",
             """ra, rr = batch.ring_to_atom
        rb, br = batch.ring_to_bond
        counts = (
            _count(h_a, batch.batch, bsz), _count(h_b, batch.bond_batch, bsz),
            _count(h_r, batch.ring_batch, bsz), _count(h_r, rr, h_r.size(0)),
            _count(h_r, br, h_r.size(0)), _count(h_a, ra, h_a.size(0)),
            _count(h_b, rb, h_b.size(0)),
        )
        for block in self.blocks:
            h_a, h_b, h_r, h_v = block(h_a, h_b, h_r, h_v, batch, bsz, counts)""")
    return source


def trial(cls, recipe, data, initial, task):
    configure_fp32_determinism(recipe.seed)
    tuning = ExecutionTuning(cpu_threads=4, training_workers=0, independent_models=1, total_cpu_budget=4)
    with patch.object(demol_cin, "DeMolCIN", cls):
        kernel = FamilyKernel(recipe, initial, device="cuda:0")
        loaders = FamilyLoaders(recipe, data, tuning)
        schedule = ContractSchedule(kernel)
        schedule.before_pass(0, 0)
        batches = iter(loaders.train(0, 0))
        try:
            return task(kernel, batches, schedule)
        finally:
            kernel.close()
            loaders.close()


def update(kernel, batch, schedule, i, observer=None):
    schedule.before_step(i)
    kernel.step(batch, observer=observer, check_finite=(i % 50 == 0))
    schedule.after_step(i)


def parity(kernel, batches, schedule):
    predictions, gradient_hashes, rows = [], [], []
    def gradients(model):
        gradient_hashes.append(tree_digest({n:p.grad for n,p in model.named_parameters()}))
    with torch.no_grad():
        model_start = tree_digest(kernel.model.state_dict())
    handle = kernel.model.register_forward_hook(lambda m, a, pred: predictions.append(pred.detach().cpu()))
    try:
        for i in range(1, 33):
            batch = next(batches)
            rows.append(batch.source_idx.clone())
            observer = UpdateObserver(after_backward=gradients) if i in (1, 2, 32) else None
            update(kernel, batch, schedule, i, observer)
    finally:
        handle.remove()
    return {"initial": model_start, "rows": tree_digest(rows), "predictions": torch.cat(predictions),
        "gradients": gradient_hashes, "model": tree_digest(kernel.model.state_dict()),
        "optimizer": tree_digest(kernel.optimizer.state_dict()), "ema": tree_digest(kernel.ema.state_dict()),
        "aux_ema": tree_digest({k:v.state_dict() for k,v in kernel.auxiliary_emas.items()}),
        "scheduler": tree_digest(schedule.state_dict())}


def timed(kernel, batches, schedule):
    values = {}
    for label, start, stop in (("startup", 1, 17), ("warm", 17, 145)):
        torch.cuda.synchronize()
        began = perf_counter()
        for i in range(start, stop):
            update(kernel, next(batches), schedule, i)
        torch.cuda.synchronize()
        values[label+"_ms_per_update"] = (perf_counter()-began)*1000/(stop-start)
    return values


def profile(kernel, batches, schedule):
    spans = defaultdict(list)
    active = False
    @contextmanager
    def scope(name):
        if not active:
            yield
            return
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = perf_counter()
        start.record()
        yield
        end.record()
        spans[name].append((start, end, perf_counter()-t))

    def under(name, fn):
        def call(*a, **kw):
            with scope(name):
                return fn(*a, **kw)
        return call

    ring_projections = {m for block in kernel.model.blocks for m in (block.r2a, block.r2b)}
    linear = torch.nn.Linear.forward
    def projection(layer, x):
        with scope("linear"):
            if layer in ring_projections:
                with scope("r2a_r2b"):
                    return linear(layer, x)
            return linear(layer, x)

    with patch.object(kernel.model, "forward", under("forward", kernel.model.forward)), \
         patch.object(kernel, "_gptrans_batch", under("prepare_transfer", kernel._gptrans_batch)), \
         patch.object(gptrans_execution_backend, "prepare_layout", under("cpu_layout", gptrans_execution_backend.prepare_layout)), \
         patch.object(demol_cin, "_scatter_add", under("scatter_add", demol_cin._scatter_add)), \
         patch.object(demol_cin, "_scatter_mean", under("scatter_mean_inclusive", demol_cin._scatter_mean)), \
         patch.object(torch.nn.Linear, "forward", projection):
        observer = UpdateObserver(scope=scope)
        for i in range(1, 25):
            active = i > 16
            with scope("update_including_loader"):
                with scope("loader"):
                    batch = next(batches)
                update(kernel, batch, schedule, i, observer)
        torch.cuda.synchronize()
    return {name:{"calls_per_update":len(rows)/8,
        "host_ms_per_update":1000*sum(c for _,_,c in rows)/8,
        "stream_ms_per_update":sum(a.elapsed_time(b) for a,b,_ in rows)/8}
        for name,rows in spans.items()}


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True)
    retained = Path(sys.argv[2])
    initial = Path(sys.argv[3])
    local_recipe = json.loads((retained/"training_contract.json").read_text())
    local_recipe["dataset"]["development"] = False
    local_recipe.update(torch_version="2.7.1", development_rows=0,
        development_role_identity=None, selection="final-ema", optimizer_steps=144)
    local_recipe["execution_policy"]["torch_version"] = "2.7.1"
    local_recipe["acceptance_requirements"].update(optimizer_steps=144, sample_presentations=18432,
        completed_passes=0, next_batch=144, development_rows=0, source_idx_sha256=None, target_sha256=None)
    recipe_path = output/"diagnostic_recipe.json"
    atomic_json(recipe_path, local_recipe)
    _, recipe = read_recipe(recipe_path)
    configure_fp32_determinism(recipe.seed)
    torch.set_num_threads(4)
    t = perf_counter()
    data = load_training_data(Path("D:/molgap-data"), recipe.dataset)
    raw_seconds = perf_counter()-t
    t = perf_counter()
    data = demol_cin.attach_inputs(None, None, data)
    report = {"device":torch.cuda.get_device_name(0), "torch":torch.__version__,
        "contract_sha256":sha256_file(retained/"training_contract.json"),
        "initial_file_sha256":sha256_file(initial), "dataset_sha256":data.manifest_sha256,
        "raw_input_seconds":raw_seconds, "cell_cache_seconds":perf_counter()-t, "gates":{}, "timing":[]}
    report_path = output/"measurement.json"
    print("Train-only cellular cache built:", report["cell_cache_seconds"], flush=True)
    baseline = demol_cin.DeMolCIN
    source = Path(demol_cin.__file__).read_text()
    report["profile_baseline"] = trial(baseline,recipe,data,initial,profile)
    atomic_json(report_path,report)
    original = trial(baseline,recipe,data,initial,parity)
    classes = {"original":baseline}
    for mode in ("count_cache", "project_first"):
        path = output/f"{mode}.py"
        path.write_text(overlay(source, mode), encoding="utf-8", newline="\n")
        variant = ModuleType(f"molgap._diagnostic_{mode}")
        exec(compile(path.read_bytes(), str(path), "exec"), variant.__dict__)
        observed = trial(variant.DeMolCIN,recipe,data,initial,parity)
        a,b = original["predictions"],observed["predictions"]
        gates = {k:original[k]==observed[k] for k in original if k!="predictions"}
        gates["predictions"] = tree_digest(a)==tree_digest(b)
        report["gates"][mode] = {"exact":all(gates.values()),"checks":gates,
            "prediction_max_abs":float((a-b).abs().max()), "source_sha256":sha256_file(path)}
        print(mode,report["gates"][mode],flush=True)
        if all(gates.values()):
            classes[mode] = variant.DeMolCIN
        atomic_json(report_path,report)
    modes = list(classes)
    for mode in modes + modes[::-1]:
        gc.collect()
        torch.cuda.empty_cache()
        report["timing"].append(dict(mode=mode, **trial(classes[mode],recipe,data,initial,timed)))
        print(report["timing"][-1],flush=True)
        atomic_json(report_path,report)


if __name__ == "__main__":
    main()
