"""The registered family trainer (family_recipe_run) with only the training step swapped for the captured one.

Kept from the real trainer: recipe, model construction, frozen sampler order, schedule, AdamW groups, clip,
EMA (0.999 and 0.9999), eager development evaluation, selection, checkpoint and resume.
Swapped: CPU collation + eager step -> GPU-resident padded collation (speed study fastdemol.collate) inside one
CUDA graph with torch.compile on the cell blocks. Deterministic algorithms are off.

Own flags are below; every other flag is passed to `family_recipe_run.py` (see its --help).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
for _path in (HERE.parent / "pcqm_demol_speed_20261223", HERE.parents[1] / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fastdemol import GraphStep, PureTask  # noqa: E402  (also raises the torch.compile specialisation limit)

from molgap import family_recipe_run, training_reproducibility  # noqa: E402
from molgap.family_training_data import PassBatchSampler  # noqa: E402
from molgap.family_training_kernel import FamilyKernel  # noqa: E402
from molgap.family_training_loaders import FamilyLoaders  # noqa: E402

PTRS = dict(atom="node_ptr", bond="bond_ptr", lg="lg_ptr", ring="ring_ptr", ra="ra_ptr", rb="rb_ptr")
DEV_SCORE_FROM = 501_000


class CellStore:
    """The trainer's own packed train cells (_CellDataset), resident on the GPU in the layout collate reads."""

    def __init__(self, cells, device="cuda"):
        value = cells._values
        put = lambda t: t.to(device)  # noqa: E731
        self.device, self.num_rows = torch.device(device), len(cells)
        self.ptr_cpu = {level: getattr(cells, name).numpy() for level, name in PTRS.items()}
        self.ptr = {level: put(getattr(cells, name)) for level, name in PTRS.items()}
        self.atom = {k: put(value[k]) for k in ("x", "atom_spse")}
        self.bond = {k: put(value[k]) for k in ("bond_attr", "bond_spse", "bond_to_atom")}
        self.lg = {k: put(value[k]) for k in ("lg_edge_index", "lg_center_atom")}
        self.ring = dict(ring_size=put(value["ring_size"]))
        self.ra, self.rb = put(value["ring_to_atom"]), put(value["ring_to_bond"])
        self.y = put(value["y"].reshape(-1).float())
        self.valid = torch.ones(self.num_rows, dtype=torch.bool, device=device)
        if self.y.numel() != self.num_rows:
            raise ValueError("Packed labels do not match the row count")

    def totals(self, order):
        """Largest per-level total over the batches in `order` (batches x rows)."""
        return {level: int((ptr[order + 1] - ptr[order]).sum(1).max()) for level, ptr in self.ptr_cpu.items()}


def pass_order(recipe, rows, pass_index, start_batch=0):
    sampler = PassBatchSampler(rows, recipe.batch_size, recipe.seed, algorithm=recipe.sampler,
                               pass_index=pass_index, start_batch=start_batch, drop_last=recipe.drop_last)
    flat = np.fromiter(itertools.chain.from_iterable(sampler), dtype=np.int64)
    return flat.reshape(-1, recipe.batch_size)


def all_pass_caps(store, recipe):
    """One static shape that holds every batch of every frozen pass (collate would truncate silently otherwise)."""
    passes = recipe.schedule.total_units
    widest = dict.fromkeys(PTRS, 0)
    for index in range(passes):
        for level, total in store.totals(pass_order(recipe, store.num_rows, index)).items():
            widest[level] = max(widest[level], total)
    caps = {level: max(1, total) for level, total in widest.items()}
    for level in ("atom", "bond", "ring"):
        caps[level] = widest[level] + 1  # one pad target
    return dict(caps, edge=1, pair=1, L=1, sink=1)


class Fast:
    """The state the patched trainer methods share."""

    def __init__(self, out, compile_blocks=True, drop_path=None):
        self.out, self.compile_blocks, self.drop_path = Path(out), compile_blocks, drop_path
        self.store = self.caps = self.graph = None
        self.pass_index = 0

    def log(self, **record):
        self.out.mkdir(parents=True, exist_ok=True)
        print("[fast] " + json.dumps(record), flush=True)
        with (self.out / "fast_log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------ sampler
    def batches(self, loaders, pass_index, start_batch):
        recipe = loaders.recipe
        if self.store is None:
            started = time.perf_counter()
            self.store = CellStore(loaders.data.train)
            self.caps = all_pass_caps(self.store, recipe)
            self.log(kind="store", seconds=time.perf_counter() - started, caps=self.caps,
                     rows=self.store.num_rows, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
        order = pass_order(recipe, self.store.num_rows, pass_index, start_batch)
        for level, total in self.store.totals(order).items():
            if total > self.caps[level]:
                raise RuntimeError(f"Batch exceeds the static {level} cap: {total} > {self.caps[level]}")
        rows = torch.from_numpy(order.copy()).to(self.store.device)
        self.pass_index = pass_index
        return (SimpleNamespace(num_graphs=recipe.batch_size, rows=rows[i], last=i == len(rows) - 1,
                                first=i == 0, start_batch=start_batch) for i in range(len(rows)))

    # ------------------------------------------------------------------ step
    def build(self, kernel, batch):
        """Capture after any resume: load_state_dict replaces the moment tensors a graph would hold."""
        started = time.perf_counter()
        recipe, model, optimizer = kernel.recipe, kernel.model, kernel.optimizer
        for parameter, state in optimizer.state.items():
            if "step" in state:
                state["step"] = state["step"].to(parameter.device, dtype=torch.float32)
        rates = [group["lr"] for group in optimizer.param_groups]
        task = PureTask(model, (recipe.target_mean_eV, recipe.target_std_eV))
        self.graph = GraphStep(task, self.store, optimizer, list(kernel._clip_parameters), recipe.gradient_clip)
        torch._dynamo.reset()
        if hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
            torch._dynamo.config.fail_on_recompile_limit_hit = True
        if self.compile_blocks:
            for block in model.blocks:
                block.forward = torch.compile(block.forward, dynamic=False)
        model.train()
        self.graph.capture({0: (self.caps, batch.rows)})
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        for block in model.blocks:  # the replayed graph holds the kernels; evaluation stays eager
            block.__dict__.pop("forward", None)
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate
        canonical = optimizer.state_dict

        def state_dict():  # the checkpoint keeps the eager trainer's schema, so either path can resume it
            state = canonical()
            for group in state["param_groups"]:
                group["capturable"], group["lr"] = False, float(group["lr"])
            return state

        optimizer.state_dict = state_dict
        self.log(kind="capture", seconds=time.perf_counter() - started, compiled_graphs=graphs,
                 compile=self.compile_blocks, drop_path=model.drop_path)
        if self.compile_blocks and graphs < 1:
            raise RuntimeError("torch.compile fell back to eager: no compiled graph")

    def step(self, kernel, batch, check_finite):
        if self.graph is None:
            self.build(kernel, batch)
        if batch.first or not hasattr(self, "pass_started"):
            torch.cuda.synchronize()
            self.pass_started, self.pass_steps = time.perf_counter(), 0
        rates = [group["lr"] for group in kernel.optimizer.param_groups]
        result = self.graph(0, batch.rows)
        for group, rate in zip(kernel.optimizer.param_groups, rates):
            group["lr"] = rate  # the captured graph reads its own tensor; the trainer keeps floats
        loss = result["loss"].clone()
        if check_finite and not bool(torch.isfinite(loss) & torch.isfinite(result["norm"])):
            raise RuntimeError("Training loss or gradient became non-finite")
        kernel.training_state.update_raw_ema()
        self.pass_steps += 1
        if batch.last:
            torch.cuda.synchronize()
            seconds = time.perf_counter() - self.pass_started
            self.log(kind="pass", pass_index=self.pass_index + 1, train_seconds=seconds, steps=self.pass_steps,
                     ms_per_step=1000 * seconds / self.pass_steps, resumed_partial=batch.start_batch > 0)
            del self.pass_started
        return loss, loss * batch.num_graphs, batch.num_graphs


def install(fast, fast_step=True):
    """Patch the trainer for this process. `fast_step=False` keeps the eager step (smoke reference)."""
    configure = training_reproducibility.configure_fp32_determinism
    construct = FamilyKernel.__init__
    evaluate = FamilyKernel.evaluate

    def configure_fast(seed):
        record = configure(seed)
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        return dict(record, deterministic_algorithms=False, cudnn_deterministic=False)

    def init(self, *args, **kwargs):
        construct(self, *args, **kwargs)
        if fast.drop_path is not None:
            self.model.drop_path = fast.drop_path

    def evaluate_and_keep(self, loaders, *, weights=None, on_evaluation=None):
        started = time.perf_counter()
        result = evaluate(self, loaders, weights=weights, on_evaluation=on_evaluation)
        name = weights or self.recipe.selection_weights
        keep = result["source_idx"] >= DEV_SCORE_FROM
        error = (result["prediction_eV"] - result["target_eV"]).abs()[keep]
        fast.log(kind="eval", pass_index=fast.pass_index + 1, weights=name, seconds=time.perf_counter() - started,
                 mae_eV=result["mae_eV"], mae_from_501000_eV=float(error.double().mean()), rows=int(keep.sum()))
        if name == "ema":
            target = fast.out / "dev_pred" / f"pass_{fast.pass_index + 1:03d}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            training_reproducibility.atomic_torch_save(target, {k: result[k] for k in
                                                                ("source_idx", "target_eV", "prediction_eV")})
        return result

    FamilyKernel.__init__ = init
    FamilyKernel.evaluate = evaluate_and_keep
    if fast_step:
        training_reproducibility.configure_fp32_determinism = configure_fast
        FamilyLoaders.train = lambda self, pass_index, start_batch: fast.batches(self, pass_index, start_batch)
        FamilyKernel.step = lambda self, batch, *, check_finite, observer=None: fast.step(self, batch, check_finite)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     add_help=False, allow_abbrev=False)
    parser.add_argument("-h", "--help", action="help")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drop-path", type=float, help="override the constructed model's DropPath rate")
    parser.add_argument("--no-compile", action="store_true", help="captured step without torch.compile")
    parser.add_argument("--eager-step", action="store_true", help="keep the trainer's own step (smoke reference)")
    parser.add_argument("--ready-file", type=Path, help="written after the packed cells are built")
    args, rest = parser.parse_known_args(argv)
    fast = Fast(args.output, compile_blocks=not args.no_compile, drop_path=args.drop_path)
    install(fast, fast_step=not args.eager_step)
    if args.ready_file:
        first_init = FamilyKernel.__init__

        def init_and_release(self, *a, **k):  # data and cells are built before the kernel is
            args.ready_file.write_text("ready", encoding="utf-8")
            first_init(self, *a, **k)

        FamilyKernel.__init__ = init_and_release
    started = time.perf_counter()
    code = family_recipe_run.main([*rest, "--output", str(args.output)])
    fast.log(kind="exit", code=code, seconds=time.perf_counter() - started)
    return code


if __name__ == "__main__":
    sys.exit(main())
