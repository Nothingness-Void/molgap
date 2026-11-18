from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import replace
from itertools import islice
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import gc
import subprocess
import time

import torch
from molgap import cutlass_gt, family_training_kernel
from molgap.family_execution_diagnostic import tree_digest
from molgap.family_training_data import DatasetSelection, load_training_data
from molgap.family_training_kernel import FamilyKernel
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_recipe import FamilyRecipe, ScheduleSpec
from molgap.family_training_session import FamilyTrainingSession
from molgap.gptrans_execution_tuning import ExecutionTuning
from molgap.qm9_neural_atom import make_encoder
from molgap.training_reproducibility import (
    atomic_json, atomic_torch_save, configure_fp32_determinism, sha256_file,
)
from molgap.v4_runtime import state_dict_sha256

SOURCE = "5a22dc684e49b05bb21043e2683b9254e471cc69"
MANIFEST = "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d"
VARIANTS = ("cutlass_original", "cutlass_prepared", "k1_adamw", "k1_muon")


def frozen_module():
    name = "src/molgap/cutlass_gt.py"
    source = subprocess.check_output(["git", "show", f"{SOURCE}:{name}"])
    module = ModuleType("cutlass_frozen")
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def check_prepared(frozen, loaders, kernel):
    count = 0
    max_delta = 0.0
    reference = frozen.CutlassGT2026().cuda()
    reference.load_state_dict(kernel.model.state_dict(), strict=True)
    for pass_index in range(2):
        for cpu in islice(loaders.train(pass_index, 0), 12):
            gpu = kernel._gptrans_batch(cpu, training=True)
            lhs = frozen._compute_wire_topo_and_pad(gpu.batch, gpu.edge_index, len(gpu.x))
            rhs = cutlass_gt._prepared_wire_topology(gpu)
            max_delta = max(max_delta, (lhs[1] - rhs[1]).abs().max().item())
            if lhs[4] != rhs[4] or not all(torch.equal(a, b) for a, b in zip(lhs[:4], rhs[:4], strict=True)):
                raise ValueError(f"Topology differs at pass {pass_index} batch {count}, max abs {max_delta}")
            fallback = cutlass_gt._compute_wire_topo_and_pad(gpu.batch, gpu.edge_index, len(gpu.x))
            if lhs[4] != fallback[4] or not all(torch.equal(a, b) for a, b in zip(lhs[:4], fallback[:4], strict=True)):
                raise ValueError("Direct-forward topology differs from the frozen source")
            old = reference(gpu)
            new = kernel.model(gpu)
            if not torch.equal(old, new):
                raise ValueError("Prepared prediction differs")
            old.sum().backward()
            new.sum().backward()
            if not all(torch.equal(a.grad, b.grad) for a, b in zip(reference.parameters(), kernel.model.parameters(), strict=True)):
                raise ValueError("Prepared parameter gradient differs")
            reference.zero_grad(set_to_none=True)
            kernel.model.zero_grad(set_to_none=True)
            count += 1
    return {"batches": count, "max_topology_abs": max_delta, "prediction_and_gradients_bitwise": True}


def run_trial(name, frozen, data, selection, out, passes):
    configure_fp32_determinism(42)
    is_k1 = name.startswith("k1")
    is_original = name == "cutlass_original"
    family = "neural_atom_k1" if is_k1 else "gptrans_t"
    model = make_encoder(family) if is_k1 else frozen.CutlassGT2026()
    init_hash = state_dict_sha256(model.state_dict())
    initial = out / ("initial_k1.pt" if is_k1 else "initial_cutlass.pt")
    if not initial.exists():
        atomic_torch_save(initial, model.state_dict())
    del model
    steps = data.train_rows // 128 * passes
    recipe = FamilyRecipe(family, "reference" if is_k1 else "cutlass_gt",
        42, init_hash, selection, data.train_rows, 0, steps,
        4e-4 if is_k1 else 1e-3, 1e-5 if is_k1 else .05,
        ScheduleSpec("cosine_epoch" if is_k1 else "warmup_cosine_epoch",
            60, minimum_lr=1e-6, warmup_units=0 if is_k1 else 4),
        "final-ema", "torch-pass-randperm", 512,
        data.target_mean_eV, data.target_std_eV, ema_decay=.999,
        torch_version="2.7.1", optimizer="k1-muon-adamw-fp32-v1" if name == "k1_muon" else "adamw")
    real_policy = family_training_kernel.mode_policy
    def policy(family, mode):
        selected = real_policy(family, mode)
        return replace(selected, prepare_batch=None, extra_batch_fields=()) if is_original else selected

    tuning = ExecutionTuning(cpu_threads=4, training_workers=0, independent_models=1, total_cpu_budget=4)
    result = {"parameters": None, "recipe": recipe.to_dict(), "passes": []}
    with patch.object(family_training_kernel, "mode_policy", policy), patch.object(
            cutlass_gt, "CutlassGT2026", frozen.CutlassGT2026 if is_original else cutlass_gt.CutlassGT2026):
        kernel = FamilyKernel(recipe, initial, device="cuda:0")
        loaders = FamilyLoaders(recipe, data, tuning)
        result["parameters"] = sum(p.numel() for p in kernel.model.parameters())
        if name == "cutlass_prepared":
            result["parity"] = check_prepared(frozen, loaders, kernel)
        configure_fp32_determinism(42)

        def finished(progress, metrics):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            result["passes"].append({"optimizer_steps": progress.optimizer_step,
                "presentations": progress.sample_presentations, "cumulative_seconds": elapsed,
                "metrics": metrics})
            print(f"{name} pass {progress.pass_index}: {elapsed:.2f} s cumulative", flush=True)

        session = FamilyTrainingSession(kernel, loaders,
            checkpoint=lambda progress, state: atomic_torch_save(out / f"{name}_last.pt", state),
            selected=lambda progress, weights, state, evaluation: atomic_torch_save(out / f"{name}_ema.pt", state),
            pass_finished=finished)
        try:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            progress = session.run()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            if progress.optimizer_step != steps or progress.status != "complete":
                raise ValueError("Unexpected training exposure")
            state = session.state_dict()
            result.update(seconds=seconds, presentations=progress.sample_presentations,
                ms_per_update=seconds * 1000 / steps, molecules_per_second=progress.sample_presentations / seconds,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                state_sha256={k: tree_digest(state[k]) for k in ("model", "optimizer", "ema", "scheduler", "rng_state")},
                last_gradient_sha256=tree_digest({k: p.grad for k, p in kernel.model.named_parameters()}),
                checkpoint_file_sha256=sha256_file(out / f"{name}_last.pt"))
        finally:
            session.close()
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runtime = configure_fp32_determinism(42)
    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    selection = DatasetSelection("pcqm_fixed_100k_v1/manifest.json", MANIFEST, False)
    data = load_training_data(args.data_root, selection)
    # The first trial must not pay for filling PyG's process-local graph cache.
    for index in range(len(data.train)):
        data.train[index]
    frozen = frozen_module()
    report = {"runtime": runtime, "data_sha256": MANIFEST, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "source_commit": SOURCE, "data_cache_warmed": True,
        "candidate_source_sha256": sha256_file(Path(cutlass_gt.__file__)),
        "benchmark_source_sha256": sha256_file(Path(__file__)), "variants": {}}
    for name in args.variants:
        print(f"Starting {name} on one RTX 5060", flush=True)
        report["variants"][name] = run_trial(name, frozen, data, selection, args.out, args.passes)
        report["measured_process_seconds"] = time.perf_counter() - started
        atomic_json(args.out / "result.json", report)
    variants = report["variants"]
    if "cutlass_original" in variants and "cutlass_prepared" in variants:
        original, prepared = (variants[k] for k in VARIANTS[:2])
        report["endpoint_bitwise"] = (
            original["state_sha256"] == prepared["state_sha256"]
            and original["last_gradient_sha256"] == prepared["last_gradient_sha256"]
            and [p["metrics"] for p in original["passes"]] == [p["metrics"] for p in prepared["passes"]])
        atomic_json(args.out / "result.json", report)
        if not report["endpoint_bitwise"]:
            raise SystemExit("CutlassGT end-to-end state mismatch")


if __name__ == "__main__":
    main()
