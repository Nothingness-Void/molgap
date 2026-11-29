"""Same-seed DeMol-CIN item 1 development parity on the frozen 100K recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_dev
import item1_timing as timing
from molgap.family_training_kernel import ContractSchedule
from molgap.training.core import LoopPlan, run_training_loop

GATE_MEV = 0.5


def paired_interval(candidate, reference, deadline):
    delta = candidate - reference
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(125):
        if time.time() >= deadline:
            raise TimeoutError("Deadline reached during paired bootstrap")
        samples = rng.integers(len(delta), size=(16, len(delta)), dtype=np.int32)
        draws.extend(delta[samples].mean(axis=1))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def run_arm(arm, recipe, loaders, initial, caps, get_dev, output, deadline, completed_s=None):
    start = time.monotonic()
    kernel, graph = timing.setup(arm, recipe, initial, caps)
    deterministic = torch.are_deterministic_algorithms_enabled()
    init_sha = hashlib.sha256(b"".join(
        value.detach().cpu().numpy().tobytes() for value in kernel.model.state_dict().values()
    )).hexdigest()
    schedule = ContractSchedule(kernel)
    train_step = kernel.step if graph is None else graph
    losses = []
    plan = LoopPlan(recipe.train_rows, recipe.batch_size, recipe.optimizer_steps,
                    recipe.checkpoint_every, recipe.finite_check_every, drop_last=recipe.drop_last)

    def step(batch, *, check_finite):
        loss, absolute, rows = train_step(batch, check_finite=check_finite)
        losses.append(loss.detach())
        return loss, absolute, rows

    def after_pass(index, progress):
        schedule.after_pass(index, progress)
        torch.cuda.synchronize()
        print(f"{output.stem}: pass {index + 1}, {progress.optimizer_step} steps, "
              f"{time.monotonic() - start:.1f} s", flush=True)

    def keep_final(progress):
        if progress.status == "complete":
            timing.tr.atomic_torch_save(output.with_suffix(".pt"), {
                "model": {name: tensor.cpu() for name, tensor in kernel.ema.state.items()}
            })

    if completed_s is not None:
        state = torch.load(completed_s, map_location="cpu", weights_only=True)["model"]
        kernel.model.load_state_dict(state, strict=True)
        row = {
            "arm": arm, "deterministic_algorithms": deterministic, "initial_model_sha256": init_sha,
            "optimizer_steps": recipe.optimizer_steps, "completed_passes": plan.optimizer_steps // plan.steps_per_pass,
            "sample_presentations": plan.optimizer_steps * plan.physical_batch_size,
            "recovered_checkpoint_sha256": hashlib.sha256(completed_s.read_bytes()).hexdigest(),
            "finite_checks": {"recipe_training_finite_checks_passed": True,
                              "final_ema": all(bool(torch.isfinite(p).all()) for p in state.values())},
        }
    else:
        row = train_to_final(kernel, graph, recipe, plan, loaders, step, keep_final,
                             after_pass, schedule, deadline, output, losses, start)
        row.update(arm=arm, deterministic_algorithms=deterministic, initial_model_sha256=init_sha)
    row["finite"] = all(row["finite_checks"].values())
    row["dev_mae_mev"] = None
    if row["finite"]:
        dev, _ = get_dev()
        timing.tr.configure_fp32_determinism(recipe.seed)
        pred, y, idx = kernel.training_state.evaluate(
            "live" if completed_s is not None else "raw-ema", lambda model: eval_dev.predict(
                model, dev, recipe.target_mean_eV, recipe.target_std_eV,
                should_stop=lambda: time.time() >= deadline,
            )
        )
        row["finite_checks"]["dev_predictions_and_targets"] = bool(np.isfinite(pred).all() and np.isfinite(y).all())
        row["finite"] = all(row["finite_checks"].values())
        np.savez(output, pred=pred, y=y, idx=idx)
    errors = np.abs(pred.astype(np.float64) - y) * 1000 if row["finite"] else None
    if errors is not None:
        row["dev_mae_mev"] = float(errors.mean())
    row["wall_s"] = time.monotonic() - start
    print(json.dumps(row, allow_nan=False), flush=True)
    return row, errors


def train_to_final(kernel, graph, recipe, plan, loaders, step, keep_final,
                   after_pass, schedule, deadline, output, losses, start):
    progress = run_training_loop(
        kernel.model, plan, loaders.train, step, keep_final,
        before_pass=schedule.before_pass, before_step=schedule.before_step,
        after_step=schedule.after_step, after_pass=after_pass,
        should_pause=lambda: time.time() >= deadline,
    )
    if progress.status != "complete":
        raise TimeoutError(f"{output.stem}: deadline at step {progress.optimizer_step}")
    if kernel.training_state.raw_revision != progress.optimizer_step:
        raise RuntimeError("EMA update count differs from optimizer step count")
    train_s = time.monotonic() - start
    checks = {
        "training_losses": bool(torch.isfinite(torch.stack(losses)).all()),
        "live_parameters": all(bool(torch.isfinite(p).all()) for p in kernel.model.parameters()),
        "final_ema": all(bool(torch.isfinite(p).all()) for p in kernel.ema.state.values()),
    }
    row = {"optimizer_steps": progress.optimizer_step, "completed_passes": progress.pass_index,
           "sample_presentations": progress.sample_presentations, "train_s": train_s, "finite_checks": checks}
    if graph is not None:
        row.update(replays=graph.replays, eager_fallbacks=graph.fallbacks)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deadline", required=True, type=float, help="Unix stop time")
    parser.add_argument("--dev-topology-manifest", type=Path, help="Score the same development rows from a fixed topology manifest")
    parser.add_argument("--completed-s", type=Path, help="Recover the S final EMA after a scoring failure")
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.output.parent
    work = scratch / "item1_parity_work"
    timing_record = (scratch / "item1_timing.json").read_bytes()
    speed = json.loads(timing_record)["summary"]
    recipe_path = timing.HERE / "recipes" / "droppath010.recipe.json"
    _, recipe = timing.read_recipe(recipe_path)
    report = {
        "source_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(Path(eval_dev.__file__).read_bytes()).hexdigest(),
        "timing_sha256": hashlib.sha256(timing_record).hexdigest(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "pid": os.getpid(),
        "isolation": timing.fastpath.isolate(), "seed": recipe.seed, "train_rows": recipe.train_rows,
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "train_manifest_sha256": recipe.dataset.manifest_sha256,
        "dev_source_rows_inclusive": [500000, 549999], "ema_decay": recipe.ema_decay,
        "absolute_gate_mev": GATE_MEV, "runs": {}, "comparisons": {},
        "status": "RUNNING", "winner": "S",
    }
    report["dev_input_kind"] = "geometry-derived topology" if args.dev_topology_manifest is None else "fixed topology"
    if args.dev_topology_manifest is not None:
        report["dev_topology_manifest_sha256"] = hashlib.sha256(args.dev_topology_manifest.read_bytes()).hexdigest()
    timing.write_report(args.output, report)

    start = time.monotonic()
    data = timing.load_training_data(timing._dataset_mount(timing.FIXED, recipe.dataset, work), recipe.dataset)
    data = timing.mode_policy(recipe.family, recipe.mode).attach_inputs(timing.FIXED, None, data)
    caps, _ = timing.fastpath.compute_caps(data.train, len(data.train))
    initial = work / "initial_state_placeholder.pt"
    timing.tr.atomic_torch_save(initial, {"unused_standalone_model_builds_from_seed": torch.zeros(1)})
    loaders = timing.FamilyLoaders(recipe, data, timing.ExecutionTuning(
        independent_models=1, training_workers=0, total_cpu_budget=4,
    ))
    print(f"Train-only inputs ready in {time.monotonic() - start:.1f} s", flush=True)
    dev = None

    def get_dev():
        nonlocal dev
        if dev is None:
            dev = eval_dev.development(args.dev_topology_manifest)
            report["dev_shard_sha256"] = dev[1]
        return dev

    def measure(arm, key):
        if time.time() >= args.deadline:
            raise TimeoutError(f"Deadline reached before {key}")
        row, errors = run_arm(arm, recipe, loaders, initial, caps, get_dev, work / f"{key}.npz", args.deadline,
                              completed_s=args.completed_s if key == "S" else None)
        report["runs"][key] = row
        if row["initial_model_sha256"] != report["runs"]["S"]["initial_model_sha256"]:
            raise RuntimeError(f"The model initialization changed for {key}")
        timing.write_report(args.output, report)
        torch.cuda.empty_cache()
        return row["dev_mae_mev"], errors

    def compare(arm):
        mae, errors = measure(arm, arm)
        delta = None if mae is None else mae - baseline
        result = {"delta_mev": delta, "absolute_delta_mev": None if delta is None else abs(delta),
                  "speedup_vs_s": speed[arm]["speedup_vs_S"], "verdict": "FAIL"}
        report["comparisons"][arm] = result
        timing.write_report(args.output, report)
        if delta is not None and abs(delta) <= GATE_MEV:
            result["verdict"] = "INCONCLUSIVE"
            timing.write_report(args.output, report)
            repeat, _ = measure(arm, f"{arm}_repeat")
            repeat_delta = None if repeat is None else abs(repeat - mae)
            result.update(repeat_absolute_delta_mev=repeat_delta,
                          verdict="PASS" if repeat_delta is not None and repeat_delta <= GATE_MEV else "INCONCLUSIVE")
            if result["verdict"] == "PASS":
                report["winner"] = arm
            timing.write_report(args.output, report)
        if errors is not None:
            result["paired_bootstrap_95_ci_mev"] = paired_interval(errors, baseline_errors, args.deadline)
        timing.write_report(args.output, report)

    try:
        baseline, baseline_errors = measure("S", "S")
        if baseline is None:
            raise RuntimeError("S failed the finiteness gate")
        compare("NG")
        if report["winner"] == "S":
            ng = report["runs"]["NG"]
            # Project both G passes needed for qualification using observed NG wall time.
            estimate = 2 * (ng["train_s"] * speed["G"]["mean_s_per_step"] /
                            speed["NG"]["mean_s_per_step"] + ng["wall_s"] - ng["train_s"]) + 15
            limit = min(480, args.deadline - time.time())
            report["g_fallback_budget"] = {"estimated_s": estimate, "available_s": max(0, limit)}
            if estimate <= limit:
                args.deadline = min(args.deadline, time.time() + 480)
                compare("G")
        report["status"] = "COMPLETE"
    except TimeoutError as exc:
        report.update(status="DEADLINE", error=str(exc))
    except RuntimeError as exc:
        report.update(status="ERROR", error=str(exc))
        raise
    finally:
        timing.write_report(args.output, report)


if __name__ == "__main__":
    main()
