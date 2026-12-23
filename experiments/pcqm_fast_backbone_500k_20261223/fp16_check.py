"""Does compiled FP16 train like eager FP32? One-step unscaled gradients, then a short loss curve, for M2 and C1.

Real accepted M1/M2 weights, dropout and drop path set to 0, M2 noise fixed by step, the same 1,000-row prefix batches
in the same order. Modes: old (original code, eager FP32, the reference), old_repeat (noise floor), compile (FP32),
compile_fp16 (GradScaler, as fast_run --compile --fp16). The curve uses the owners' real optimizer step.
--scale sets the scaler's first scale for the curve (default: GradScaler's 65536). Without "old" in --modes, curves
are compared against --reference, an earlier result.json.
--parity then reruns equivalence.py with torch._inductor.config.fallback_random, so compiled dropout draws as eager.
Run through platforms/local/local_sched.py with a Python that can compile.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206"))]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import torch  # noqa: E402

import engine  # noqa: E402
import equivalence  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
import stage2_train  # noqa: E402
from molgap.gptrans import DropPath  # noqa: E402
from sidecar import to_device  # noqa: E402

MODES = {"old": (False, None, False), "old_repeat": (False, None, False), "compile": (True, "inductor", False),
         "compile_fp16": (True, "inductor", True)}


def build(stage, norm, out, args):
    torch.manual_seed(42)
    if stage == "m2":
        cfg = dict(engine.load_config("stage2"), noise_sigma=stage2_train.ARMS["M2_sigma015"])
        runner = engine.Engine(stage2_train.Stage2Task(cfg, norm, [], arm="M2_sigma015"), cfg, out)
        runner.model.load_state_dict(torch.load(args.m2, map_location="cpu", weights_only=False)["model"], strict=True)
        nets = [runner.model]
    else:
        front = equivalence.load("m1", args.m1, "cuda")
        cfg = exrbf_train.train_config()
        task = exrbf_train.ExpectedTask(cfg, norm, [], front, equivalence.load("m2", args.m2, "cuda"),
                                        exrbf_train.ARMS[0], {}, None)
        runner = exrbf_train.ExpectedEngine(task, cfg, out)
        nets = [front, runner.model]
    for net in nets:
        for module in net.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            if isinstance(module, DropPath):
                module.probability = 0.0
    runner.model.train()
    return runner


def gradients(runner, batch, rows, fp16):
    """Unscaled gradients of step 0; FP16 halves the scaler's scale until nothing overflows."""
    scale = 65536.0
    while True:
        runner.optimizer.zero_grad(set_to_none=True)
        loss, _ = runner.task.loss(batch, rows, 0)
        if fp16:
            scaler = torch.amp.GradScaler("cuda", init_scale=scale)
            scaler.scale(loss).backward()
            scaler.unscale_(runner.optimizer)
        else:
            loss.backward()
        grads = {n: None if p.grad is None else p.grad.detach().double().cpu() for n, p in runner.model.named_parameters()}
        if not fp16 or all(torch.isfinite(g).all() for g in grads.values() if g is not None) or scale < 2:
            return float(loss.detach()), grads, scale if fp16 else None
        scale /= 2


def compare(reference, grads):
    mismatch = sorted(n for n in reference if (reference[n] is None) != (grads[n] is None))
    shared = [n for n in reference if reference[n] is not None and grads[n] is not None]
    a = torch.cat([reference[n].flatten() for n in shared])
    b = torch.cat([grads[n].flatten() for n in shared])
    floor = 1e-3 * max(float(reference[n].norm()) for n in shared)
    relative = {n: float((grads[n] - reference[n]).norm() / reference[n].norm()) for n in shared
                if float(reference[n].norm()) > floor}
    worst = max(relative, key=relative.get)
    return dict(relative_global=float((b - a).norm() / a.norm()), cosine=float(a @ b / (a.norm() * b.norm())),
                norm_ratio=float(b.norm() / a.norm()), worst_parameter=worst, worst_relative=relative[worst],
                median_parameter_relative=float(torch.tensor(list(relative.values())).median()),
                none_mismatch=mismatch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--stages", default="m2,c1")
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--scale", type=float, help="first GradScaler scale of the curve")
    parser.add_argument("--reference", type=Path, help="result.json holding the old curve")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    fast_backbone.supply_registered_seed()
    rt.configure_precision("fp32")
    cohort = rt.VerificationPrefix(args.fixed, rt.load_shards(args), "train")
    norm = rt.normalization(cohort)
    batches = rt.Batches(cohort, args.batch_size, 42)
    result = {}
    for stage in args.stages.split(","):
        first, curves = {}, {}
        report = result[stage] = dict(batches=len(batches), steps=args.steps, gradient={}, curve={})
        if args.reference:
            stored = json.loads(args.reference.read_text(encoding="utf-8"))[stage]
            report["curve"]["old"], report["loss_step0"] = stored["curve"]["old"], stored["loss_step0"]
            curves["old"] = stored["curve"]["old"]["loss"]
        for mode in args.modes.split(","):
            fast, backend, fp16 = MODES[mode]
            fast_backbone.disable()
            if fast:
                fast_backbone.enable(backend, fp16)
            out = args.out / "scratch" / f"{stage}_{mode}"
            shutil.rmtree(out, ignore_errors=True)
            runner = build(stage, norm, out, args)
            rows = batches.rows[0]
            loss, grads, scale = gradients(runner, to_device(cohort.make_batch(rows)), rows, fp16)
            first[mode] = grads
            if mode != "old" and "old" in first:
                report["gradient"][mode] = dict(compare(first["old"], grads), loss_diff=loss - report["loss_step0"],
                                                scale=scale)
                print("GRAD", stage, mode, json.dumps(report["gradient"][mode]), flush=True)
            elif mode == "old":
                report["loss_step0"] = loss
            if fp16 and args.scale:
                runner.scaler = torch.amp.GradScaler("cuda", init_scale=args.scale)
                runner.skipped, runner.scaled_steps = 0, 0
            curve, skipped_at = [], []
            for step in range(args.steps):
                rows = batches.rows[step % len(batches)]
                before = runner.__dict__.get("skipped", 0)
                value, _, _ = runner.step(to_device(cohort.make_batch(rows)), rows, 0, step % len(batches), step)
                curve.append(float(value))
                if runner.__dict__.get("skipped", 0) != before:
                    skipped_at.append(step + 1)
            curves[mode] = curve
            tail = sum(curve[-len(batches):]) / len(batches)
            entry = report["curve"][mode] = dict(
                at={str(k): curve[k - 1] for k in (1, 5, 10, 20, 30, args.steps) if k <= len(curve)},
                last_pass_mean=tail, loss=curve)
            if mode != "old":
                gaps = [abs(x - y) for x, y in zip(curve, curves["old"])]
                entry.update(max_abs_diff=max(gaps), mean_abs_diff=sum(gaps) / len(gaps),
                             last_pass_mean_diff=tail - report["curve"]["old"]["last_pass_mean"])
            if fp16:
                entry.update(skipped=runner.skipped, skipped_at=skipped_at, scaler_steps=runner.scaled_steps,
                             final_scale=runner.scaler.get_scale())
            print("CURVE", stage, mode, json.dumps({k: v for k, v in entry.items() if k != "loss"}), flush=True)
            (args.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.parity:
        fast_backbone.disable()
        available = hasattr(torch._inductor.config, "fallback_random")
        if available:
            torch._inductor.config.fallback_random = True
        data = [x for key in (*engine.LOCAL, "m1", "m2")
                for x in ("--" + key.replace("_", "-"), str(getattr(args, key.replace("-", "_"))))]
        equivalence.main([*data, "--device", "cuda", "--compile-backend", "inductor",
                          "--out", str(args.out / "parity_fallback_random.json")])
        summary = json.loads((args.out / "parity_fallback_random.json").read_text(encoding="utf-8"))["summary"]
        result["parity_fallback_random"] = dict(available=available, compiled=summary["compiled"])
        (args.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
