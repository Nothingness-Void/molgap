"""Time the owners' real optimizer step (to_device + loss + backward + clip + AdamW + EMA) for M1, M2 and C1.

Modes: old (unchanged code), new (fast forward, eager), compile (torch.compile dynamic), compile_fp16, new_fp16,
old_repeat (drift check). --parity first runs equivalence.py on the GPU with the real compiler (needs --m1/--m2).
Each mode: fresh model from the same seed, one full pass over the 500K size-sorted batches in shuffled order (compile
and, in fast modes, shortest paths happen there), then --sweeps timed passes. --batches N takes N batches spread over
the pass instead. M1/M2 batches are prebuilt as in production; C1 builds them inside the loop as in production.
compiled_graphs_after_warmup counts recompiles after the first pass.
Accuracy is not measured; no checkpoint is written. Writes timing.json after every mode. --rows-prefix is a local
smoke on 1,000 rows (unrealistic padding, not for numbers).
"""
import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206"))]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine  # noqa: E402
import equivalence  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
import stage1_train  # noqa: E402
import stage2_train  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort, to_device  # noqa: E402

# mode -> (fast forward on, compile backend, fp16)
MODES = {"old": (False, None, False), "new": (True, None, False), "compile": (True, "inductor", False),
         "compile_fp16": (True, "inductor", True), "new_fp16": (True, None, True), "old_repeat": (False, None, False)}
DEFAULT_MODES = "old,new,compile,compile_fp16"


def build(stage, norm, out):
    torch.manual_seed(42)
    if stage == "m1":
        cfg = engine.load_config("stage1")
        task = stage1_train.Stage1Task("M1_molmean", [], None)
        return engine.Engine(task, cfg, out)
    if stage == "m2":
        cfg = dict(engine.load_config("stage2"), noise_sigma=stage2_train.ARMS["M2_sigma015"])
        return engine.Engine(stage2_train.Stage2Task(cfg, norm, [], arm="M2_sigma015"), cfg, out)
    cfg = exrbf_train.train_config()
    task = exrbf_train.ExpectedTask(cfg, norm, [], TGTNet("m1").cuda(), TGTNet("m2").cuda(), exrbf_train.ARMS[0], {}, None)
    return exrbf_train.ExpectedEngine(task, cfg, out)


def measure(stage, mode, cohort, chosen, norm, args):
    fast, backend, fp16 = MODES[mode]
    fast_backbone.disable()
    if fast:
        fast_backbone.enable(backend, fp16)
    out = args.out / "scratch" / f"{stage}_{mode}"
    shutil.rmtree(out, ignore_errors=True)
    runner = build(stage, norm, out)
    runner.model.train()
    make = lambda rows: cohort.make_batch(rows)  # noqa: E731  # looked up late: enable() patches the class
    prebuilt = None if stage == "c1" else [make(rows) for rows in chosen]
    build_seconds = 0.0

    def sweep(number):
        nonlocal build_seconds
        losses = []
        for index, at in enumerate(np.random.default_rng(42 + number).permutation(len(chosen))):
            rows = chosen[at]
            if prebuilt is None:
                began = time.perf_counter()
                cpu = make(rows)
                build_seconds += time.perf_counter() - began
            else:
                cpu = prebuilt[at]
            loss, _, _ = runner.step(to_device(cpu), rows, 0, index, number * len(chosen) + index)
            losses.append(loss)
        return losses

    torch.cuda.reset_peak_memory_stats()
    compiled_before = fast_backbone.compile_count()
    torch.cuda.synchronize()
    began = time.perf_counter()
    sweep(0)
    torch.cuda.synchronize()
    warm = time.perf_counter() - began
    warm_graphs = fast_backbone.compile_count() - compiled_before
    build_seconds = 0.0
    began = time.perf_counter()
    for number in range(1, args.sweeps + 1):
        losses = sweep(number)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    steps = args.sweeps * len(chosen)
    record = dict(stage=stage, mode=mode, status="ok", ms_per_step=1000 * seconds / steps,
                  batch_build_ms_per_step=1000 * build_seconds / steps, first_pass_ms_per_step=1000 * warm / len(chosen),
                  compiled_graphs_warmup=warm_graphs,
                  compiled_graphs_after_warmup=fast_backbone.compile_count() - compiled_before - warm_graphs,
                  peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
                  mean_loss_last_sweep=float(torch.stack(losses).mean()))
    if fp16:
        record.update(fp16_skipped_steps=runner.skipped, fp16_steps=runner.scaled_steps)
        if args.rows_prefix:  # smoke: the scaler state must survive a checkpoint round trip
            scale, count = runner.scaler.get_scale(), runner.scaled_steps
            engine.atomic_torch_save(runner.state(), runner.last)
            resumed = build(stage, norm, out)
            if (resumed.scaler.get_scale(), resumed.scaled_steps) != (scale, count):
                raise RuntimeError("FP16 scaler state was not restored on resume")
            record.update(scaler_resume_ok=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--stages", default="m1,m2,c1")
    parser.add_argument("--modes", default=DEFAULT_MODES, help=f"comma list of {','.join(MODES)}")
    parser.add_argument("--batches", type=int, default=0, help="0: every batch of the pass")
    parser.add_argument("--sweeps", type=int, default=1, help="timed passes after the first one")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rows-prefix", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    stages, modes = args.stages.split(","), args.modes.split(",")
    if set(modes) - set(MODES) or set(stages) - {"m1", "m2", "c1"}:
        parser.error("unknown stage or mode")
    fast_backbone.supply_registered_seed()
    rt.configure_precision("fp32")
    if args.parity:
        data = [x for key in (*engine.LOCAL, "m1", "m2")
                for x in ("--" + key.replace("_", "-"), str(getattr(args, key.replace("-", "_"))))]
        from torch._inductor import config as inductor_config
        inductor_config.fallback_random = True  # compiled dropout then draws as eager, so train mode is comparable
        try:
            code = equivalence.main([*data, "--device", "cuda", "--compile-backend", "inductor", "--amp",
                                     "--out", str(args.out / "parity.json")])
            print(f"PARITY exit={code}", flush=True)
        except Exception:  # the timing numbers are still wanted
            traceback.print_exc()
        inductor_config.fallback_random = False  # the timed modes use the compiler's own dropout

    shards = rt.load_shards(args)
    cohort = (rt.VerificationPrefix(args.fixed, shards, "train") if args.rows_prefix
              else Cohort(args.fixed, shards, "train"))
    norm = rt.normalization(cohort)
    ordered = rt.Batches(cohort, args.batch_size, 42).rows
    wanted = min(args.batches or len(ordered), len(ordered))
    chosen = [ordered[i] for i in np.unique(np.linspace(0, len(ordered) - 1, wanted).round().astype(int))]

    header = dict(platform=rt.hardware(), batch_size=args.batch_size, batches=len(chosen), sweeps=args.sweeps,
                  rows_prefix=args.rows_prefix)
    records = []
    for stage in stages:
        for mode in modes:
            try:
                records.append(measure(stage, mode, cohort, chosen, norm, args))
            except Exception as error:  # a mode that cannot run (compile, OOM) must not lose the others
                traceback.print_exc()
                records.append(dict(stage=stage, mode=mode, status="error", error=f"{type(error).__name__}: {error}"[:600]))
            torch.cuda.empty_cache()
            old = next((r for r in records if r["stage"] == stage and r["mode"] == "old" and r["status"] == "ok"), None)
            for r in records:
                if old and r["stage"] == stage and r["status"] == "ok":
                    r["speedup_vs_old"] = old["ms_per_step"] / r["ms_per_step"]
            engine.atomic_json_write(dict(header, records=records), args.out / "timing.json")
            print("TIMING " + json.dumps(records[-1]), flush=True)
    shutil.rmtree(args.out / "scratch", ignore_errors=True)
    return 0 if all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
