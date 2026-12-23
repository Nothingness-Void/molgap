"""Step time of the half-size front (8 layers x 216, DistanceNet('half')) against the full M1, on the owner's step.

Variants as stage:mode, stage m1 (full front) or half; mode as in timing.py. Method is timing.py's: batch 256, the same
--batches spread over the 500K size-sorted pass, one warm-up sweep (compiles there), one timed sweep. --check first
compares one-step loss and gradients of the half shape, dropout off: compiled FP32 and FP16 against eager FP32.
Writes half.json after every step. Timing only: no accuracy claim. --rows-prefix is a local smoke on 1,000 rows.
"""
import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206")),
                str(HERE.with_name("pcqm_stage1_ceiling_push_20261211"))]

import timing  # noqa: E402  # imports engine before torch and puts the neural-dist folder and src on sys.path

import torch  # noqa: E402

import arms  # noqa: E402
import engine  # noqa: E402
import fast_backbone  # noqa: E402
import fp16_check  # noqa: E402
import runtime as rt  # noqa: E402
import stage1_train  # noqa: E402
from molgap.gptrans import DropPath  # noqa: E402
from sidecar import Cohort, to_device  # noqa: E402

VARIANTS = "m1:old,half:old,half:compile,half:compile_fp16,m1:compile_fp16"
BUILT = {}
full_build = timing.build


def build(stage, norm, out):
    torch.manual_seed(42)
    if stage == "half":
        cfg = engine.load_config("stage1")
        task = stage1_train.Stage1Task("M1_molmean", [], None)
        task.model = arms.CompactTGTNet(*arms.COMPACT_SHAPES["half"]).cuda()
        runner = engine.Engine(task, cfg, out)
    else:
        runner = full_build(stage, norm, out)
    model = runner.model
    BUILT.update(parameters=sum(p.numel() for p in model.parameters()), layers=len(model.backbone.blocks),
                 node_channels=model.backbone.blocks[0].message[0].weight.shape[1] // 2 - model.backbone.pair_channels // 2,
                 forward=type(model).forward.__module__)
    return runner


def graph_breaks():
    return int(sum(torch._dynamo.utils.counters["graph_break"].values()))


def check(cohort, rows, norm, out):
    """Half shape, dropout and drop path off: one-step loss and gradients against eager FP32."""
    result, first = {}, None
    for mode in ("old", "compile", "compile_fp16"):
        fast, backend, fp16 = timing.MODES[mode]
        fast_backbone.disable()
        if fast:
            fast_backbone.enable(backend, fp16)
        breaks, graphs = graph_breaks(), fast_backbone.compile_count()
        shutil.rmtree(out / "scratch" / f"check_{mode}", ignore_errors=True)
        runner = build("half", norm, out / "scratch" / f"check_{mode}")
        for module in runner.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            if isinstance(module, DropPath):
                module.probability = 0.0
        runner.model.train()
        loss, grads, scale = fp16_check.gradients(runner, to_device(cohort.make_batch(rows)), rows, fp16)
        if mode == "old":
            first = loss, grads
            result[mode] = dict(loss=loss, unused_gradients=sum(g is None for g in grads.values()), **BUILT)
        else:
            result[mode] = dict(fp16_check.compare(first[1], grads), loss=loss, loss_diff=loss - first[0], scale=scale,
                                graphs=fast_backbone.compile_count() - graphs, graph_breaks=graph_breaks() - breaks,
                                **BUILT)
        print("CHECK", mode, json.dumps(result[mode]), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--variants", default=VARIANTS)
    parser.add_argument("--batches", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rows-prefix", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.sweeps = 1
    args.out.mkdir(parents=True, exist_ok=True)
    timing.build = build
    fast_backbone.supply_registered_seed()
    rt.configure_precision("fp32")
    shards = rt.load_shards(args)
    cohort = (rt.VerificationPrefix(args.fixed, shards, "train") if args.rows_prefix
              else Cohort(args.fixed, shards, "train"))
    norm = rt.normalization(cohort)
    ordered = rt.Batches(cohort, args.batch_size, 42).rows
    wanted = min(args.batches, len(ordered))
    chosen = [ordered[i] for i in timing.np.unique(timing.np.linspace(0, len(ordered) - 1, wanted).round().astype(int))]
    result = dict(platform=engine.preflight(), batch_size=args.batch_size, batches=len(chosen),
                  batches_per_pass=len(ordered), rows_prefix=args.rows_prefix, records=[])
    save = lambda: (args.out / "half.json").write_text(json.dumps(result, indent=1), encoding="utf-8")  # noqa: E731
    failed = False
    if args.check:
        try:
            result["check"] = check(cohort, chosen[len(chosen) // 2], norm, args.out)
        except Exception as error:  # the timing numbers are still wanted
            traceback.print_exc()
            result["check"], failed = dict(error=f"{type(error).__name__}: {str(error)[:600]}"), True
        save()
    for variant in args.variants.split(","):
        stage, mode = variant.split(":")
        breaks = graph_breaks()
        try:
            record = timing.measure(stage, mode, cohort, chosen, norm, args)
            record.update(graph_breaks=graph_breaks() - breaks, **BUILT)
        except Exception as error:
            traceback.print_exc()
            record, failed = dict(stage=stage, mode=mode, status="error",
                                  error=f"{type(error).__name__}: {str(error)[:600]}"), True
        result["records"].append(record)
        print("TIMING " + json.dumps(record), flush=True)
        save()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
