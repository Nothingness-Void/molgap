"""Run one stage of the chain into --out. Exit: 0 done, 2 paused at a pass boundary (rerun the same command).

  --stage pretrain                 M2, 50 passes
  --stage front                    M1, 35 passes (--set half=true passes=60 for the 3.0M front)
  --stage back --front F --pretrained M2   C1, 20 passes; F and M2 are final_ema.pt files of the two stages above

--set KEY=VALUE overrides any recipe value (seed, init_seed, passes, lambda_denoise, ...); it is part of the
checkpoint identity. --polar-h adds explicit N-H/O-H/S-H nodes (front and pretrain must have had them too).
--compile inductor|aot_eager|eager switches to the ported forward.

Start it from an experiment script (ARCHITECTURE.md) or directly:
  python platforms/local/run.py --module molgap.front_back.run -- --stage ... --out ...
A wrong command line exits 1 with the reason; it never looks like a pause (2) or a success (0).
"""
if not __package__:
    raise SystemExit("NOTHING RAN: this file cannot be started by its path.\n  Use: python platforms/local/run.py --module molgap.front_back.run -- --stage pretrain|front|back --out DIR"
                     "\n  or an experiment script that calls molgap.front_back.run.main() (example in ARCHITECTURE.md)")

import argparse
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch

from molgap.training_reproducibility import sha256_file

from . import fast
from .data import LOCAL, Batches, Cohort, add_polar_h, load_polar_h, sidecar_shards
from .engine import Engine
from .model import load
from .tasks import TASKS

BASE = dict(seed=42, init_seed=42, batch_size=256, lr=1e-3, min_lr=1e-6, weight_decay=0.05, ema=0.999, clip=1.0,
            warmup=4, precision="fp32", lr_schedule="cosine", lambda_end=None, micro_width_threshold=0)
STAGES = dict(
    pretrain=dict(passes=50, lambda_denoise=1.0, noise_sigma=0.15, noise_nu=1.0, noise_normalize=True),
    front=dict(passes=35, half=False),
    back=dict(passes=20, lr=0.000275, warmup=0, lambda_denoise=0.5))


def config(stage, overrides=None):
    cfg = dict(BASE, **STAGES[stage])
    unknown = set(overrides or {}) - set(cfg)
    if unknown:
        raise ValueError(f"--set {sorted(unknown)} is not a recipe value of stage {stage}; it has: {sorted(cfg)}")
    cfg.update(overrides or {})
    if cfg["passes"] < 1:
        raise ValueError(f"passes={cfg['passes']}: nothing would be trained; give at least 1")
    if cfg["lambda_end"] is not None and "lambda_denoise" not in cfg:
        raise ValueError(f"lambda_end has no effect in stage {stage}: it has no lambda_denoise")
    if cfg["warmup"] >= cfg["passes"]:  # short smoke schedules keep a cosine tail
        cfg["warmup"] = max(cfg["passes"] // 2, 1)
    return cfg


def run(stage, out, *, task=None, overrides=None, data=None, front=None, pretrained=None, polar_h=None, compile=None,
        fast_mode=False, compile_cache=None, triton_epilogue=False,
        rows=None, dev_rows=None, wall_seconds=0, deterministic=False, ready_file=None, device="cuda"):
    """Returns 0 when complete, 2 when paused. task: a subclass of the stage's task; overrides: recipe values.

    fast_mode=True (--fast) activates the verified Speed-v6 optimal stack on CUDA: FP16+FP32 guards, Op1 zero-break
    Triton pair epilogue (Linux), FrozenM1UltraFP16 (back), width>=24 micro-batching, and persistent compile cache.
    """
    if triton_epilogue and not fast.HAS_TRITON:
        raise RuntimeError(f"--triton-epilogue needs Triton, which does not load here: {fast.TRITON_ERROR}. Drop the flag, or use --fast, which falls back")
    if fast_mode and device == "cpu":
        raise ValueError("--fast needs a GPU; drop it for a CPU run")
    ov = dict(overrides or {})
    if fast_mode:
        ov.setdefault("precision", "fp16")
        ov.setdefault("micro_width_threshold", 24)
        triton_epilogue = True
        if compile is None:
            compile = "inductor" if fast.HAS_TRITON else "eager"
        if compile_cache is None and compile == "inductor":
            compile_cache = Path(out) / ".compile_cache"
    cfg = config(stage, ov)
    print(f"START stage={stage} out={out} passes={cfg['passes']} seed={cfg['seed']} precision={cfg['precision']} compile={compile or 'off'} fast={fast_mode} "
          f"triton={'on' if fast.HAS_TRITON and triton_epilogue else 'off'}" + (f" (Triton does not load: {fast.TRITON_ERROR})" if triton_epilogue and not fast.HAS_TRITON else ""), flush=True)
    if compile_cache is not None:
        fast.configure_compile_cache(compile_cache)
    paths = dict(LOCAL, **{k: v for k, v in (data or {}).items() if v is not None})
    if stage == "back" and not (front and pretrained):
        raise ValueError("--stage back needs two checkpoints: --front <front run>/final_ema.pt and --pretrained <pretrain run>/final_ema.pt; "
                         f"got front={front}, pretrained={pretrained}")
    if stage != "back" and (front or pretrained):
        raise ValueError(f"--front/--pretrained are read only by --stage back; --stage {stage} trains from scratch and would ignore them")
    if compile_cache is not None and compile != "inductor" and not fast_mode:
        raise ValueError(f"--compile-cache has no effect with compile={compile}; it needs --compile inductor")
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    # The back's recipe ran without TF32 convolutions; the other two with torch's default.
    torch.backends.cudnn.allow_tf32 = stage != "back"
    shards = sidecar_shards(paths)
    train, dev = (Cohort(paths, shards, role, rows=n)
                  for role, n in (("train", rows), ("development", dev_rows)))
    norm = (float(train.labels.mean(dtype=np.float64)), float(train.labels.std(dtype=np.float64)))
    extra = {}
    if polar_h is not None:
        overlay, extra["polar_h"] = load_polar_h(polar_h)
        add_polar_h(train, overlay)
        add_polar_h(dev, overlay)
    if compile:
        extra["compile"] = compile
    if triton_epilogue and fast.HAS_TRITON and device != "cpu":
        extra["triton_epilogue"] = True
    if rows or dev_rows:
        extra.update(rows=rows, dev_rows=dev_rows)
    prepare = lambda: fast.cached_paths() if compile else None  # noqa: E731  # one path cache per cohort
    dev_batches = Batches(dev, cfg["batch_size"], keep=True, prepare=prepare())
    torch.manual_seed(cfg["seed"])
    kwargs = {}
    if stage == "back":
        kwargs = dict(front=load("m1", front, device), pretrained=load("m2", pretrained, device),
                      truth=dev.labels[:dev.num_rows],
                      data={name: sha256_file(paths[key]) for name, key in
                            (("train_dft", "train_manifest"), ("dev_dft", "dev_manifest"))})
    job = (task or TASKS[stage])(cfg, dev_batches, norm, device, **kwargs)
    if compile or cfg["precision"] == "fp16":
        mode = compile or "eager"
        if stage == "back":
            fast.enable(job.front, mode, precision=cfg["precision"], use_triton=triton_epilogue, frozen_ultra=fast_mode)
            fast.enable(job.model, mode, precision=cfg["precision"], use_triton=triton_epilogue)
        else:
            fast.enable(getattr(job, "net", job.model), mode, precision=cfg["precision"], use_triton=triton_epilogue)
    engine = Engine(job, dict(cfg, **extra), out, device)
    batches = Batches(train, cfg["batch_size"], cfg["seed"], keep=stage != "back", prepare=prepare())
    if ready_file:  # lets another arm of the node start its own data build
        Path(ready_file).write_text("ready", encoding="utf-8")
    stop = []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: stop.append(True))
    if not engine.run(batches, wall_seconds=wall_seconds, stop=lambda: bool(stop)):
        return 2
    job.finalize(engine)
    if compile and compile != "eager":
        print(f"COMPILE unique_graphs={int(torch._dynamo.utils.counters['stats']['unique_graphs'])}", flush=True)
    return 0


def _value(text):
    key, eq, value = text.partition("=")
    try:
        return key, json.loads(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not KEY=JSON (examples: seed=43, half=true, precision='\"fp16\"')") from None


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse exits 2, which every platform reads as "paused, resume me"
        self.print_usage(sys.stderr)
        self.exit(1, f"NOTHING RAN: {message}\n  Run with --help for the stages and an example.\n")


def main(argv=None, **fixed):
    """Command line of run(); an experiment's entry script passes its own choices as keywords (task=..., stage=...)."""
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--stage", choices=tuple(STAGES), required="stage" not in fixed)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", type=_value, nargs="*", default=[], metavar="KEY=JSON")
    for key, default in LOCAL.items():
        parser.add_argument("--" + key.replace("_", "-"), default=default)
    parser.add_argument("--front", type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--polar-h", type=Path)
    parser.add_argument("--compile", choices=("inductor", "aot_eager", "eager"))
    parser.add_argument("--fast", dest="fast_mode", action="store_true",
                        help="Speed-v6 optimal stack (FP16+guards, Op1 Triton epilogue, FrozenM1UltraFP16, w>=24 micro-batch, cache)")
    parser.add_argument("--compile-cache", type=Path)
    parser.add_argument("--triton-epilogue", action="store_true")
    parser.add_argument("--rows", type=int, help="smoke: first N train molecules")
    parser.add_argument("--dev-rows", type=int)
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--ready-file", type=Path)
    args = vars(parser.parse_args(argv))
    data = {key: args.pop(key) for key in LOCAL}
    args["overrides"] = {**dict(args["overrides"]), **fixed.pop("overrides", {})}
    args.update(data=data, **fixed)
    return run(args.pop("stage"), args.pop("out"), **args)


if __name__ == "__main__":
    raise SystemExit(main())
