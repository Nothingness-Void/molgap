"""Run an unchanged owner script with the fast TGTNet forward.

  fast_run.py [--compile] [--fp16] [--tf32] -- <script.py> <the script's own arguments>

<script.py>: stage1_train.py, stage2_train.py, stage3_train.py, exrbf_train.py (give --arm), back_passes.py or
polar_chain.py. The flags are written into the training config, hence into the checkpoint identity: a run cannot
silently switch mode on resume, and a checkpoint started without this launcher does not resume under it.
Stored weights (--m1/--m2, final_ema.pt) are interchangeable in both directions.
--compile needs Triton (Linux, or triton-windows). --fp16 adds a GradScaler; dev metrics stay FP32. --tf32 needs Ampere or newer.
"""
import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206"))]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import torch  # noqa: E402

import engine  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402


def allow_tf32():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    if "--" not in argv:
        parser.parse_args(argv)
        parser.error("give -- <script.py> <args>")
    cut = argv.index("--")
    args = parser.parse_args(argv[:cut])
    script, rest = Path(argv[cut + 1]).resolve(strict=True), argv[cut + 2:]
    if "bf16" in rest:
        parser.error("bf16 is not ported: the fast forward sets its own autocast (fp32, or --fp16)")
    if script.stem == "exrbf_train" and "--arm" not in rest:
        parser.error("exrbf_train needs --arm: its default spawns subprocesses without the fast forward")

    tag = "+".join(name for name in ("compile", "fp16", "tf32") if getattr(args, name)) or "eager"
    fast_backbone.supply_registered_seed()
    fast_backbone.enable("inductor" if args.compile else None, args.fp16)
    load_config, train_config = engine.load_config, exrbf_train.train_config
    engine.load_config = lambda stage: dict(load_config(stage), fast_backbone=tag)
    exrbf_train.train_config = lambda: dict(train_config(), fast_backbone=tag)
    if args.tf32:
        configure = rt.configure_precision
        rt.configure_precision = lambda precision: (configure(precision), allow_tf32())
        allow_tf32()
    sys.path.insert(0, str(script.parent))
    print(f"FAST_BACKBONE {tag}", flush=True)
    return importlib.import_module(script.stem).main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
