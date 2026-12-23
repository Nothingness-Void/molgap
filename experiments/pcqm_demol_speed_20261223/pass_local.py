"""One 500K Stage 3 pass per variant from the Stage 2 weights, scored on dev (the pass of t4.py, run locally)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402,F401  (puts the reference experiment on sys.path)

from engine import LOCAL  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import t4  # noqa: E402
from eval_gates import M1_LOCAL  # noqa: E402
from fastdemol import Store  # noqa: E402
from fastengine import batch_rows  # noqa: E402
from sidecar import Cohort, sidecar_shards  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in LOCAL.items():
        parser.add_argument("--" + name.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", required=True, type=Path, help="Stage 2 final_ema.pt")
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--vram-fraction", type=float, default=0.85)
    parser.add_argument("--out", type=Path, required=True, help="JSON lines are appended to <out>/passes.jsonl")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True, exist_ok=True)
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    train = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    labels = train.labels[:train.num_rows]
    norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    store = Store(train)
    development = Cohort(args.fixed, shards, "development", rows=None, cells=args.cells).batches(256)
    lists = batch_rows(train, 256, 42)
    for mode in args.modes:
        record = t4.stage3_pass(args, train, development, norm, store, lists, mode, 0, args.out / "passes.jsonl")
        t4.emit(args.out / "passes.jsonl", dict(record, gpu=torch.cuda.get_device_name(), torch=torch.__version__))


if __name__ == "__main__":
    sys.exit(main())
