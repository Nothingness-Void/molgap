"""Train one C1 back (control or big) from scratch on the frozen 500K M1 front.

The recipe is the exrbf 500K `train_config.json`, read from its owner (batch 256, 20 passes, fp32, lr 2.75e-4,
wd 0.05, clip 1, EMA 0.999, cosine without warmup, gap L1 + 0.5 denoise CE). Only the back shape differs.
Exit code: 0 complete, 2 paused at a pass boundary (rerun the same command to resume).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206"))]

import exrbf_train as ex  # noqa: E402  # imports runtime (adds the 500K parent and src to sys.path), engine, models
import runtime as rt  # noqa: E402

import engine as parent_engine  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from molgap.router import assert_disjoint_split  # noqa: E402
from shaped_model import build_back  # noqa: E402
from sidecar import Cohort, DEV_START, pair_index, sha256_file, to_device  # noqa: E402

ARM = "C1_exrbf_frozen"
TRAIN_ROWS, SCORE_OFFSET, SCORE_ROWS = 500_000, 1_000, 49_000  # dev rows [501000, 550000): gap 1000 to the last training row
SHAPES = {
    "control": dict(node_channels=256, pair_channels=32, num_layers=12, num_heads=8, expected_total_params=5_886_945),
    "big": dict(node_channels=544, pair_channels=32, num_layers=12, num_heads=17, expected_total_params=23_898_861),
}
HOST_RAM_LIMIT_PERCENT = 85.0


def build_task_model(shape, device="cuda", convert=True):
    """Seeded from-scratch back at the given shape. `convert` swaps in the expected-RBF input layer (ExpectedTask does it
    itself in training); the parameter count is checked after the swap."""
    model = build_back(SHAPES[shape]).to(device)
    if convert:
        model.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(model.dist_in)
        assert_params(model, shape)
    return model


def assert_params(model, shape):
    total = sum(p.numel() for p in model.parameters())
    if total != SHAPES[shape]["expected_total_params"]:
        raise ValueError(f"{shape}: {total} parameters, expected {SHAPES[shape]['expected_total_params']}")
    return total


def score_batches(dev, rows):
    """Dev batches over local rows `rows`; batch row indices are shifted to positions in the scored subset."""
    return [(cpu, idx - rows[0]) for cpu, idx in rt.Batches(dev, 256, rows=rows)]


class CapacityTask(ex.ExpectedTask):
    def identity(self):
        record = super().identity()
        record.update(stage="c1_capacity_500k_local", shape=self.shape,
                      capacity_source={name: hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                       for name in ("train_c1_arm.py", "shaped_model.py")})
        return record

    def micro_loss(self, cpu_batches, weights):
        """Exact full-batch loss terms from micro-batches: each micro term is weighted by its molecule share."""
        for batch, (w_gap, w_den) in zip(cpu_batches, weights):
            gap, denoise, _ = self.terms(batch)
            yield w_gap * gap + self.cfg["lambda_denoise"] * w_den * denoise, w_gap * gap.detach(), w_den * denoise.detach()


class CapacityEngine(ex.ExpectedEngine):
    def __init__(self, task, cfg, out, accum=1, time_steps=False):
        self.accum, self.step_ms, self.time_steps = accum, [], time_steps
        super().__init__(task, cfg, out)

    def guard(self):
        if psutil.virtual_memory().percent > HOST_RAM_LIMIT_PERCENT:
            raise MemoryError(f"Watchdog: host RAM {psutil.virtual_memory().percent:.1f}% > {HOST_RAM_LIMIT_PERCENT}%")
        super().guard()  # VRAM and RSS limits come from TGT_VRAM_LIMIT_GB / TGT_RSS_LIMIT_GB

    def accumulate(self, micro):
        """Forward/backward over micro-batches (list of device batches) with full-batch loss weights."""
        valid = [b.valid_mol.sum().float() for b in micro]  # tensors: no host sync per step
        pairs = [((b.execution_layout["mask"].sum(1) >= 2) & b.valid_mol).sum().float() for b in micro]
        n_gap, n_den = sum(valid).clamp_min(1), sum(pairs).clamp_min(1)
        weights = [(v / n_gap, p / n_den) for v, p in zip(valid, pairs)]
        total, gap_sum, den_sum = 0.0, 0.0, 0.0
        for loss, gap, den in self.task.micro_loss(micro, weights):
            loss.backward()
            total, gap_sum, den_sum = total + loss.detach(), gap_sum + gap, den_sum + den
        return total, dict(gap_l1=gap_sum, denoise_ce=den_sum, kl=torch.zeros_like(den_sum))

    def step(self, batch, rows, epoch, index, global_step):
        if self.time_steps:
            torch.cuda.synchronize()
            started = time.perf_counter()
        if self.accum == 1:
            result = super().step(batch, rows, epoch, index, global_step)
        else:
            self.optimizer.zero_grad(set_to_none=True)
            loss, metrics = self.accumulate(batch)
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
            self.optimizer.step()
            with torch.no_grad():
                self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
                self.ema.update(self.model)
            result = (loss, norm, metrics)
        if self.time_steps:
            torch.cuda.synchronize()
            self.step_ms.append((time.perf_counter() - started) * 1000.0)
        return result

    def probe_largest(self, train):
        """One forward/backward (no weight update) on the batch of the largest molecules: the VRAM worst case."""
        sizes = np.diff(train.xptr)[:TRAIN_ROWS]  # all 500,000 training molecules, also in a proof run on fewer rows
        order = np.argsort(sizes, kind="stable")[-self.cfg["batch_size"]:]
        self.model.train()
        self.task.m1.train()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        pieces = np.array_split(order, self.accum)
        micro = [to_device(train.make_batch(piece)) for piece in pieces]
        self.accumulate(micro)
        torch.cuda.synchronize()
        self.optimizer.zero_grad(set_to_none=True)
        return dict(rows=int(len(order)), max_atoms=int(sizes[order].max()), accum=self.accum,
                    peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                    peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)


class MicroBatches(rt.Batches):
    """Same size-sorted order; each item is a list of `accum` CPU micro-batches of the same rows."""

    def __init__(self, cohort, batch_size, seed, accum):
        super().__init__(cohort, batch_size, seed)
        self.accum = accum

    def __getitem__(self, index):
        rows = self.rows[index]
        return [self.cohort.make_batch(piece) for piece in np.array_split(rows, self.accum)], rows


def install_micro_device():
    original = parent_engine.to_device
    parent_engine.to_device = lambda cpu: [original(b) for b in cpu] if isinstance(cpu, list) else original(cpu)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--shape", choices=tuple(SHAPES), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, help="proof only: first N training rows")
    parser.add_argument("--dev-rows", type=int, default=SCORE_ROWS, help="proof only: scored dev rows after the 1000-row gap")
    parser.add_argument("--passes", type=int, help="proof only")
    parser.add_argument("--seed", type=int, help="init and batch-order seed; default is the recipe seed in train_config.json (42)")
    parser.add_argument("--accum", type=int, default=1, help="micro-batches per batch of 256 (1 = recipe default)")
    parser.add_argument("--time-steps", action="store_true", help="record per-step milliseconds in step_ms.json")
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--memory-fraction", type=float, default=0.9)
    args = parser.parse_args(argv)
    os.environ.setdefault("TGT_VRAM_LIMIT_GB", "7.6")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    cfg = ex.train_config()
    if cfg["precision"] != "fp32" or cfg["batch_size"] != 256 or cfg["passes"] != 20:
        raise ValueError("exrbf train_config.json no longer holds the recipe this experiment pins")
    cfg = dict(cfg, shape=args.shape, accum=args.accum, **{k: v for k, v in SHAPES[args.shape].items()})
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.passes:
        cfg["passes"] = args.passes
    rt.configure_precision(cfg["precision"])
    print("PLATFORM " + json.dumps(rt.hardware()), flush=True)
    shards = rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train", rows=args.rows)
    dev = Cohort(args.fixed, shards, "development")
    rows = np.arange(SCORE_OFFSET, SCORE_OFFSET + args.dev_rows)
    assert_disjoint_split(np.arange(TRAIN_ROWS), DEV_START + rows)
    data_identity = {name: sha256_file(path) for name, path in (
        ("fixed", args.fixed / "manifest.json"), ("train_dft", args.train_manifest), ("dev_dft", args.dev_manifest))}
    data_identity.update(train_rows=train.num_rows, score_rows=[int(DEV_START + rows[0]), int(DEV_START + rows[-1] + 1)])
    m1 = rt.accepted_model("m1", args.m1)
    torch.manual_seed(cfg["seed"])
    task = CapacityTask(cfg, rt.normalization(train), score_batches(dev, rows), m1,
                        build_task_model(args.shape, convert=False), ARM, data_identity, dev.labels[rows])
    task.shape = args.shape
    assert_params(task.model, args.shape)
    engine = CapacityEngine(task, cfg, args.out, accum=args.accum, time_steps=args.time_steps)
    batches = rt.Batches(train, cfg["batch_size"], cfg["seed"]) if args.accum == 1 else \
        MicroBatches(train, cfg["batch_size"], cfg["seed"], args.accum)
    if args.accum > 1:
        install_micro_device()
    probe = engine.probe_largest(train)
    (args.out / "probe_largest.json").write_text(json.dumps(probe, indent=1) + "\n", encoding="utf-8")
    print("PROBE " + json.dumps(probe), flush=True)
    done = engine.run(batches, wall_seconds=args.wall_seconds, stop=parent_engine.install_stop())
    if args.time_steps:
        (args.out / "step_ms.json").write_text(json.dumps(engine.step_ms) + "\n", encoding="utf-8")
    return 0 if done else 2


if __name__ == "__main__":
    raise SystemExit(main())
