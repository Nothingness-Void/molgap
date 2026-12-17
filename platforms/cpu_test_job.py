"""A tiny CPU-only job for testing a platform route end to end: submit, pause, resume, retrieve, close. Stdlib only, no data, no protected sets.

It fits 8 weights by SGD on synthetic data; step k always draws the same batch, so a paused-and-resumed run ends with exactly the weights an
uninterrupted run reaches (completion.json holds their digest). Exit 0 done, 2 paused (PAUSED.json and pause_receipt.json written; run the same command again).
--wall-seconds stops after that much work; --pause-after-seconds stops once, only on a fresh start (it makes a pause on purpose)."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path

DIM, LR = 8, 0.05
TRUE_W = [0.5 * (i + 1) for i in range(DIM)]


def batch(seed: int, step: int):
    rng = random.Random(seed * 1_000_003 + step)
    x = [rng.uniform(-1, 1) for _ in range(DIM)]
    return x, sum(a * b for a, b in zip(TRUE_W, x)) + rng.gauss(0, 0.01)


def write(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phase", choices=("preflight", "train"), default="train")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--step-seconds", type=float, default=0.1, help="sleep per step; sets how long the job takes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wall-seconds", type=float, default=0.0, help="pause after this many seconds of work (0 = no limit)")
    ap.add_argument("--pause-after-seconds", type=float, default=0.0, help="pause once after this long, on a fresh start only")
    ap.add_argument("--ready-file", type=Path)
    a = ap.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if a.ready_file:
        a.ready_file.parent.mkdir(parents=True, exist_ok=True)
        a.ready_file.write_text("ready", encoding="utf-8")
    if a.phase == "preflight":
        write(out / "preflight.json", {"status": "accepted", "steps": a.steps, "seed": a.seed})
        return 0
    if (out / "completion.json").is_file():
        return 0
    ckpt, log = out / "last_checkpoint.pt", out / "train_log.jsonl"
    fresh = not ckpt.is_file()
    w, step, spent = ([0.0] * DIM, 0, 0.0) if fresh else (lambda t: (*t[:2], t[2] if len(t) > 2 else 0.0))(pickle.loads(ckpt.read_bytes()))  # spent: work seconds of earlier segments
    limit = a.wall_seconds if a.wall_seconds > 0 else None
    if fresh and a.pause_after_seconds > 0:
        limit = a.pause_after_seconds if limit is None else min(limit, a.pause_after_seconds)
    start = time.monotonic()
    while step < a.steps:
        x, y = batch(a.seed, step)
        err = sum(p * q for p, q in zip(w, x)) - y
        w = [p - LR * err * q for p, q in zip(w, x)]
        step += 1
        time.sleep(a.step_seconds)
        if step % 20 == 0:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "abs_err": abs(err)}) + "\n")
        if limit is not None and time.monotonic() - start >= limit and step < a.steps:
            tmp = ckpt.with_name(ckpt.name + ".tmp")
            tmp.write_bytes(pickle.dumps((w, step, spent + time.monotonic() - start)))
            tmp.replace(ckpt)
            receipt = {"status": "PAUSED", "optimizer_steps": step}
            write(out / "PAUSED.json", receipt)
            write(out / "pause_receipt.json", receipt)
            return 2
    for stale in ("PAUSED.json", "pause_receipt.json"):
        (out / stale).unlink(missing_ok=True)
    digest = hashlib.sha256(json.dumps([round(v, 12) for v in w]).encode()).hexdigest()
    (out / "selected_model.pt").write_bytes(pickle.dumps(w))  # the final weights, so a close finds them
    write(out / "completion.json", {"status": "COMPLETE", "steps": step, "weights_sha256": digest, "max_weight_error": max(abs(p - q) for p, q in zip(w, TRUE_W)),
                                     "elapsed_s": spent + time.monotonic() - start})  # work seconds over all segments: the measured wall time a close records
    return 0


if __name__ == "__main__":
    sys.exit(main())
