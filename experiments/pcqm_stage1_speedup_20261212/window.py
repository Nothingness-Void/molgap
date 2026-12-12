"""One bounded GPU window: wait for control_done.flag + an idle GPU, run the measurement queue, write results.json.

Never writes speed_done.flag (only --release does, after the owner of this work has read the results). Stops starting new jobs after
--budget-min minutes. Rows 0..25,599 of train shard 0 and the first dev shard only; no tail rows, no official valid/test.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = "D:/文档/molgap/.venv/Scripts/python.exe"
QUEUE = Path("D:/molgap-artifacts/gpu_queue")
OUT = Path("D:/molgap-artifacts/stage1-speedup-20261212")
FRONT = "D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt"
ENV = dict(os.environ, TGT_RSS_LIMIT_GB="9", TGT_VRAM_LIMIT_GB="7.4", C1_MEMFRAC="0.6", PYTHONUNBUFFERED="1")
C1 = ["--front-ckpt", FRONT, "--rows", "25600", "--passes", "4", "--light", "--no-finalize"]
FP = ["--rows", "25600", "--passes", "3"]
JOBS = [  # (name, script, args)
    ("graph_rng", "graph_rng_test.py", []),
    ("F_orig", "probe_front.py", ["--fast", "0", *FP]),
    ("F_orig_2", "probe_front.py", ["--fast", "0", *FP]),
    ("F_cache", "probe_front.py", ["--fast", "1", *FP]),
    ("F_graph", "probe_front.py", ["--fast", "1", "--graph", "1", *FP]),
    ("Fd_orig_1", "probe_front.py", ["--fast", "0", "--deterministic", *FP]),
    ("Fd_orig_2", "probe_front.py", ["--fast", "0", "--deterministic", *FP]),
    ("Fd_cache", "probe_front.py", ["--fast", "1", "--deterministic", *FP]),
    ("Fd_graph", "probe_front.py", ["--fast", "1", "--graph", "1", "--deterministic", *FP]),
    ("C_orig", "fast_c1.py", C1),
    ("C_orig_2", "fast_c1.py", C1),
    ("C_cache", "fast_c1.py", [*C1, "--static-cache"]),
    ("C_cache_eval3", "fast_c1.py", [*C1, "--static-cache", "--eval-every", "3"]),
    ("Cd_orig", "fast_c1.py", [*C1, "--deterministic"]),
    ("Cd_orig_2", "fast_c1.py", [*C1, "--deterministic"]),
    ("Cd_cache", "fast_c1.py", [*C1, "--static-cache", "--deterministic"]),
    ("Cd_cache_eval3", "fast_c1.py", [*C1, "--static-cache", "--deterministic", "--eval-every", "3"]),
    ("F_tf32", "probe_front.py", ["--fast", "1", "--tf32", *FP]),
    ("C_tf32", "fast_c1.py", [*C1, "--static-cache", "--precision", "tf32"]),
    ("C_bf16", "fast_c1.py", [*C1, "--static-cache", "--precision", "bf16"]),
]


def gpu_idle():
    row = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return int(row[0]) < 1500 and int(row[1]) < 15


def wait_for_gpu(deadline):
    last = 0.0
    while not (QUEUE / "control_done.flag").exists():
        if time.time() > deadline:
            return False
        time.sleep(20)
    quiet = 0
    while quiet < 3:
        quiet = quiet + 1 if gpu_idle() else 0
        if time.time() - last > 120:
            last = time.time()
            print("waiting for idle GPU:", subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), flush=True)
        if time.time() > deadline:
            return False
        time.sleep(15)
    return True


def run_job(name, script, args):
    out = OUT / name
    command = [PY, "-X", "utf8", str(HERE / script), *args]
    if script != "graph_rng_test.py":
        command += ["--out", str(out)]
    started = time.time()
    with open(OUT / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.call(command, env=ENV, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    record = dict(name=name, exit=code, wall_s=round(time.time() - started, 1))
    probe = out / "probe.json"
    if probe.exists():
        record["probe"] = json.loads(probe.read_text())
    train_log = out / "C1_exrbf_frozen" / "train_log.jsonl"
    if train_log.exists():
        rows = [json.loads(line) for line in train_log.read_text().splitlines()]
        record["c1_pass_train_s"] = [round(r["train_seconds"], 2) for r in rows]
        record["c1_eval_s"] = [round(r["eval_seconds"], 2) for r in rows]
        record["c1_dev_mae"] = [r.get("dev_k1_mae_meV") for r in rows]
        record["c1_train_gap_l1"] = [r.get("train_gap_l1") for r in rows]
        record["c1_vram_peak_gb"] = [round(r.get("vram_peak_gb", 0), 2) for r in rows]
        record["c1_vram_used_gb"] = [round(r.get("vram_used_gb", 0), 2) for r in rows]
        timing = out / "C1_exrbf_frozen" / "step_timing.json"
        if timing.exists():
            record["c1_step_timing"] = json.loads(timing.read_text())
    if name == "graph_rng":
        record["stdout_tail"] = (OUT / f"{name}.log").read_text(encoding="utf-8")[-1500:]
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-min", type=float, default=45)
    parser.add_argument("--grace-min", type=float, default=20, help="after the queue: wait this long for --release, then release anyway")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--no-wait", action="store_true", help="skip the flag wait (only if the owner says the GPU is free)")
    parser.add_argument("--release", action="store_true", help="write speed_done.flag and exit")
    options = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if options.release:
        (QUEUE / "speed_done.flag").write_text(json.dumps(dict(status="released", results=str(OUT / "results.json"))))
        return 0
    if not options.no_wait and not wait_for_gpu(time.time() + 6 * 3600):
        print("TIMEOUT waiting for GPU")
        return 1
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else dict(runs={})
    started = time.time()
    try:
        for name, script, args in JOBS:
            if options.only and name not in options.only:
                continue
            if time.time() - started > options.budget_min * 60:
                results["budget_stop_before"] = name
                break
            results["runs"][name] = run_job(name, script, args)
            results_path.write_text(json.dumps(results, indent=1))
            print(name, "exit", results["runs"][name]["exit"], results["runs"][name]["wall_s"], "s", flush=True)
        print("QUEUE_DONE; waiting for --release or the grace period", flush=True)
        end = time.time() + options.grace_min * 60
        while time.time() < end and not (QUEUE / "speed_done.flag").exists():
            time.sleep(15)
    finally:  # the mirror fold waits for this flag forever: never leave without writing it
        if not (QUEUE / "speed_done.flag").exists():
            (QUEUE / "speed_done.flag").write_text(json.dumps(dict(status="auto_release", results=str(results_path))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
