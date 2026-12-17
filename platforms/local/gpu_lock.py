"""One GPU mutex for every local session (CPU only; never imports torch).

  gpu_lock.py status                      # idle / busy, jobs, lock holder
  gpu_lock.py run --label X --budget-min 60 -- <command...>   # wait, lock, run, unlock

A job is a python process whose command line matches a GPU marker. Children of a
matching process belong to the same job. Desktop programs are never counted.
A failed or empty process query counts as 0 jobs (never as "busy").
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

LOCK = Path(os.environ.get("MOLGAP_GPU_LOCK", "D:/molgap-artifacts/rtx5060_gpu.lock"))
MARKERS = re.compile(os.environ.get(
    "MOLGAP_GPU_MARKERS",
    r"c1_cf2?\.py|aux_front\.py|gpu_request\.py|predict_members\.py|c1_graph\.py|train_[\w]*\.py|[\\/]train\.py"))
FREE_MIB = int(os.environ.get("MOLGAP_GPU_FREE_MIB", "3000"))


def used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def compute_apps() -> list[tuple[int, int | None]]:
    """(pid, MiB) of every compute process nvidia-smi names; WDDM often prints [N/A] for the memory, a failed query gives []."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    apps = []
    for line in out:
        pid, _, mib = (x.strip() for x in line.partition(","))
        if pid.isdigit():
            apps.append((int(pid), int(mib) if mib.isdigit() else None))
    return apps


def jobs() -> list[dict]:
    """Root GPU jobs: matching python processes whose ancestors do not match."""
    me, hit = os.getpid(), {}
    for p in psutil.process_iter(["pid", "name"]):  # names only: asking every process for its parent takes seconds
        if p.info["pid"] != me and (p.info["name"] or "").lower().startswith("python"):
            try:
                cmd = " ".join(p.cmdline())
                if MARKERS.search(cmd) and "gpu_lock.py" not in cmd:  # a waiting lock launcher is not a job
                    hit[p.info["pid"]] = (p.ppid(), cmd, p.create_time())
            except psutil.Error:
                pass

    def has_matching_ancestor(pid: int) -> bool:
        ppid = hit[pid][0]
        for _ in range(8):
            if ppid in hit:
                return True
            try:
                ppid = psutil.Process(ppid).ppid()
            except psutil.Error:
                return False
        return False

    return [{"pid": pid, "cmd": c, "age_s": int(time.time() - t)}
            for pid, (_, c, t) in hit.items() if not has_matching_ancestor(pid)]


def holder() -> tuple[int, str] | None:
    """Live lock holder (pid, label); a lock whose pid is gone is stale and ignored."""
    try:
        pid_s, _, label = LOCK.read_text(encoding="utf-8").strip().partition(" ")
        pid = int(pid_s)
    except (OSError, ValueError):
        # An empty lock is being written right now (create, then write pid): treat a fresh one as held.
        fresh = LOCK.exists() and time.time() - LOCK.stat().st_mtime < 10
        return (0, "starting") if fresh else None
    return (pid, label) if psutil.pid_exists(pid) else None


def card_free() -> tuple[bool, str]:
    j, m, h = jobs(), used_mib(), holder()
    reasons = ([f"{len(j)} job(s)"] if j else []) + ([f"{m} MiB used"] if m is not None and m >= FREE_MIB else []) \
        + ([f"lock held by pid {h[0]} ({h[1]})"] if h else [])
    return not reasons, "; ".join(reasons) or "idle"


def acquire(label: str) -> bool:
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if holder():
                return False
            LOCK.unlink(missing_ok=True)  # stale: the owner pid is gone
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {label}")
        return True
    return False


def cmd_status(_: argparse.Namespace) -> int:
    free, why = card_free()
    print(f"GPU {'FREE' if free else 'BUSY'}: {why}")
    for j in jobs():
        print(f"  pid {j['pid']} up {j['age_s'] // 60} min  {j['cmd'][-110:]}")
    return 0 if free else 1


def cmd_run(a: argparse.Namespace) -> int:
    deadline = time.time() + a.wait_min * 60
    while True:
        free, why = card_free()
        # Two idle reads in a row, 5 s apart, so a job that is starting up is seen.
        if free and (time.sleep(5) or card_free()[0]) and acquire(a.label):
            break
        if time.time() > deadline:
            print(f"gpu_lock: gave up after {a.wait_min} min: {why}", file=sys.stderr)
            return 75
        print(f"{time.strftime('%H:%M:%S')} gpu_lock waiting: {why}", flush=True)
        time.sleep(30)
    child = None
    try:
        print(f"{time.strftime('%H:%M:%S')} gpu_lock acquired for {a.label}", flush=True)
        child = subprocess.Popen(a.command)
        return child.wait(timeout=a.budget_min * 60 if a.budget_min else None)
    except subprocess.TimeoutExpired:
        print(f"gpu_lock: budget of {a.budget_min} min used up; stopping the command it started", file=sys.stderr)
        for p in psutil.Process(child.pid).children(recursive=True):
            p.kill()
        child.kill()
        return 124
    finally:
        if holder() == (os.getpid(), a.label):
            LOCK.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--budget-min", type=float, default=0, help="kill the command after this many minutes (0 = no limit)")
    r.add_argument("--wait-min", type=float, default=240, help="give up waiting for the card after this many minutes")
    r.add_argument("command", nargs=argparse.REMAINDER)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args()
    if a.verb == "run":
        a.command = a.command[1:] if a.command[:1] == ["--"] else a.command
        if not a.command:
            ap.error("run needs a command after --")
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
