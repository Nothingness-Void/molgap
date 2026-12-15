"""One-command status: GPU jobs, scheduler queue, gpu_queue flags, experiment progress, waiter scripts (read only, no torch).

Prints "!! STUCK WAITER" first when the card is idle but a waiter script is still waiting. A waiter log line
such as `01:25:25 jobs= used=1542MiB ok=0` (empty or non-zero jobs while the real count is 0) is that case.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_lock  # noqa: E402
import local_sched  # noqa: E402

ART, TREES = Path("D:/molgap-artifacts"), Path("D:/molgap-worktrees")
WAITER_SHELL = re.compile(r"chain_\d+\.sh|-wait\.sh|wait_and_run|waiter")


def last_line(p: Path) -> str:
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
        return lines[-1].strip()[:150] if lines else ""
    except OSError:
        return ""


def age(p: Path) -> str:
    m = (time.time() - p.stat().st_mtime) / 60
    return f"{m:.0f} min ago" if m < 180 else f"{m / 60:.1f} h ago"


def waiter_logs(max_age_h: float = 24) -> list[Path]:
    seen = []
    for pat in ("*.log", "gpu_queue/*.log", "*/wait*.log", "*/chain*.log"):
        for p in ART.glob(pat):
            if time.time() - p.stat().st_mtime < max_age_h * 3600 and "jobs=" in last_line(p) and p not in seen:
                seen.append(p)
    return seen


def main() -> int:
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                            epilog="Exit 0 = no alarm, 2 = stuck waiter. Env: MOLGAP_GPU_MARKERS, MOLGAP_GPU_FREE_MIB, MOLGAP_GPU_LOCK.").parse_args()
    jobs, mem, held = gpu_lock.jobs(), gpu_lock.used_mib(), gpu_lock.holder()
    why = "; ".join(([f"{len(jobs)} job(s)"] if jobs else []) + ([f"{mem} MiB used"] if mem is not None else [])
                    + ([f"lock held by pid {held[0]} ({held[1]})"] if held else []))
    shells = [p for p in psutil.process_iter(["pid", "name", "cmdline"])
              if (p.info["name"] or "").lower() == "bash.exe" and WAITER_SHELL.search(" ".join(p.info["cmdline"] or []))]
    logs = waiter_logs()
    idle = not jobs and (mem or 0) < gpu_lock.FREE_MIB and not held
    alarms = []
    if idle and shells:
        for p in logs:
            m = re.search(r"jobs=(\S*)", last_line(p))
            if m and m.group(1) != "0" and time.time() - p.stat().st_mtime < 600:  # log still being written
                alarms.append(f"!! STUCK WAITER: card idle, but {p.name} still reports jobs='{m.group(1)}' ({age(p)})")
        if not alarms:
            alarms.append(f"!! WAITER ALIVE ({len(shells)} shell) while the card is idle; check the logs below")
    print("\n".join(alarms) or "no stuck waiter")
    print(f"\nGPU {'FREE' if idle else 'BUSY'}: {why or 'idle'}")
    for j in jobs:
        print(f"  pid {j['pid']} up {j['age_s'] // 60} min  {j['cmd'][-100:]}")
    print("\nscheduler (local_sched.py):")
    print("\n".join(local_sched.lines()))
    print("\ngpu_queue flags:")
    for p in sorted((ART / "gpu_queue").glob("*.flag")):
        print(f"  {p.name} ({age(p)}): {p.read_text(encoding='utf-8', errors='replace')[:70]!r}")
    print("\nexperiment progress (last line of PROGRESS.md):")
    for tree in sorted(TREES.iterdir()):
        files = sorted(tree.glob("experiments/*/PROGRESS.md"), key=lambda f: f.stat().st_mtime)
        if files:  # newest file per worktree only
            print(f"  {tree.name} ({age(files[-1])}): {last_line(files[-1])[:110]}")
    print("\nwaiter logs (last line):")
    for p in logs:
        print(f"  {p.name} ({age(p)}): {last_line(p)[:90]}")
    for p in shells:
        print(f"  waiter shell pid {p.info['pid']}: {' '.join(p.info['cmdline'])[-70:]}")
    return 2 if alarms else 0


if __name__ == "__main__":
    raise SystemExit(main())
