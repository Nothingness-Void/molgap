"""Local scheduler, GPU and worktree progress."""
import os
import re
import time
from pathlib import Path
import psutil
from . import local_sched
from .local_sched import gpu_lock

ART, TREES = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")), Path("D:/molgap-worktrees")
WAITER = re.compile(r"chain_\d+\.sh|-wait\.sh|wait_and_run|waiter")

def last_line(path):
    try:
        tail = path.read_bytes()[-4096:].decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return next((x.strip()[:150] for x in reversed(tail) if x.strip()), "")


def collect(alert):
    """This machine: the card, the scheduler queue and the last progress line of each worktree touched in 48 h."""
    jobs, mem, held, now = gpu_lock.jobs(), gpu_lock.used_mib(), gpu_lock.holder(), time.time()
    queue = local_sched.load()
    alerts = [alert("job_failed", j["id"], j.get("reason") or f"exit {j.get('rc')}") for j in queue
              if j["state"] == "FAILED" and now - (j.get("ended") or 0) < 86400]
    if any(j["state"] not in local_sched.TERMINAL for j in queue) and not local_sched.daemon_up():
        alerts.append(alert("scheduler_down", "local_sched", "jobs wait or run; `local_sched.py status` restarts it"))
    idle = not jobs and (mem or 0) < gpu_lock.FREE_MIB and not held
    shells = idle and [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "bash.exe"
                       and WAITER.search(" ".join(p.as_dict(["cmdline"])["cmdline"] or []))]
    if shells:  # a waiter survives while the card is idle; name the logs that still report jobs
        stuck = {p.name for pattern in ("*.log", "gpu_queue/*.log", "*/wait*.log", "*/chain*.log") for p in ART.glob(pattern)
                 if now - p.stat().st_mtime < 600 and (m := re.search(r"jobs=(\S*)", last_line(p))) and m[1] != "0"}
        alerts.append(alert("waiter_stuck", f"{len(shells)} waiter shell(s)", f"card idle; logs still reporting jobs: {sorted(stuck)}"))
    fresh = sorted((f for f in TREES.glob("*/experiments/*/PROGRESS.md") if now - f.stat().st_mtime < 172800), key=os.path.getmtime)
    return alerts, {"gpu": {"idle": idle, "used_mib": mem, "lock": held,
                            "jobs": [f"pid {j['pid']} up {j['age_s'] // 60} min {j['cmd'][-100:]}" for j in jobs]},
                    "scheduler": local_sched.lines(),
                    "progress": {f.parts[-4]: f"{(now - f.stat().st_mtime) / 3600:.1f} h ago: {last_line(f)[:110]}" for f in fresh}}
