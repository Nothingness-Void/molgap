"""Local scheduler, GPU and watcher state files."""
import os
import time
from pathlib import Path
from . import local_sched
from .local_sched import gpu_lock

ART, DAY, RECENT_S, STALE_S, BLOCKED_S = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")), 86400, 6 * 3600, 1200, 1800


def collect(alert):
    """This machine: the card, the scheduler queue and the watchers."""
    jobs, mem, held, now = gpu_lock.jobs(), gpu_lock.used_mib(), gpu_lock.holder(), time.time()
    queue = sorted(({"submitted": 0, "label": j["id"], "gpu": False, "held": False, **j} for j in local_sched.load()), key=lambda j: j["submitted"])
    newest = {j["label"]: j["submitted"] for j in queue if j["state"] in ("DONE", "RUNNING", "QUEUED")}
    failed = {j["label"]: j for j in queue if j["state"] == "FAILED" and now - (j.get("ended") or 0) < DAY}  # one per label
    alerts = [alert("job_failed", j["id"], j.get("reason") or f"exit {j.get('rc')}") for label, j in failed.items()
              if now - j["ended"] < RECENT_S or newest.get(label, 0) < j["submitted"]]
    pending = [j for j in queue if j["gpu"] and not j["held"] and j["state"] not in local_sched.TERMINAL]
    if not (jobs or held or pending):
        alerts.append(alert("local_gpu_idle", "local", "no GPU job running or queued in local_sched"))
    alerts += [alert("local_gpu_blocked", j["id"], f"card idle, queued over 30 min: {j.get('reason') or 'scheduler has not looked at it'}") for j in pending
               if not (jobs or held) and j["state"] == "QUEUED" and now - max(j["submitted"], j.get("not_before") or 0) > BLOCKED_S]
    if any(j["state"] not in local_sched.TERMINAL for j in queue) and not local_sched.daemon_up():
        alerts.append(alert("scheduler_down", "local_sched", "jobs wait or run; `local_sched.py status` restarts it"))
    waiting = []  # colab watches that wait for a card
    for path in sorted((ART / "watch").glob("*.json")):  # platforms/watch.py state files
        watch, age = local_sched.get(path) or {}, now - path.stat().st_mtime
        live = not watch.get("done")
        wanted = ("waiting_capacity", "no_progress", "gave_up", "failed") if live else ("gave_up", "failed") if age < DAY else ()
        found = {a["kind"]: a["text"] for a in watch.get("alerts", []) if a["kind"] in wanted and a["kind"] in watch.get("raised", wanted)}
        alerts += [alert(f"watch_{kind}", path.stem, text) for kind, text in found.items()]
        if live and age > STALE_S:
            alerts.append(alert("watch_stale", path.stem, f"no write for {age // 60:.0f} min; watcher {'alive (long pull or submit?)' if local_sched.alive(watch.get('pid'), watch.get('pid_started')) else 'process gone'}"))
        if "waiting_capacity" in found and watch.get("platform") == "colab":
            waiting.append(path.stem)
    return alerts, {"waiting": waiting, "gpu": {"idle": not jobs and (mem or 0) < gpu_lock.FREE_MIB and not held, "used_mib": mem, "lock": held,
                            "jobs": [f"pid {j['pid']} up {j['age_s'] // 60} min {j['cmd'][-100:]}" for j in jobs]},
                    "scheduler": local_sched.lines()}
