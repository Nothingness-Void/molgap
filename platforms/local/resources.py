"""What runs and what needs attention on each platform, as one JSON object with the alerts first. Read only.

  resources.py [--ims]   local GPU, scheduler and progress; Kaggle quota and recently pushed pair runs.
                         --ims adds IMS through check_queue.py: a LIVE ssh query, up to 45 s (never contacted otherwise)
  resources.py route --hours H [--resumable] [--gpus N] [--vram-gb G] [--internet]   # per platforms/PLATFORM_FACTS.json

Exit 0 = no alert, 3 = at least one (loop on it to be told). Alert rules: job_failed (a local job, last 24 h),
scheduler_down, waiter_stuck, kernel_failed, kernel_stalled (past its wall cap), push_unconfirmed, quota_unreadable,
source_error. route only rejects, with the reason; it never ranks. A limit the facts file leaves null is listed as
unchecked, not guessed. A new platform adds a facts entry and, if it has a status source, one function in SOURCES."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

PLATFORMS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PLATFORMS / "local"), str(PLATFORMS / "kaggle")]
import gpu_lock  # noqa: E402
import local_sched  # noqa: E402

FACTS = PLATFORMS / "PLATFORM_FACTS.json"
ART, TREES = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")), Path("D:/molgap-worktrees")
WAITER = re.compile(r"chain_\d+\.sh|-wait\.sh|wait_and_run|waiter")
PROFILE = Path("D:/molgap-machine-profile.json")  # pair.py stages under its artifact_root


def alert(rule, target, detail):
    return {"rule": rule, "target": target, "detail": str(detail)[:200]}


def last_line(path):
    try:
        tail = path.read_bytes()[-4096:].decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return next((x.strip()[:150] for x in reversed(tail) if x.strip()), "")


def local():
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


def quota_rows():
    """One row per known Kaggle account; a reading that failed is a row with `error`, not zero quota."""
    import check_quota
    rows = []
    for label, path in check_quota._resolve_targets(None, check_quota.DEFAULT_KEY_DIR):
        try:
            rows.append(check_quota.fetch_account_quota(label, path))
        except Exception as error:
            rows.append({"account": label, "error": type(error).__name__})
    return rows


def pairs():
    """The newest push of each pair kernel while it is younger than its wall cap + 72 h: (alerts, rows)."""
    import check_logs
    newest, alerts, rows, accounts = {}, [], [], None
    root = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT") or (local_sched.get(PROFILE) or {}).get("artifact_root") or ART)
    for path in sorted((root / "kaggle").glob("*/*-????????/push_intent.json"), key=os.path.getmtime):
        if intent := local_sched.get(path):
            newest[intent["kernel"]] = path.parent, intent
    for kernel, (stage, intent) in newest.items():
        build = local_sched.get(stage / "build_receipt.json") or {}
        cap, age = build.get("wall_cap_hours") or 12, (time.time() - datetime.fromisoformat(intent["at"]).timestamp()) / 3600
        if age > cap + 72:
            continue
        try:
            accounts = accounts or check_logs._load_accounts(check_logs.DEFAULT_KEY_DIR, None)
            status, failure = check_logs._query_scheduler(kernel, accounts)
        except Exception as error:
            status, failure = "UNKNOWN", type(error).__name__
        rows.append({"kernel": kernel, "push": intent["state"], "status": status, "age_h": round(age, 1), "wall_cap_h": cap,
                     "arms": [a["arm_id"] for a in build.get("arms", [])], "failure": failure[:200]})
        if intent["state"] != "SUBMITTED":
            alerts.append(alert("push_unconfirmed", kernel, intent["state"]))
        if status in ("ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"):
            alerts.append(alert("kernel_failed", kernel, failure or status))
        elif status == "RUNNING" and age > cap + 0.5:
            alerts.append(alert("kernel_stalled", kernel, f"running {age:.1f} h, wall cap {cap} h"))
        elif status in ("NO_CREDENTIAL", "UNKNOWN"):
            alerts.append(alert("source_error", kernel, f"status {status}"))
    return alerts, rows


def kaggle():
    quota, (alerts, rows) = quota_rows(), pairs()
    alerts += [alert("quota_unreadable", r["account"], r["error"]) for r in quota if "error" in r]
    keys = ("account", "remaining_hours", "refresh_time_local", "error")
    return alerts, {"quota": [{k: r[k] for k in keys if k in r} for r in quota], "pairs": rows}


def ims():
    run = subprocess.run([sys.executable, str(PLATFORMS / "ims" / "check_queue.py")], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=90, check=False)
    return [], (run.stdout.strip() or f"no output (exit {run.returncode})").splitlines()[:14]


SOURCES = {"local": local}
if (PLATFORMS / "kaggle/platform.json").is_file():
    SOURCES["kaggle"] = kaggle


def collect(with_ims=False):
    """Ask every source; one that raises becomes an alert and the others still report."""
    alerts, state = [], {"ims": "not asked: it is a live ssh query; add --ims"}
    for name, source in {**SOURCES, **({"ims": ims} if with_ims else {})}.items():
        try:
            found, state[name] = source()
        except Exception as error:
            found, state[name] = [alert("source_error", name, f"{type(error).__name__}: {error}")], None
        alerts += found
    return {"alerts": alerts, **state}


def route(args):
    try:  # the most hours left on any account; None when no reading worked
        best = max(r["remaining_hours"] for r in quota_rows() if r.get("remaining_hours") is not None) if "kaggle" in SOURCES else None
    except Exception:
        best = None
    for name, f in json.loads(FACTS.read_text(encoding="utf-8"))["platforms"].items():
        if name in {"kaggle", "ims"} and not (PLATFORMS / name / "platform.json").is_file():
            continue
        cap = f["wall_cap_h"]
        need = min(args.hours, cap) if cap and args.resumable else args.hours
        bad = [f"{f[k]:g} {unit} there, needs {getattr(args, a):g}" for k, a, unit in (("gpus", "gpus", "GPUs"), ("vram_gb", "vram_gb", "GB per GPU"))
               if f[k] is not None and getattr(args, a) > f[k]]
        if cap and args.hours > cap and not args.resumable:
            bad.append(f"one run is capped at {cap:g} h; add --resumable if the job pauses and resumes")
        if args.internet and f["internet"] is False:
            bad.append("no internet on its compute nodes")
        if name == "kaggle" and best is not None and best < need:
            bad.append(f"the best account has {best:.1f} h of quota left, needs {need:g}")
        unchecked = [k for k in ("gpus", "vram_gb", "wall_cap_h", "internet") if f[k] is None] + (["quota"] if name == "kaggle" and best is None else [])
        print(f"{name:8}{'REJECT' if bad else 'OK':7}{f['gpu']}" + "".join(f"; {b}" for b in bad) + (f"  (unchecked: {', '.join(unchecked)})" if unchecked else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ims", action="store_true", help="also ask IMS (live ssh, up to 45 s)")
    verb = parser.add_subparsers(dest="verb").add_parser("route", help="reject platforms that cannot run the experiment")
    verb.add_argument("--hours", type=float, required=True, help="hours of the longest run (one Kaggle run is at most its cap)")
    verb.add_argument("--resumable", action="store_true", help="the job pauses and resumes, so it may be longer than the run cap")
    verb.add_argument("--gpus", type=int, default=1, help="GPUs needed at once (default 1)")
    verb.add_argument("--vram-gb", type=float, default=0, help="memory needed per GPU")
    verb.add_argument("--internet", action="store_true", help="the run needs internet (pip install, downloads)")
    args = parser.parse_args(argv)
    if args.verb == "route":
        route(args)
        return 0
    state = collect(args.ims)
    print(json.dumps(state, indent=1))
    return 3 if state["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
