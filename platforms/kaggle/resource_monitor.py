"""Read-only quota and live pair status."""
from datetime import datetime
import json
import os
from pathlib import Path
import time
from . import check_logs, check_quota
from molgap.kaggle_credentials import DEFAULT_PROFILE


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):  # a stage may be in the middle of publishing
        return None


def quota_hours():
    return max((r["remaining_hours"] for r in check_quota.quota_rows() if r.get("remaining_hours") is not None), default=None)


def pairs(alert):
    """The newest push of each pair kernel while it is younger than its wall cap + 72 h: (alerts, rows)."""
    newest, alerts, rows, accounts = {}, [], [], None
    root = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT") or (_read(DEFAULT_PROFILE) or {}).get("artifact_root") or "D:/molgap-artifacts")
    for path in sorted((root / "kaggle").glob("*/*-????????/push_intent.json"), key=os.path.getmtime):
        if intent := _read(path):
            newest[intent["kernel"]] = path.parent, intent
    for kernel, (stage, intent) in newest.items():
        build = _read(stage / "build_receipt.json") or {}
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


def collect(alert):
    quota, (alerts, rows) = check_quota.quota_rows(), pairs(alert)
    alerts += [alert("quota_unreadable", r["account"], r["error"]) for r in quota if "error" in r]
    keys = ("account", "remaining_hours", "refresh_time_local", "error")
    return alerts, {"quota": [{k: r[k] for k in keys if k in r} for r in quota], "pairs": rows}
