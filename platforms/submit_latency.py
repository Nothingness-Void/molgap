"""Submit-to-training latency log: one JSON line per submit in D:/molgap-artifacts/metrics/submit_latency.jsonl.

Fields: platform, experiment, command_at (when the submit command ran), started_at (when training began; null until known),
latency_s, start_source. The local scheduler fills both at job start; Kaggle and IMS adapters call record() at submit and
mark_started() when a status query or retrieval first shows the job running. Logging never raises: a failed write must not stop a submit."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path


def log_path() -> Path:
    return Path(os.environ.get("MOLGAP_SUBMIT_LATENCY", "D:/molgap-artifacts/metrics/submit_latency.jsonl"))


def _iso(t: float | None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t).astimezone().isoformat(timespec="seconds")


def _rows(path: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def record(platform: str, experiment: str, command_at: float | None = None, started_at: float | None = None,
           source: str = "submit") -> dict | None:
    """Append one row. command_at and started_at are epoch seconds; started_at None means not started yet."""
    row = {"platform": platform, "experiment": experiment, "command_at": _iso(command_at),
           "started_at": None if started_at is None else _iso(started_at),
           "latency_s": None if started_at is None else round(started_at - (time.time() if command_at is None else command_at), 1),
           "start_source": source if started_at is not None else None}
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row
    except OSError:
        return None


def mark_started(platform: str, experiment: str, started_at: float | None = None, source: str = "status_query") -> bool:
    """Fill started_at on the newest open row of this platform and experiment; False when there is none."""
    try:
        path = log_path()
        rows = _rows(path)
        for row in reversed(rows):
            if row.get("platform") == platform and row.get("experiment") == experiment:
                if row.get("started_at") is not None:
                    return False
                t = time.time() if started_at is None else started_at
                row.update(started_at=_iso(t), start_source=source,
                           latency_s=round(t - datetime.fromisoformat(row["command_at"]).timestamp(), 1))
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                os.replace(tmp, path)
                return True
    except (OSError, ValueError, KeyError):
        pass
    return False
