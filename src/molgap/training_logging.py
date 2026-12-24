"""Shared training telemetry; canonical traces and checkpoints own acceptance.

Reporting reads Python counters and already computed pass metrics. It never
evaluates a model, reads labels, synchronizes a tensor or advances an RNG.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path



LOG_FORMAT = "molgap-training-log-v1"
LOG_PREFIX = "TRAIN_LOG "


@dataclass(frozen=True)
class TrainingLogPolicy:
    mode: str = "epoch"
    interval: float | int | None = None

    def __post_init__(self):
        if self.mode == "epoch":
            valid = self.interval is None
        elif self.mode == "batches":
            valid = type(self.interval) is int and self.interval > 0
        elif self.mode == "seconds":
            valid = (type(self.interval) in (int, float) and
                     math.isfinite(self.interval) and self.interval > 0)
        else:
            valid = False
        if not valid:
            raise ValueError("Logging requires epoch/null, batches/positive integer or seconds/finite positive number")

    @classmethod
    def from_dict(cls, value):
        if value is None:
            return cls()
        if type(value) is not dict or set(value) != {"mode", "interval"}:
            raise ValueError("Expected logging mode and interval only")
        return cls(**value)

    def to_dict(self):
        return asdict(self)


def _scalars(value: dict) -> dict:
    return {k: v for k, v in value.items() if v is None or isinstance(v, (str, int, float, bool))}


def _log_summary(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    best = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict): continue
        for key, value in record.items():
            if key.startswith(("dev_", "val_", "development_", "best_development_")) and isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf"):
                if key not in best or value < best[key]["min"]:
                    best[key] = {"min": value, "epoch": record.get("epoch", record.get("metric_pass", index))}
    return {"records": len(records), "final": _scalars(records[-1]) if records else None, "best": best}
