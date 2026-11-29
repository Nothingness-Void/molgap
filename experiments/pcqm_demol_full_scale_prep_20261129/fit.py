"""Fit peak memory vs rows from results/*.json and extrapolate to 3.25M rows. Usage: fit.py (prints JSON)."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).parent / "results"
ROWS = 3_250_000


def fit(names, key):
    pts = [json.loads((R / f"{n}.json").read_text()) for n in names]
    x = np.array([p["rows"] for p in pts], float)
    y = np.array([p[key] for p in pts], float)
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"points": dict(zip(x.astype(int).tolist(), y.tolist())), "intercept_GB": round(a, 3),
            "slope_KB_per_row": round(b * 1e6, 3), "r2": round(float(r2), 4), "at_3.25M_GB": round(a + b * ROWS, 2)}


out = {}
for label, names in (("before", ["before_K2", "before_K8", "before_K16"]),
                     ("after_cold_serial", ["after_cold_K2", "after_cold_K8", "after_cold_K16"])):
    out[label] = {k: fit(names, k) for k in ("peak_wset_GB", "peak_private_GB")}
    if label != "before":
        out[label]["peak_tree_GB"] = fit(names, "peak_tree_GB")
for label, names in (("before_rate", ["before_K2", "before_K8", "before_K16"]),
                     ("after_cold_rate", ["after_cold_K2", "after_cold_K8", "after_cold_K16"])):
    out[label] = {n: json.loads((R / f"{n}.json").read_text())["attach_rows_per_s"] for n in names}
print(json.dumps(out, indent=1))
