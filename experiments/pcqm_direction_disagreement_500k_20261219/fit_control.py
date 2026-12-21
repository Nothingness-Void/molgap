"""CPU: Amendment 2. Fit ONE control calibrator on the combined out-of-fold pairs of both halves (no dev, no tail rows)."""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import calib  # noqa: E402
import screen as sc  # noqa: E402

groups = dict(np.load(sc.EVID / "mol_groups.npz"))
graph_h = groups["graph"]
parts = []
for name in "AB":
    d = sc.load_half(name, "")
    lo, hi = sc.HALF[name][0]
    in_train = np.zeros(len(graph_h), bool)
    in_train[lo:hi] = True
    mol = d["mol"].astype(np.int64)
    keep = (graph_h[mol] != sc.EMPTY_KEY) & ~np.isin(graph_h[mol], np.unique(graph_h[in_train & (graph_h != sc.EMPTY_KEY)]))
    assert mol.max() < 500_000
    parts.append(sc.subset(d, keep))
combined = {k: np.concatenate([p[k] for p in parts]) for k in sc.KEYS}
model = calib.fit(combined, "control")
with open(sc.EVID / "final_control.pkl", "wb") as stream:
    pickle.dump(model, stream)
info = dict(pairs=int(len(combined["mol"])), molecules=int(len(np.unique(combined["mol"]))), max_row=int(combined["mol"].max()),
            n_iter=int(model.n_iter_))
(sc.HERE / "fit_control_info.json").write_text(json.dumps(info))
print(info)
