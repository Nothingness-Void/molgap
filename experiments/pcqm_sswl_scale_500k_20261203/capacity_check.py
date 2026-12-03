"""Planning evidence only (no verdict, no selection): is the accepted small SSWL data-limited? Strict-loads the retrieved
sswl_dual checkpoints (pass-40 snapshot, pass-60 final) and scores the EMA in eval mode, no DropPath, on train rows
0-49,999 and on development rows 500,000-549,999. Train rows are not protected; no tail, valid or test row is read.
Usage: capacity_check.py DATA_ROOT RETRIEVED_B_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import run
from models import SSWL, SSWL_ATOMS

root, retrieved = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((root / "manifest.json").read_text())
sizes = np.array(SSWL_ATOMS)
train = run.load_role(root, manifest, [0], 50000, sizes)
dev = run.load_role(root, manifest, [10], 50000, sizes)
center = sum(b[4].sum() for b in run.load_role(root, manifest, range(10), 50000, sizes)) / 500000
out = {}
for label, path in (("pass40", retrieved / "sswl_dual" / "snapshot_pass40.pt"), ("pass60", retrieved / "sswl_dual" / "checkpoint.pt")):
    state = torch.load(path, map_location="cuda", weights_only=True)
    model = SSWL("dual", "small").cuda().eval()
    model.load_state_dict(state["ema"], strict=True)
    row = {}
    for role, buckets, start in (("train_0_49999", train, 0), ("dev_500000_549999", dev, run.DEV_START)):
        run.DEV_START = start
        preds = run.evaluate(model, buckets, torch.tensor(state["center"], device="cuda"), False)
        y = torch.empty_like(preds)
        for b in buckets:
            y[b[5] - start] = b[4]
        row[role + "_mae_meV"] = 1000 * (preds - y).abs().mean().item()
    saved = np.load(retrieved / "sswl_dual" / f"dev_preds_pass{len(state['log']):02d}.npy").astype(np.float64)
    row["max_abs_diff_vs_saved_dev_preds_eV"] = float(np.abs(preds.cpu().numpy().astype(np.float64) - saved).max())  # dev run is last in the loop
    row["log_pass"] = len(state["log"])
    out[label] = row
print(json.dumps(out, indent=1))
