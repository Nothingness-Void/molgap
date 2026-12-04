"""Planning evidence only, never a verdict or a selection: score the EMA of a short local run in eval mode on the run's own train
view and on its development view. Usage: capacity_probe.py DATA_ROOT TINY ARM_DIR [ARM_DIR ...]  (ARM_DIR = <output>/<arm>)"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import run
from models import SSWL, SSWL_ATOMS

root, tiny = Path(sys.argv[1]), int(sys.argv[2])
manifest = json.loads((root / "manifest.json").read_text())
sizes = np.array(SSWL_ATOMS)
train = run.load_role(root, manifest, [0], tiny, sizes)
dev = run.load_role(root, manifest, [10], tiny, sizes)
for arm_dir in map(Path, sys.argv[3:]):
    state = torch.load(arm_dir / "checkpoint.pt", map_location="cuda", weights_only=True)
    model = SSWL("dual", run.ARMS[arm_dir.name][0]).cuda().eval()
    model.load_state_dict(state["ema"], strict=True)
    row = dict(arm=arm_dir.name, params=sum(p.numel() for p in model.parameters()),
               dev_by_pass_meV=[round(1000 * r["dev_mae_eV"], 2) for r in state["log"]])
    for role, buckets, start in (("train", train, 0), ("dev", dev, run.DEV_START)):
        run.DEV_START = start
        preds = run.evaluate(model, buckets, torch.tensor(state["center"], device="cuda"), True)
        y = torch.empty_like(preds)
        for b in buckets:
            y[b[5] - start] = b[4]
        row[role + "_eval_mae_meV"] = round(1000 * (preds - y).abs().mean().item(), 2)
    print(json.dumps(row), flush=True)
