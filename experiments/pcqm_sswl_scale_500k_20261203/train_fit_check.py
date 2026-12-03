"""Post-retrieval attribution input (protocol, "Attribution rule"); not part of the kernel and not a verdict. Strict-loads each
retrieved base arm's pass-60 EMA (`<arm>/checkpoint.pt`) and scores it in eval mode (no DropPath) on train rows 0-49,999.
Train rows are not protected; no development-selection, tail, valid or test row is read.
Usage: train_fit_check.py DATA_ROOT RETRIEVED_DIR OUT_JSON   (then: analyze.py --train-fit OUT_JSON ...)"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import run
from models import SSWL, SSWL_ATOMS

root, retrieved, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
manifest = json.loads((root / "manifest.json").read_text())
train = run.load_role(root, manifest, [0], 50000, np.array(SSWL_ATOMS))
run.DEV_START = 0  # evaluate() indexes rows by DEV_START; the rows here are train rows 0-49,999
out = {"note": "eval-mode pass-60 EMA of each base arm on train rows 0-49,999; attribution input only", "rows": "train 0-49,999"}
for arm, config in (("sswl_m", "m"), ("sswl_x", "x")):
    path = retrieved / arm / "checkpoint.pt"
    if not path.is_file():
        continue
    state = torch.load(path, map_location="cuda", weights_only=True)
    assert len(state["log"]) == 60, f"{arm}: checkpoint is at pass {len(state['log'])}, not 60"
    model = SSWL("dual", config).cuda().eval()
    model.load_state_dict(state["ema"], strict=True)
    preds = run.evaluate(model, train, torch.tensor(state["center"], device="cuda"), False)
    y = torch.empty_like(preds)
    for b in train:
        y[b[5]] = b[4]
    out[arm] = dict(train_0_49999_mae_meV=1000 * (preds - y).abs().mean().item(), log_pass=60)
out_path.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
