"""Score a DeMol-CIN selected_model.pt on dev rows 500,000..549,999 only (shard 0010 of pcqm_fixed_500k_v1), FP32.
python eval_dev.py <selected_model.pt> <recipe.json> <out.npz>   (repo python, cwd = worktree root)
Nothing but that one shard is opened; the shard sha256 is checked against the 500K manifest. No tail/valid/test rows.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from torch_geometric.loader import DataLoader  # noqa: E402
from molgap.demol_cin import DeMolCIN, _CellDataset  # noqa: E402
from molgap.packed_graph_dataset import PackedGraphDataset  # noqa: E402

model_path, recipe_path, out_path = map(Path, sys.argv[1:4])
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
manifest = Path("D:/molgap-data/pcqm_fixed_500k_v1/manifest.json")
record = next(r for r in json.loads(manifest.read_text(encoding="utf-8"))["geometry_shards"] if r["role"] == "development")
shard_path = manifest.parent / record["file"]
assert (record["source_idx_min"], record["source_idx_max"]) == (500000, 549999), record
assert hashlib.sha256(shard_path.read_bytes()).hexdigest() == record["sha256"], "dev shard sha differs"
base = PackedGraphDataset(shard_path, mmap=True).topology_only()
assert len(base) == 50000
data = _CellDataset(base)
state = torch.load(model_path, map_location="cpu", weights_only=True)["model"]
model = DeMolCIN(drop_path=0.0).cuda().eval()
model.load_state_dict(state, strict=True)
mean, std = recipe["target_mean_eV"], recipe["target_std_eV"]
preds, ys, idx = [], [], []
with torch.no_grad():
    for batch in DataLoader(data, batch_size=256, shuffle=False, num_workers=0):
        batch = batch.cuda()
        preds.append((model(batch).float() * std + mean).cpu())
        ys.append(batch.y.reshape(-1).float().cpu())
        idx.append(batch.source_idx.reshape(-1).cpu())
pred, y, idx = torch.cat(preds).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy()
assert idx[0] == 500000 and idx[-1] == 549999 and len(idx) == 50000
np.savez(out_path, pred=pred, y=y, idx=idx)
print(json.dumps({"model": str(model_path), "mae_meV": float(np.abs(pred - y).mean() * 1000), "rows": len(y)}))
