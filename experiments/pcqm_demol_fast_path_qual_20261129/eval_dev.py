"""Score the fixed 50,000-row DeMol-CIN development shard in FP32."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from molgap.demol_cin import DeMolCIN, _CellDataset
from molgap.packed_graph_dataset import PackedGraphDataset

DEV_MANIFEST = Path("D:/molgap-data/pcqm_fixed_500k_v1/manifest.json")


def development(topology_manifest=None):
    records = json.loads(DEV_MANIFEST.read_text(encoding="utf-8"))["geometry_shards"]
    record = next(r for r in records if r["role"] == "development")
    if (record["source_idx_min"], record["source_idx_max"]) != (500000, 549999):
        raise ValueError("Unexpected development shard range")
    manifest = DEV_MANIFEST
    if topology_manifest is not None:
        manifest = topology_manifest
        records = json.loads(manifest.read_bytes())["assets"]["topology"]
        record = next(r for r in records if (r["source_idx_min"], r["source_idx_max"]) == (500000, 549999))
    shard = manifest.parent / record["file"]
    with shard.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError("Development shard SHA256 differs from manifest")
    base = PackedGraphDataset(shard, mmap=True).topology_only()
    if len(base) != 50000:
        raise ValueError("Expected 50,000 development rows")
    return _CellDataset(base), record["sha256"]


@torch.no_grad()
def predict(model, data, mean, std, *, should_stop=lambda: False):
    preds, ys, indices = [], [], []
    for batch in DataLoader(data, batch_size=256, shuffle=False, num_workers=0):
        if should_stop():
            raise TimeoutError("Deadline reached while scoring development")
        batch = batch.cuda()
        preds.append((model(batch).float() * std + mean).cpu())
        ys.append(batch.y.reshape(-1).float().cpu())
        indices.append(batch.source_idx.reshape(-1).cpu())
    pred, y, idx = (torch.cat(values).numpy() for values in (preds, ys, indices))
    if not np.array_equal(idx, np.arange(500000, 550000)) or pred.shape != y.shape:
        raise ValueError("Development predictions differ from the frozen row order or shape")
    return pred, y, idx


def main():
    model_path, recipe_path, out_path = map(Path, sys.argv[1:4])
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    data, _ = development()
    state = torch.load(model_path, map_location="cpu", weights_only=True)["model"]
    model = DeMolCIN(drop_path=0.0).cuda().eval()
    model.load_state_dict(state, strict=True)
    pred, y, idx = predict(model, data, recipe["target_mean_eV"], recipe["target_std_eV"])
    np.savez(out_path, pred=pred, y=y, idx=idx)
    print(json.dumps({"model": str(model_path), "mae_meV": float(np.abs(pred - y).mean() * 1000), "rows": len(y)}))


if __name__ == "__main__":
    main()
