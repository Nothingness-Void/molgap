"""ACC-1 input checks (CPU only): featurization of the full-set store vs the 500K fixed set, and labels vs the raw CSV.

  $env:CUDA_VISIBLE_DEVICES='-1'; python verify_inputs.py
Reads only shards 0000, 0010, 0012 and the first 650,000 CSV rows. Writes inputs_check.json.
"""
import json

import numpy as np

import acc1_common as C


def compare_shards(store_path, fixed_path):
    from molgap.packed_graph_dataset import PackedGraphDataset
    a = PackedGraphDataset(store_path, mmap=True).topology_only()
    b = PackedGraphDataset(fixed_path, mmap=True).topology_only()
    fields = sorted(set(a._data.keys()) & set(b._data.keys()))
    only_fixed = sorted(set(b._data.keys()) - set(a._data.keys()))
    result = dict(fields_compared=fields, only_in_fixed=only_fixed, only_in_store=sorted(set(a._data.keys()) - set(b._data.keys())),
                  equal={}, slices_equal=all(np.array_equal(a.slices[k].numpy(), b.slices[k].numpy()) for k in fields))
    for k in fields:
        x, y = a._data[k], b._data[k]
        result["equal"][k] = bool(x.dtype == y.dtype and x.shape == y.shape and bool((x == y).all()))
    result["all_equal"] = bool(all(result["equal"].values()) and result["slices_equal"])
    return result


def compare_batches():
    """Same builder on both files: the tensors the model sees must be identical."""
    saved = C.SOURCES["dev"]
    try:
        fixed = C.TopologyShard("dev", limit=256).batches(256)
        C.SOURCES["dev"] = C.DEV_STORE
        store = C.TopologyShard("dev", limit=256).batches(256)
    finally:
        C.SOURCES["dev"] = saved
    import torch
    same = len(fixed) == len(store) == 1
    (fb, fr), (sb, sr) = fixed[0], store[0]
    same &= bool(np.array_equal(fr, sr))
    for k in ("x", "edge_index", "edge_attr", "y", "ptr", "batch"):
        same &= bool(torch.equal(fb[k], sb[k]))
    for k in ("mask", "flat_index"):
        same &= bool(torch.equal(fb.execution_layout[k], sb.execution_layout[k]))
    same &= all(bool(torch.equal(p, q)) for p, q in zip(fb.execution_layout["edges"], sb.execution_layout["edges"]))
    return same


def main():
    import pandas as pd
    out = {}
    fixed_manifest = json.loads((C.FIXED_DIR / "manifest.json").read_text(encoding="utf-8"))
    store_manifest = json.loads((C.STORE_DIR.parents[2] / "manifest.json").read_text(encoding="utf-8"))
    fixed_sha = {g["file"]: g["sha256"] for g in fixed_manifest["geometry_shards"]}
    geo = {a["file"]: a["sha256"] for a in store_manifest["assets"]["geometry"]}
    topo = {a["file"]: a["sha256"] for a in store_manifest["assets"]["topology"]}
    out["manifest_geometry_sha_fixed_equals_store"] = {
        k: fixed_sha[f"train/train_shard_{k}.pt"] == geo[f"store/geometry/train/train_shard_{k}.pt"] for k in ("0000", "0010")}
    out["file_sha256"] = {
        "fixed_0010": C.sha256_file(C.SOURCES["dev"][0]), "store_topology_0010": C.sha256_file(C.DEV_STORE[0]),
        "store_topology_0012": C.sha256_file(C.SOURCES["sel"][0]), "fixed_0000": C.sha256_file(C.FIXED_DIR / "train/train_shard_0000.pt"),
        "store_topology_0000": C.sha256_file(C.STORE_DIR / "train_shard_0000.pt")}
    out["file_sha256_matches_manifest"] = {
        "fixed_0010": out["file_sha256"]["fixed_0010"] == fixed_sha["train/train_shard_0010.pt"],
        "store_topology_0010": out["file_sha256"]["store_topology_0010"] == topo["store/topology/train/train_shard_0010.pt"],
        "store_topology_0012": out["file_sha256"]["store_topology_0012"] == topo["store/topology/train/train_shard_0012.pt"],
        "fixed_0000": out["file_sha256"]["fixed_0000"] == fixed_sha["train/train_shard_0000.pt"],
        "store_topology_0000": out["file_sha256"]["store_topology_0000"] == topo["store/topology/train/train_shard_0000.pt"]}
    out["fixed_manifest_sha256_equals_FIXED_SHA_used_by_every_family"] = (
        C.sha256_file(C.FIXED_DIR / "manifest.json") == "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751")
    out["tensors_store_vs_fixed_0010"] = compare_shards(C.DEV_STORE[0], C.SOURCES["dev"][0])
    out["tensors_store_vs_fixed_0000"] = compare_shards(C.STORE_DIR / "train_shard_0000.pt", C.FIXED_DIR / "train/train_shard_0000.pt")
    out["model_batches_equal_first_256_dev"] = compare_batches()
    # labels: raw CSV, first 650,000 rows only (never the tail)
    frame = pd.read_csv(C.LABEL_CSV, usecols=["idx", "homolumogap"], nrows=650_000)
    assert len(frame) == 650_000 and np.array_equal(frame["idx"].to_numpy(), np.arange(650_000))
    csv = frame["homolumogap"].to_numpy(np.float64)
    out["labels"] = {}
    for rs in ("dev", "sel"):
        shard = C.TopologyShard(rs)
        start = shard.start
        ref = csv[start:start + C.SHARD_ROWS]
        diff = np.abs(shard.labels.astype(np.float64) - ref)
        out["labels"][rs] = dict(rows=C.SHARD_ROWS, first_row=start, max_abs_diff_eV=float(diff.max()),
                                 equal_after_float32_cast=bool(np.array_equal(shard.labels, ref.astype(np.float32))),
                                 source_idx_is_arange=bool(np.array_equal(shard.source_idx, np.arange(start, start + C.SHARD_ROWS))),
                                 file_sha256=shard.sha256, nonfinite_csv=int((~np.isfinite(ref)).sum()))
    out["pass"] = bool(out["fixed_manifest_sha256_equals_FIXED_SHA_used_by_every_family"] and 
        all(out["manifest_geometry_sha_fixed_equals_store"].values()) and all(out["file_sha256_matches_manifest"].values())
        and out["tensors_store_vs_fixed_0010"]["all_equal"] and out["tensors_store_vs_fixed_0000"]["all_equal"]
        and out["model_batches_equal_first_256_dev"]
        and all(v["max_abs_diff_eV"] < 1e-6 and v["source_idx_is_arange"] and v["nonfinite_csv"] == 0 for v in out["labels"].values()))
    (C.HERE / "inputs_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
