"""Memory/time/hash probe for DeMol attach_inputs over K train shards (0000..K-1 only; never tail).

Loads shards like load_training_data (PackedGraphDataset mmap, topology_only, ConcatDataset), calls attach_inputs
once, prints one JSON line. Usage: probe.py K [out.json]. Env MOLGAP_CELL_CACHE selects the cache (fixed code only).
"""
import hashlib, json, sys, threading, time
from pathlib import Path
import psutil, torch
from torch.utils.data import ConcatDataset

ROOT = Path("D:/molgap-data/pcqm_minus_tail_stage/ogb-train-full/store/topology/train")


def content_hash(ds):
    h = hashlib.sha256()
    tensors = {**{k: v for k, v in ds._values.items()}, **{p: getattr(ds, p) for p, *_ in ds._ROW_GROUPS}}
    for k in sorted(tensors):
        t = tensors[k].contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def tree_sampler(proc, state):
    """Peak of summed working set over this process and its children (pool workers), sampled every 0.25 s."""
    while not state["stop"]:
        try:
            total = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive=True))
        except psutil.Error:
            continue
        state["peak"] = max(state["peak"], total)
        time.sleep(0.25)


def main():
    K = int(sys.argv[1]); assert 1 <= K <= 65, "train shards 0000-0064 only; 0065-0067 are the tail holdout"
    import molgap.demol_cin as dc
    from molgap.data.packed_graph import PackedGraphDataset
    from molgap.family_training_data import TrainingData
    proc = psutil.Process()
    state = {"stop": False, "peak": 0}
    threading.Thread(target=tree_sampler, args=(proc, state), daemon=True).start()
    t0 = time.perf_counter()
    parts = [PackedGraphDataset(ROOT / f"train_shard_{i:04d}.pt", mmap=True).topology_only() for i in range(K)]
    n = sum(len(p) for p in parts)
    data = TrainingData(ConcatDataset(parts), None, "0" * 64, n, 0, 0, None, 0.0, 1.0)
    del parts
    t1 = time.perf_counter(); load_wset = proc.memory_info().rss
    data = dc.attach_inputs(None, None, data)
    t2 = time.perf_counter()
    mi = proc.memory_info(); state["stop"] = True
    out = {"module": dc.__file__, "shards": K, "rows": n, "load_s": round(t1 - t0, 1), "attach_s": round(t2 - t1, 1),
           "attach_rows_per_s": round(n / (t2 - t1)), "rss_after_load_GB": round(load_wset / 1e9, 3),
           "rss_end_GB": round(mi.rss / 1e9, 3), "peak_wset_GB": round(mi.peak_wset / 1e9, 3),
           "peak_tree_GB": round(state["peak"] / 1e9, 3), "peak_private_GB": round(mi.peak_pagefile / 1e9, 3), "hash": content_hash(data.train)}
    print(json.dumps(out))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
