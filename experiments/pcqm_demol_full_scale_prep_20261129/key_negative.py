"""C1 negative case: the cache key changes with the shard bytes, the ring cap, or the extraction source."""
import json
import molgap.demol_cin as dc
from molgap.data.packed_graph import PackedGraphDataset

root = "D:/molgap-data/pcqm_minus_tail_stage/ogb-train-full/store/topology/train/train_shard_{:04d}.pt"
load = lambda i: PackedGraphDataset(root.format(i), mmap=True).topology_only()
a, a2, b = load(0), load(0), load(1)
base = dc._part_key(a)
same = dc._part_key(a2) == base
other_shard = dc._part_key(b) != base
dc.MAX_RINGS = 15
cap_changed = dc._part_key(a) != base
dc.MAX_RINGS = 16
orig = dc._spse_counts
def patched(n, bonds):  # different source text for the same function name
    return orig(n, bonds)
dc._spse_counts = patched
src_changed = dc._part_key(a) != base
print(json.dumps({"same_bytes_same_key": same, "other_shard_other_key": other_shard,
                  "MAX_RINGS_15_other_key": cap_changed, "edited_extraction_function_other_key": src_changed}))
