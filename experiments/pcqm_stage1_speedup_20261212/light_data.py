"""Load only train shard 0 (rows 0..49,999) with the real Cohort code: for speed benchmarks and CPU equivalence checks.
Reads no dev row, no tail row (the tail is rows >= 3,250,000 of a different dataset) and never the official valid/test."""
import sys

import fast_cache

fast_cache.sys.path[:0] = [str(fast_cache.NEURAL), str(fast_cache.ROOT / "src")]
import sidecar  # noqa: E402
from engine import LOCAL  # noqa: E402,F401  (importing engine sets CUBLAS_WORKSPACE_CONFIG before torch)


def train_shard0(rows=None):
    """Cohort over train shard 0 only (SHA-checked like the real run)."""
    original = sidecar.read_json

    def one_shard(path):
        data = original(path)
        if isinstance(data, dict) and "geometry_shards" in data:
            data = dict(data, geometry_shards=[i for i in data["geometry_shards"] if i["role"] == "train"][:1])
        return data

    sidecar.read_json = one_shard
    try:
        paths = {k: v for k, v in LOCAL.items()}
        shards = sidecar.sidecar_shards(paths["sidecar_dir"], paths["train_manifest"], paths["dev_manifest"], paths["dev_dir"])
        return sidecar.Cohort(paths["fixed"], shards, "train", rows=rows)
    finally:
        sidecar.read_json = original
