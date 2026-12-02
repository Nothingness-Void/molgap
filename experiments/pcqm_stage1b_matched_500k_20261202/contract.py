"""Frozen split, architectures, targets and Kaggle pair assignments."""

import hashlib
import json

ROWS = 500_000
ACTIVE = 75_000
DEV_START, DEV_STOP = ROWS, 550_000
SHARD_ROWS = 50_000
SEED = 42
LAYERS = (2, 4, 6, 8, 10, 12)
WIDTH, ATOM_WIDTH = 256, 128
MAX_3D_ERROR_EV = 0.150
TEACHER_SHA = "1a4ee0c38f1a1892211549826cbf9e13f8fba50009f1a95ee6f83ed48c59d068"
FIXED_SHA = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
DFT_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"
FORMAT = "molgap-stage1b-matched-500k-ccmd-v1"
ARMS = ("teacher_2d_ccmd_500k", "uniform_3d_ccmd_500k", "scratch_500k", "q1_gated_15pct_3d_ccmd_500k")
BANKS = dict(zip(ARMS, ("2d", "3d", None, "q1"), strict=True))
ACCOUNTS = {
    "nothingnessvoid": (11978224, 3, "full", "2d-vs-3d", "2D vs 3D", ARMS[:2]),
    "kaseichou": (11980476, 1, "q1", "scr-vs-q1", "Scr vs Q1", ARMS[2:]),
}
ARCHITECTURE = "degree_bond_local_pair_update_norm_ema999"
BATCH, PASSES, WARMUP = 256, 60, 4
LR, WD, EMA, AUX = 0.001, 0.05, 0.999, 0.05


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fixed_files(root):
    path = root / "manifest.json"
    if sha(path) != FIXED_SHA:
        raise ValueError(f"Fixed manifest digest differs: {path}")
    return read(path)["geometry_shards"]


def targets_ref(owner):
    return f"{owner}/molgap-s1b-500k-ccmd-{ACCOUNTS[owner][2]}-20261202"


def fixed_ref(owner):
    return f"{owner}/pcqm4mv2-ogb-fixed-500k-scnet-v1"


def topology_digest(graphs):
    digest = hashlib.sha256()
    for graph in graphs:
        for field in ("x", "edge_index", "edge_attr"):
            digest.update(graph[field].int().contiguous().numpy().tobytes())
        digest.update(graph.y.float().reshape(-1).numpy().tobytes())
    return digest.hexdigest()
