"""Pinned cohort, teacher, and loss settings shared by Stage 1B entry points."""

from hashlib import sha256

import torch

ROWS = 100_000
ACTIVE = 15_000
DEV_START, DEV_STOP = 500_000, 550_000
SEED = 42
LAYERS = 12
WIDTH = 256
MAX_3D_ERROR_EV = 0.150
TEACHER_SHA = "1a4ee0c38f1a1892211549826cbf9e13f8fba50009f1a95ee6f83ed48c59d068"
TRAIN = (
    ("train/train_shard_0000.pt", "8cc4c6373c22c8f72ac302f514bb657c5b40a9a1c620c6228b760380ebec705e"),
    ("train/train_shard_0001.pt", "c8cb535c1da6e0f3f851aee530c7903ba6dae9e0856b0bcb695564103b8bd8bd"),
)
DEV = (
    ("train/train_shard_0010.pt", "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"),
)
TARGET_FORMAT = "molgap-stage1b-ccmd-v1"
ARRAY_FILES = ("molecules.npy", "atoms.npy", "rows.npz")
OWNER = "nothingnessvoid"
DATASET = OWNER + "/molgap-stage1b-ccmd-targets-100k-20261202"
FIXED = {
    OWNER + "/pcqm4mv2-ogb-fixed-100k-v1": (11978218, 4),
    OWNER + "/pcqm4mv2-ogb-fixed-500k-scnet-v1": (11978224, 3),
}


def sha(path):
    with path.open("rb") as handle:
        digest = sha256()
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def update_topology_digest(digest, graph):
    # Ordered atom features and bond endpoints bind the aligned vectors to atom indices.
    for field in (graph.x, graph.edge_index, graph.edge_attr):
        digest.update(field.to(dtype=torch.int32).contiguous().numpy().tobytes())
