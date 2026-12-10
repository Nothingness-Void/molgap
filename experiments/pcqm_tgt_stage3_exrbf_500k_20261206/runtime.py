"""Bindings to the accepted 500K source, checkpoints and authorized rows."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.path[:0] = [str(PARENT), str(ROOT / "src")]
sys.dont_write_bytecode = True

import engine  # noqa: E402  # Sets CUBLAS_WORKSPACE_CONFIG before torch.
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_gates import load_ema  # noqa: E402
from sidecar import (  # noqa: E402
    Cohort, DEV_START, FIXED_SHA, PackedGraphDataset, SHARD_FORMAT, SHARD_ROWS,
    read_json, sha256_file, sidecar_shards,
)

ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
CHECKPOINTS = {
    "m1": ("retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt",
           "cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f"),
    "m2": ("retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt",
           "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68"),
    "m3": ("retrieved_stage3_molmean_v1/tgt_m3_500k/M3_molmean_s015_sample/final_ema.pt",
           "02fd7b77748bc2a1fcd2a2bd2592f115977dd7e60b04c0c6e1830bd7cf1d913c"),
}


def add_inputs(parser, *roles):
    for key, default in engine.LOCAL.items():
        parser.add_argument("--" + key.replace("_", "-"), type=Path, default=Path(default))
    for role in roles:
        parser.add_argument("--" + role, type=Path, default=ARTIFACTS / CHECKPOINTS[role][0])
    parser.add_argument("--bundle", type=Path, help="Directory prepared by kaggle_500k_inputs.py")


def resolve_bundle(args):
    if args.bundle is not None:
        args.fixed = args.bundle / "fixed"
        args.sidecar_dir = args.dev_dir = args.bundle / "sidecar"
        args.train_manifest = args.sidecar_dir / "train_manifest.json"
        args.dev_manifest = args.dev_dir / "dev_manifest.json"
        for role in CHECKPOINTS:
            if hasattr(args, role):
                setattr(args, role, args.bundle / "checkpoints" / (role + ".pt"))


def accepted_model(role, path):
    if sha256_file(path) != CHECKPOINTS[role][1]:
        raise ValueError(f"{role} differs from the accepted 500K checkpoint: {path}")
    return load_ema("m1" if role == "m1" else "m2", path)


def load_shards(args):
    return sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)


def normalization(train):
    return float(train.labels.mean(dtype=np.float64)), float(train.labels.std(dtype=np.float64))


class Batches:
    """Parent size-sorted batch order, with CPU layouts built on demand."""

    def __init__(self, cohort, batch_size, seed=42, rows=None):
        self.cohort = cohort
        if rows is None:
            rows = np.random.default_rng(seed).permutation(cohort.num_rows)
        order = rows[np.argsort(cohort.sizes()[rows], kind="stable")]
        self.rows = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rows = self.rows[index]
        return self.cohort.make_batch(rows), rows


class VerificationPrefix(Cohort):
    """Materialize only the authorized prefix of the first train/dev shard."""

    def __init__(self, fixed, shards, role):
        self.role = role
        self.start, self.num_rows = {"train": (0, 1000), "development": (DEV_START, 500)}[role]
        manifest = fixed / "manifest.json"
        if sha256_file(manifest) != FIXED_SHA:
            raise ValueError("Fixed 500K manifest differs")
        item = next(item for item in read_json(manifest)["geometry_shards"] if item["role"] == role)
        packed = PackedGraphDataset(fixed / item["file"], mmap=True).topology_only()
        data, spans = packed._data, packed.slices
        count = self.num_rows
        self.xptr, self.eptr = (spans[key][:count + 1].numpy() for key in ("x", "edge_index"))
        self.x = data.x[:self.xptr[-1]].numpy()
        self.edge = data.edge_index[:, :self.eptr[-1]].numpy()
        self.bond = data.edge_attr[:self.eptr[-1]].numpy()
        self.labels = data.y[:count].reshape(-1).float().numpy()
        side_path, _ = shards[self.start // SHARD_ROWS]
        side = torch.load(side_path, map_location="cpu", weights_only=True, mmap=True)
        indices = np.arange(self.start, self.start + count)
        if (side["format"] != SHARD_FORMAT
                or not np.array_equal(data.source_idx[:count].view(-1).numpy(), indices)
                or not np.array_equal(side["source_idx"][:count].view(-1).numpy(), indices)
                or not np.array_equal(side["atom_offsets"][:count + 1].numpy(), self.xptr)):
            raise ValueError(f"Fixed topology and DFT sidecar disagree on {role} verification prefix")
        pos = side["pos"][:self.xptr[-1]].numpy()
        self.valid = side["valid"][:count].numpy()
        bad_atoms = ~np.isfinite(pos).all(axis=1)
        if np.any(np.logical_or.reduceat(bad_atoms, self.xptr[:-1]) & self.valid):
            raise ValueError(f"Non-finite coordinates on valid {role} verification rows")
        self.pos = np.where(bad_atoms[:, None], 0.0, pos)


def configure_precision(precision):
    major, _ = torch.cuda.get_device_capability()
    if precision != "fp32" and major < 8:
        raise ValueError(f"{precision} requires Ampere or newer. Select fp32 on T4.")
    torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
    torch.backends.cudnn.allow_tf32 = precision == "tf32"


def hardware():
    return dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                torch=torch.__version__, cuda=torch.version.cuda)
