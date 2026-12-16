"""Shared helpers for ACC-1: pure-2D topology loader, member loading, guards.

Imports (read-only) the frozen ceiling-push inference code. Nothing here reads 3D, DFT sidecars, the tail
holdout (rows >= 3,250,000), official valid, or any row outside dev [500000,550000) and selection [600000,650000).
"""
import hashlib
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # this worktree
CEIL = Path("D:/molgap-worktrees/ceiling-push-20261211/experiments/pcqm_stage1_ceiling_push_20261211")
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"),
                str(ROOT / "experiments" / "pcqm_tgt_neural_dist_500k_20261204"), str(CEIL)]

TAIL_START = 3_250_000
SHARD_ROWS = 50_000
ALLOWED = {"dev": (500_000, 550_000), "sel": (600_000, 650_000)}
FIXED_DIR = Path("D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed")
STORE_DIR = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train")
SOURCES = {  # row set -> (file, expected sha256 or None = read from the manifest)
    "dev": (FIXED_DIR / "train" / "train_shard_0010.pt", "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"),
    "sel": (STORE_DIR / "train_shard_0012.pt", "6d4f10a5606487146fcebb2ae193e1fdb984bbdd9a13bc426b6c49d0349f04b9"),
}
DEV_STORE = (STORE_DIR / "train_shard_0010.pt", "3879dc27106034c27c893bac7d182d54fbbe93906efb83108e9dac541e0894ae")
RECORDED = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/scores")
DEFAULT_OUT = Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds")
LABEL_CSV = Path("D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_rows(start, stop, rowset=None):
    """Refuse any row outside the two allowed ranges; the tail holdout gets its own message."""
    if stop - 1 >= TAIL_START:
        raise PermissionError(f"rows [{start},{stop}) touch the tail holdout (>= {TAIL_START}); refused")
    ok = [(lo, hi) for name, (lo, hi) in ALLOWED.items() if rowset in (None, name)]
    if not any(lo <= start and stop <= hi for lo, hi in ok):
        raise PermissionError(f"rows [{start},{stop}) are outside the allowed ranges {ALLOWED}; refused")


def code_manifest(extra=()):
    """sha256 of every imported source file that decides the numbers."""
    names = ["arms", "exrbf_train", "runtime", "engine", "eval_gates", "infer_diag", "sidecar", "models",
             "molgap.gptrans_execution_backend", "molgap.gptrans_execution_hotpath", "molgap.gptrans_bond_local",
             "molgap.gptrans_variants", "molgap.gptrans_bond_pair_norm", "molgap.gptrans",
             "molgap.data.packed_graph", "molgap.v4_runtime", __name__, "__main__", *extra]
    out = {}
    for name in names:
        module = sys.modules.get(name)
        path = getattr(module, "__file__", None)
        if path:
            out[name] = dict(path=str(Path(path).resolve()), sha256=sha256_file(path))
    return out


class TopologyShard:
    """One 50K shard, topology only. Same featurization as sidecar.Cohort.make_batch, minus pos/valid_mol.

    Cohort never sets random_walk_pe either, so the model sees exactly the fields the recorded runs saw.
    """

    def __init__(self, rowset, limit=None, verify_sha=True):
        from molgap.packed_graph_dataset import PackedGraphDataset
        import torch
        self.torch = torch
        if rowset == "qm9":  # external zero-shot set (QM9 topology arrays built by pcqm_qm9_zeroshot_20261213/build_qm9.py)
            return self._init_qm9(limit)
        path, expected = SOURCES[rowset]
        start = ALLOWED[rowset][0]
        check_rows(start, start + SHARD_ROWS, rowset)
        self.path, self.rowset = Path(path), rowset
        self.sha256 = sha256_file(path) if verify_sha else None
        if verify_sha and self.sha256 != expected:
            raise ValueError(f"{path}: sha256 {self.sha256} != expected {expected}")
        packed = PackedGraphDataset(path, mmap=True).topology_only()
        data, spans = packed._data, packed.slices
        self.source_idx = data.source_idx.numpy().astype(np.int64).copy()
        if not np.array_equal(self.source_idx, np.arange(start, start + SHARD_ROWS)):
            raise ValueError(f"{path}: source_idx is not arange({start}, {start + SHARD_ROWS})")
        check_rows(int(self.source_idx.min()), int(self.source_idx.max()) + 1, rowset)
        xp, ep = spans["x"].numpy(), spans["edge_index"].numpy()
        self.x = data.x.numpy().astype(np.int32)
        self.edge = data.edge_index.numpy().astype(np.int32)
        self.bond = data.edge_attr.numpy().astype(np.int32)
        self.xptr, self.eptr = np.asarray(xp, dtype=np.int64), np.asarray(ep, dtype=np.int64)
        self.labels = data.y.reshape(-1).float().numpy().copy()
        if not np.isfinite(self.labels).all():
            raise ValueError(f"{path}: non-finite labels")
        self.num_rows = SHARD_ROWS if limit is None else int(limit)
        self.start = start

    def _init_qm9(self, limit):
        z = np.load("D:/molgap-artifacts/qm9-20261213/qm9_topology.npz")
        self.path, self.rowset, self.sha256, self.start = Path("qm9_topology.npz"), "qm9", None, 0
        self.x, self.edge, self.bond = z["x"], z["edge"], z["bond"]
        self.xptr, self.eptr, self.labels = z["xptr"], z["eptr"], z["y"].astype(np.float32)
        self.source_idx = z["row"]
        self.num_rows = len(self.labels) if limit is None else int(limit)

    def sizes(self):
        return np.diff(self.xptr)[: self.num_rows]

    def make_batch(self, rows):
        from torch_geometric.data import Batch
        from molgap.gptrans_execution_backend import prepare_layout
        t = self.torch.from_numpy
        xi, ptr = _packed(self.xptr, rows)
        ei, eptr = _packed(self.eptr, rows)
        edges = self.edge[:, ei] + np.repeat(ptr[:-1], np.diff(eptr))
        batch = Batch(x=t(self.x[xi]), edge_index=t(edges), edge_attr=t(self.bond[ei]), y=t(self.labels[rows]),
                      ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))))
        assert "pos" not in batch, "pos must never be built"
        return prepare_layout(batch)

    def batches(self, batch_size, seed=42):
        """Size-sorted fixed batches, same permutation and stable sort as sidecar.Cohort.batches."""
        sizes = self.sizes()
        order = np.random.default_rng(seed).permutation(self.num_rows)
        order = order[np.argsort(sizes[order], kind="stable")]
        return [(self.make_batch(order[o:o + batch_size]), order[o:o + batch_size])
                for o in range(0, len(order), batch_size)]


def _packed(ptr, rows):
    starts = ptr[rows]
    counts = ptr[rows + 1] - starts
    packed = np.r_[0, counts.cumsum()]
    local = np.arange(packed[-1]) - np.repeat(packed[:-1], counts)
    return np.repeat(starts, counts) + local, packed


# ---------------------------------------------------------------------------------------------------- models
def _load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def front_arch(saved):
    """Arch from the checkpoint's own identity ('M1_*' = the accepted base 64-bin model)."""
    import arms
    arm = saved["identity"]["arm"]
    arch = "base" if arm.startswith("M1_") else arm
    assert arch in arms.ARCHS, f"unknown front arch {arm}"
    return arch


def load_front(ckpt, device, arch=None):
    """Device-aware copy of arms.load_model + arms.load_predictor (eval, recycles=1, fine -> coarse 64 bins)."""
    import arms
    saved = _load(ckpt)
    arch = arch or front_arch(saved)
    model = arms.DistanceNet(arch)
    weights = saved.get("model", saved)
    if arch == "base" and not any(k.startswith("core.") for k in weights):
        model.core.load_state_dict(weights, strict=True)
    else:
        model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()

    def predict(batch, g, i, j):
        logits, value = model(batch, g, i, j, 1)
        probs = logits.softmax(-1)
        return arms.coarse(probs) if arch.endswith("fine") else probs

    predict.model, predict.arch = model, arch
    return predict


def load_back(ckpts, device):
    """C1 (one ckpt) or C1 weight soup (several): same build order as c1_eval.py / c1_soup.py.

    Returns (net, mean, std)."""
    import exrbf_train as X
    from models import TGTNet
    saved = [_load(p) for p in ckpts]
    mean, std = saved[0]["identity"]["task"]["norm"]
    for s in saved[1:]:
        assert tuple(s["identity"]["task"]["norm"]) == (mean, std)
    state = saved[0]["model"]
    if len(saved) > 1:
        state = {k: sum(s["model"][k].float() for s in saved) / len(saved) if saved[0]["model"][k].is_floating_point()
                 else saved[0]["model"][k] for k in saved[0]["model"]}
    net = TGTNet("m2").to(device)
    net.dist_in = X.ExpectedRBFDistanceInput.from_pretrained(net.dist_in)
    net.load_state_dict(state, strict=True)
    return net.eval(), mean, std


def member_paths(member):
    return member["front"]["ckpt"], member["back"]["ckpts"]


def guard_cpu(device):
    import torch
    if device == "cpu":
        assert torch.cuda.is_available() is False, "CPU mode needs CUDA_VISIBLE_DEVICES=-1 (an empty string does not hide the GPU)"
