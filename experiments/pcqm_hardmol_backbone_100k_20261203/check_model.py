"""CPU/GPU shape, invariance, parameter and timing check of models.py on real TRAIN rows (100K mount, shard 0, rows
0-49,999; no development, tail, valid or test row). Forward and backward only: no optimizer step, nothing is trained.
Usage: check_model.py [--rows 512] [--device cpu|cuda] [--time-steps 20]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models  # noqa: E402

DATA = Path("D:/molgap-data/pcqm_fixed_100k_v1/train/train_shard_0000.pt")


class PackedState:
    pass


GLOBALS = [(PackedState, n) for n in ("molgap.pcqm_wedge.WedgeData", "torch_geometric.data.storage.GlobalStorage",
                                      "torch_geometric.data.data.DataEdgeAttr", "torch_geometric.data.data.DataTensorAttr")]


def pack(limit):
    """Same tensors as run.py of the PPGN/SSWL screens (bond code 1 + edge @ [12,2,1], distance capped at 8, 9 = none)."""
    with torch.serialization.safe_globals(GLOBALS):
        graph, slices = torch.load(DATA, weights_only=True, map_location="cpu", mmap=True)
    d = graph._store._mapping
    x, ei, ea, y = d["x"].numpy(), d["edge_index"].numpy(), d["edge_attr"].numpy(), d["y"].numpy()
    xo, eo = slices["x"].numpy(), slices["edge_index"].numpy()
    sizes = np.diff(xo)[:limit]
    width = int(sizes.max())
    n = len(sizes)
    atom = np.zeros((n, width, 9), np.uint8)
    bond = np.zeros((n, width, width), np.uint8)
    for r in range(n):
        s = sizes[r]
        atom[r, :s] = x[xo[r]:xo[r] + s]
        e = slice(eo[r], eo[r + 1])
        u, v = ei[:, e]
        bond[r, u, v] = 1 + ea[e] @ np.array([12, 2, 1])
    dist = np.where(bond > 0, 1, 100).astype(np.uint8)
    idx = np.arange(width)
    dist[:, idx, idx] = 0
    for k in range(width):
        np.minimum(dist, dist[:, :, k, None] + dist[:, None, k, :], out=dist)
    dist = np.where(dist == 100, 9, np.minimum(dist, 8)).astype(np.uint8)
    valid = np.arange(width)[None] < sizes[:, None]
    return [torch.as_tensor(a) for a in (atom, bond, dist, valid)], torch.as_tensor(y[:limit]).float(), sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--time-steps", type=int, default=0)
    ap.add_argument("--ffn", type=int, help="override the atom-arm FFN width")
    a = ap.parse_args()
    dev = torch.device(a.device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    batch, y, sizes = pack(a.rows)
    out = {"rows": a.rows, "max_atoms": int(sizes.max()), "mean_atoms": float(sizes.mean())}
    out["bond_codes_max"] = int(batch[1].max())
    assert int(batch[1].max()) < models.CODES and int(batch[2].max()) < models.DIST
    torch.manual_seed(42)
    prim = models.HardMolBackbone("primitive")
    out["params_primitive"] = models.parameters(prim)
    for ffn in ([a.ffn] if a.ffn else range(512, 1400, 16)):
        count = models.parameters(models.HardMolBackbone("atom", ffn))
        if count >= out["params_primitive"]:
            out["atom_ffn"], out["params_atom"] = ffn, count
            break
    out["atom_ffn_prev"] = ffn - 16
    out["param_gap_pct"] = 100 * (out["params_atom"] / out["params_primitive"] - 1)
    torch.manual_seed(42)
    ctrl = models.HardMolBackbone("atom", out["atom_ffn"])
    shared = dict(ctrl.named_parameters())
    out["shared_init_exact"] = all(torch.equal(p, shared[name]) for name, p in prim.named_parameters()
                                   if name.startswith(("atom.", "readout.")))
    assert out["shared_init_exact"]
    for name, m in (("primitive", prim), ("atom", ctrl)):
        torch.manual_seed(0)
        m = m.to(dev).eval()
        sub = [t[:64].to(dev) for t in batch]
        with torch.no_grad():
            base = m(*sub)
            perm = torch.stack([torch.randperm(sub[0].shape[1], device=dev) for _ in range(64)])
            at = torch.stack([sub[0][i, perm[i]] for i in range(64)])
            bo = torch.stack([sub[1][i][perm[i]][:, perm[i]] for i in range(64)])
            di = torch.stack([sub[2][i][perm[i]][:, perm[i]] for i in range(64)])
            va = torch.stack([sub[3][i, perm[i]] for i in range(64)])
            permuted = m(at, bo, di, va)
            padded_bond = torch.nn.functional.pad(sub[1], (0, 5, 0, 5))
            padded_dist = torch.nn.functional.pad(sub[2], (0, 5, 0, 5), value=9)
            padded = m(torch.nn.functional.pad(sub[0], (0, 0, 0, 5)), padded_bond, padded_dist,
                       torch.nn.functional.pad(sub[3], (0, 5)))
        out[f"{name}_perm_max_abs_diff"] = float((base - permuted).abs().max())
        out[f"{name}_pad_max_abs_diff"] = float((base - padded).abs().max())
        m.train()
        batch128 = [t[:128].to(dev) for t in batch]
        m.zero_grad()
        loss = (m(*batch128) - y[:128].to(dev)).abs().mean()
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        out[f"{name}_loss_finite"] = bool(torch.isfinite(loss))
        out[f"{name}_grads_finite"] = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        out[f"{name}_params_without_grad"] = sum(g is None for g in grads)
        assert out[f"{name}_perm_max_abs_diff"] < 1e-5 and out[f"{name}_pad_max_abs_diff"] < 1e-5
        assert out[f"{name}_loss_finite"] and out[f"{name}_grads_finite"]
        if a.time_steps:
            if dev.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(a.time_steps):
                m.zero_grad()
                (m(*batch128) - y[:128].to(dev)).abs().mean().backward()
            if dev.type == "cuda":
                torch.cuda.synchronize()
                out[f"{name}_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            out[f"{name}_sec_per_fwd_bwd_batch128"] = (time.perf_counter() - t0) / a.time_steps
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
