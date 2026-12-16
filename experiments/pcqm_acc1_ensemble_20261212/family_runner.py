"""One-member runner for the two families whose code lives in other module trees (sub20m, DeMol3D).

predict_members.py starts this as a subprocess, one member and one row set at a time, so the module names that clash
(sidecar, engine, models) never meet this stack. Pure 2D inference only: no pos, no sidecar, no valid_mol.
Writes <out-npz> with pred (float64 eV, row order) + timing; the parent writes the standard npz + meta.

  python family_runner.py --family sub20m|d3 --member NAME --members members.json --rows sel|dev [--limit N]
         --device cpu|cuda --out-npz F [--load-only]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import acc1_common as C

SUB20M = Path("D:/molgap-worktrees/archive-slim-20261117/experiments/pcqm_tgt_sub20m_500k_20261208")
D3 = Path("D:/文档/molgap/experiments/pcqm_tgt_demol_3d_500k_20261205")
M1_FILE = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


# ------------------------------------------------------------------------------------------------ sub20m
def build_sub20m(member, device):
    sys.path.insert(0, str(SUB20M))
    # The archive worktree src lacks modules the baseline engine imports. Listing it last stops sub20m_models from putting
    # it first, so molgap comes from this worktree's src (same commit base as the training source).
    sys.path.append(str(SUB20M.parents[1] / "src"))
    import sub20m_models as sm  # puts the sub20m worktree src + baseline modules first, as the original eval did
    from models import TGTNet
    arms = json.loads((SUB20M / "train_config.json").read_text(encoding="utf-8"))["arms"]
    spec = member["spec"]
    final = load(spec["back_ckpt"])
    norm = tuple(final["identity"]["task"]["norm"])
    if spec["arm"] == "U1_unified_loop":
        model = sm.build_net(arms[spec["arm"]], seed=42)
        model.load_state_dict(final["model"], strict=True)
        front, back = model.to(device).eval(), None
    else:
        arm = arms[spec["arm"]]
        front_spec, back_spec = arms[arm["front"]], arms[arm["back"]]
        front = sm.build_net(dict(front_spec, angle_aux_weight=0), "m1")
        front.load_state_dict(sm.strip_aux_state_dict(load(spec["front_ckpt"])["model"]), strict=True)
        back = TGTNet("m2") if back_spec["kind"] == "pretrained_m2" else sm.build_net(back_spec)
        back.dist_in = sm.ExpectedRBFDistanceInput(back.head[0].normalized_shape[0])
        sm.make_fp16_safe(back)
        back.load_state_dict(final["model"], strict=True)
        front, back = front.to(device).eval(), back.to(device).eval()

    def predict(cpu, device):
        from sidecar import to_device_pure2d
        batch = to_device_pure2d(cpu, device)
        assert "pos" not in batch
        return (sm.pipeline_gap(front, back, batch).float().cpu().numpy() * norm[1] + norm[0])

    params = sum(p.numel() for p in front.parameters()) + (sum(p.numel() for p in back.parameters()) if back is not None else 0)
    return predict, params, dict(cudnn_tf32=True)  # no TF32 setting in the original eval: torch defaults


# ------------------------------------------------------------------------------------------------ DeMol3D
def build_d3(member, device):
    import torch
    sys.path.insert(0, str(D3))
    from demol3d import DeMol3D
    from m1_models import FrozenSampler, TGTNet
    from sidecar import to_device_pure2d
    spec = member["spec"]
    assert C.sha256_file(M1_FILE) == member["front"]["sha256"], "M1_molmean checkpoint differs"
    m1 = TGTNet("m1")
    m1.load_state_dict(load(M1_FILE)["model"], strict=True)
    sampler = FrozenSampler(m1.to(device))
    final = load(spec["back_ckpt"])
    norm = tuple(final["identity"]["task"]["norm"])
    m2 = DeMol3D(use_through_space=True)
    m2.load_state_dict(final["model"])
    m2 = m2.to(device).eval()
    torch.backends.cudnn.allow_tf32 = False  # D3 engine.preflight sets both to False

    def predict(cpu, device):
        batch = to_device_pure2d(cpu, device)
        assert "pos" not in batch
        distances = sampler.distances(batch, stochastic=False, mode="argmax")  # K=1, as eval_gates k1
        gap, _ = m2(batch, distances)
        return gap.float().cpu().numpy() * norm[1] + norm[0]

    return predict, sum(p.numel() for p in m1.parameters()) + sum(p.numel() for p in m2.parameters()), dict(cudnn_tf32=False)


def d3_batches(shard, batch_size):
    """Same size-sorted batches; cellular complexes from the topology (same function that built the cached cells)."""
    import torch
    from cells import attach_batch
    from molgap.demol_cin import extract_cellular_complex
    from torch_geometric.data import Data
    sizes = shard.sizes()
    order = np.random.default_rng(42).permutation(shard.num_rows)
    order = order[np.argsort(sizes[order], kind="stable")]
    out = []
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = shard.make_batch(rows)
        graphs = []
        for r in rows:
            x0, x1, e0, e1 = shard.xptr[r], shard.xptr[r + 1], shard.eptr[r], shard.eptr[r + 1]
            graphs.append(extract_cellular_complex(Data(
                x=torch.from_numpy(shard.x[x0:x1]).long(), edge_index=torch.from_numpy(shard.edge[:, e0:e1]).long(),
                edge_attr=torch.from_numpy(shard.bond[e0:e1]).long())))
        out.append((attach_batch(batch, graphs), rows))
    return out


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("sub20m", "d3"), required=True)
    parser.add_argument("--member", required=True)
    parser.add_argument("--members", default=str(C.HERE / "members.json"))
    parser.add_argument("--rows", choices=("sel", "dev", "qm9"), default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--max-vram-gb", type=float, default=6.0)
    parser.add_argument("--out-npz", type=Path)
    parser.add_argument("--load-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    C.guard_cpu(args.device)
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb / total))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    member = next(m for m in json.loads(Path(args.members).read_text(encoding="utf-8"))["members"] if m["name"] == args.member)
    t = time.time()
    predict, params, flags = (build_sub20m if args.family == "sub20m" else build_d3)(member, args.device)
    load_seconds = time.time() - t
    if args.load_only:
        print("LOADED " + json.dumps(dict(member=args.member, params=params, load_seconds=load_seconds)))
        return 0
    shard = C.TopologyShard(args.rows, limit=args.limit)
    batches = d3_batches(shard, args.batch) if args.family == "d3" else shard.batches(args.batch)
    pred = np.full(shard.num_rows, np.nan)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad():
        for cpu, rows in batches:
            assert "pos" not in cpu
            pred[rows] = predict(cpu, args.device)
    seconds = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if args.device == "cuda" else None
    np.savez(args.out_npz, pred=pred, seconds=seconds, load_seconds=load_seconds, peak_vram_gb=-1.0 if peak is None else peak,
             code_json=json.dumps(C.code_manifest(extra=("sub20m_models", "m1_models", "demol3d", "cells", "molgap.demol_cin"))),
             flags_json=json.dumps(flags), params=params)
    print(f"{args.member} {args.rows}: n={shard.num_rows} {seconds:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
