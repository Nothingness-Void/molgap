"""Independent read-only verification of the retrieved Stage 1B T4x2 run."""
import argparse, hashlib, json
from pathlib import Path
import networkx as nx
import numpy as np
from molgap.packed_graph_dataset import PackedGraphDataset

ARMS = ("scratch", "uniform_3d_ccmd", "q1_gated_3d_ccmd", "random_15pct_3d_ccmd")
STAGE1A = ("scratch", "teacher_2d_cos", "real_3d_cos")
DEV_SHA = "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"
PAIRS = [("uniform_3d_ccmd", "scratch"), ("q1_gated_3d_ccmd", "scratch"), ("random_15pct_3d_ccmd", "scratch"),
         ("q1_gated_3d_ccmd", "uniform_3d_ccmd"), ("q1_gated_3d_ccmd", "random_15pct_3d_ccmd"),
         ("uniform_3d_ccmd", "random_15pct_3d_ccmd"),
         ("uniform_3d_ccmd", "1A:teacher_2d_cos"), ("q1_gated_3d_ccmd", "1A:teacher_2d_cos"),
         ("uniform_3d_ccmd", "1A:real_3d_cos"), ("scratch", "1A:scratch")]


def boot(delta, draws=10_000, seed=42):
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(0, draws, 100):
        means[i:i + 100] = delta[rng.integers(0, len(delta), size=(100, len(delta)))].mean(1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return dict(delta_meV=1000 * float(delta.mean()), lo_meV=1000 * float(lo), hi_meV=1000 * float(hi))


def structure_masks(graphs):
    """Topology-only slices from OGB features: x[:,7] aromatic, x[:,8] in ring, edge_attr[:,0]==0 single bond."""
    acyclic, nonarom, rot5, ring7 = [], [], [], []
    for g in graphs:
        x, ei, ea = g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy()
        ring = x[:, 8] > 0
        acyclic.append(not ring.any())
        nonarom.append(not (x[:, 7] > 0).any())
        deg = np.bincount(ei[0], minlength=len(x))
        rot = (ei[0] < ei[1]) & (ea[:, 0] == 0) & (deg[ei[0]] > 1) & (deg[ei[1]] > 1) & ~(ring[ei[0]] & ring[ei[1]])
        rot5.append(int(rot.sum()) >= 5)
        graph = nx.Graph(ei.T.tolist())
        ring7.append(bool(ring.any()) and max(len(c) for c in nx.minimum_cycle_basis(graph)) >= 7)
    return {"acyclic": acyclic, "non_aromatic": nonarom, "rotatable>=5": rot5, "ring>=7": ring7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stage1a-output", type=Path, required=True)
    ap.add_argument("--dev-shard", type=Path, required=True)
    ap.add_argument("--wall-seconds", type=float, required=True, help="last stream time in _kernel_log.json")
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args()
    if hashlib.sha256(a.dev_shard.read_bytes()).hexdigest() != DEV_SHA:
        raise SystemExit("dev shard hash mismatch")
    graphs = list(PackedGraphDataset(a.dev_shard).topology_only())
    assert np.array_equal([int(g.source_idx) for g in graphs], np.arange(500_000, 550_000))
    truth = np.array([float(g.y) for g in graphs], dtype=np.float64)
    root = a.output / "stage1b"
    prov = json.loads((root / "run_provenance.json").read_text())
    assert prov["gpus"] == ["Tesla T4", "Tesla T4"]
    res = dict(gpus=prov["gpus"], batch_size=256, passes=60, precision="fp32", platform="kaggle",
               hardware="Tesla T4 x2", source_commit=prov["source_commit"], wall_seconds=a.wall_seconds,
               wall_hours=a.wall_seconds / 3600, arms={}, paired={}, slices={}, checkpoint_sha256={})
    err, inits = {}, set()
    for arm in ARMS:
        s = json.loads((root / arm / "summary.json").read_text())
        p60 = np.load(root / arm / "dev_preds_pass60.npy").astype(np.float64)
        pb = np.load(root / arm / "dev_preds_best.npy").astype(np.float64)
        assert p60.shape == (50_000,) and np.isfinite(p60).all() and np.isfinite(pb).all()
        assert s["device"] == "Tesla T4"
        err[arm] = np.abs(p60 - truth)
        inits.add(s["initialization_sha256"])
        passes = s["passes"]
        assert [p["pass_index"] for p in passes] == list(range(1, 61))
        res["checkpoint_sha256"][arm] = {name: hashlib.sha256((root / arm / name).read_bytes()).hexdigest()
                                         for name in ("final_ema.pt", "best_model.pt")}
        res["arms"][arm] = dict(
            passes=len(passes), pass60_mae_meV=1000 * float(err[arm].mean()), log_pass60_meV=1000 * passes[-1]["dev_mae_eV"],
            best_mae_meV=1000 * s["best_mae_eV"], best_pass=s["best_pass"],
            best_pred_mae_meV=1000 * float(np.abs(pb - truth).mean()),
            mean_pass_wall_s=float(np.mean([p["wall_seconds"] for p in passes])),
            mean_pass_train_s=float(np.mean([p["train_seconds"] for p in passes])),
            total_wall_s=float(sum(p["wall_seconds"] for p in passes)), peak_gb=s["peak_reserved_bytes"] / 1e9)
    assert len(inits) == 1
    res["initialization_sha256_unique"] = sorted(inits)
    for name in STAGE1A:
        err["1A:" + name] = np.abs(np.load(a.stage1a_output / "stage1a" / name / "dev_preds_pass60.npy").astype(np.float64) - truth)
    res["stage1a_pass60_mae_meV"] = {n: 1000 * float(err["1A:" + n].mean()) for n in STAGE1A}
    for hi, lo in PAIRS:
        res["paired"][f"{hi}_minus_{lo}"] = boot(err[hi] - err[lo])
    masks = {"gap<4": truth < 4, "gap4-6": (truth >= 4) & (truth < 6), "gap>=6": truth >= 6}
    masks.update({k: np.array(v) for k, v in structure_masks(graphs).items()})
    cols = [*ARMS, "1A:teacher_2d_cos", "1A:real_3d_cos"]
    for name, m in masks.items():
        res["slices"][name] = dict(n=int(m.sum()), **{k: 1000 * float(err[k][m].mean()) for k in cols},
                                   **{f"{k}_minus_scratch": boot((err[k] - err["scratch"])[m], 2000) for k in ARMS[1:]})
    res["q1_supported"] = all(res["paired"][f"q1_gated_3d_ccmd_minus_{r}"]["hi_meV"] < 0 for r in ("scratch", "uniform_3d_ccmd", "random_15pct_3d_ccmd"))
    res["verdict"] = "SUPPORTED" if res["q1_supported"] else "NEGATIVE_UNDER_CONTRACT"
    a.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
