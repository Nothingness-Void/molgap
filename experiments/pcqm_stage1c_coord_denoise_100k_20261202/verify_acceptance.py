"""Independent read-only verification of the retrieved Stage 1C T4x2 run."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from molgap.packed_graph_dataset import PackedGraphDataset

ARMS = ("p1_joint_control", "coord_pos_denoise_joint")
DEV_SHA = "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"
SEED = 42


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boot(delta, draws=10_000):
    rng = np.random.default_rng(SEED)
    means = np.empty(draws)
    for i in range(0, draws, 100):
        means[i:i + 100] = delta[rng.integers(0, len(delta), size=(100, len(delta)))].mean(1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return dict(delta_meV=1000 * float(delta.mean()), lo_meV=1000 * float(lo), hi_meV=1000 * float(hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dev-shard", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True, help="Stage 1A aligned pure-2D scratch arm directory")
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args()
    if sha(a.dev_shard) != DEV_SHA:
        raise SystemExit("dev shard hash mismatch")
    graphs = list(PackedGraphDataset(a.dev_shard).topology_only())
    assert np.array_equal([int(g.source_idx) for g in graphs], np.arange(500_000, 550_000))
    y = np.array([float(g.y.reshape(-1)[0]) for g in graphs], dtype=np.float64)
    natoms = np.array([g.x.shape[0] for g in graphs])
    nedges = np.array([g.edge_index.shape[1] // 2 for g in graphs])
    rings = nedges - natoms + 1  # cyclomatic number (connected molecules)
    deg_cache = [np.bincount(g.edge_index[0].numpy(), minlength=g.x.shape[0]) for g in graphs]
    import networkx as nx
    rot = np.empty(len(graphs))
    for i, g in enumerate(graphs):
        G = nx.Graph(); G.add_nodes_from(range(g.x.shape[0])); G.add_edges_from(g.edge_index.numpy().T.tolist())
        d = deg_cache[i]
        rot[i] = sum(1 for u, v in nx.bridges(G) if d[u] > 1 and d[v] > 1)
    root = a.output / "stage1c"
    prov = json.loads((root / "run_provenance.json").read_text())
    res = dict(gpus=prov["gpus"], source_commit=prov["source_commit"], arms={}, paired={}, slices={})
    P, err, inits, mods, batches = {}, {}, set(), [], set()
    for arm in ARMS:
        s = json.loads((root / arm / "summary.json").read_text())
        p = s["passes"]
        assert len(p) == 60 and [q["pass_index"] for q in p] == list(range(1, 61))
        inits.add(s["initialization_sha256"]); batches.add(s["dataset"]["batch_membership_sha256"])
        mods.append([q["batch_modality_sha256"] for q in p])
        pr = {k: np.load(root / arm / f"dev_preds_{k}.npy").reshape(-1).astype(np.float64) for k in ("pass60", "best")}
        for k, v in pr.items():
            assert v.shape == (50_000,) and np.isfinite(v).all()
        P[arm] = pr; err[arm] = np.abs(pr["pass60"] - y)
        best_err = np.abs(pr["best"] - y)
        wall = sum(q["wall_seconds"] for q in p)
        res["arms"][arm] = dict(
            passes=60, pass60_mae_meV=1000 * float(err[arm].mean()), log_pass60_meV=1000 * p[-1]["dev_mae_eV"],
            best_mae_meV=1000 * float(best_err.mean()), log_best_meV=1000 * s["best_mae_eV"], best_pass=s["best_pass"],
            mean_pass_wall_s=wall / 60, mean_pass_train_s=sum(q["train_seconds"] for q in p) / 60, total_wall_s=wall,
            peak_gb=s["peak_reserved_bytes"] / 1e9, device=s["device"], precision=s["precision"],
            final_gap_l1=p[-1]["normalized_gap_l1"], final_coord_mse=p[-1]["coordinate_mse"],
            coord_mse_curve=[q["coordinate_mse"] for q in p] if arm == ARMS[1] else None,
            best_model_sha256=sha(root / arm / "best_model.pt"), final_ema_sha256=sha(root / arm / "final_ema.pt"),
            pass60_preds_sha256=sha(root / arm / "dev_preds_pass60.npy"))
    sc = np.load(a.scratch_dir / "dev_preds_pass60.npy").reshape(-1).astype(np.float64)
    err["scratch"] = np.abs(sc - y)
    res["scratch_stage1a_pass60_meV"] = 1000 * float(err["scratch"].mean())
    res["scratch_stage1a_best_meV"] = 1000 * float(np.abs(np.load(a.scratch_dir / "dev_preds_best.npy").reshape(-1) - y).mean())
    c, d = ARMS
    res["paired"] = {
        "denoise_minus_control_pass60": boot(err[d] - err[c]),
        "denoise_minus_control_best": boot(np.abs(P[d]["best"] - y) - np.abs(P[c]["best"] - y)),
        "denoise_minus_scratch_pass60": boot(err[d] - err["scratch"]),
        "control_minus_scratch_pass60": boot(err[c] - err["scratch"])}
    res["checks"] = dict(
        shared_initialization=len(inits) == 1, initialization_sha256=sorted(inits)[0], shared_batch_membership=len(batches) == 1,
        batch_membership_sha256=sorted(batches)[0], identical_modality_sequence=mods[0] == mods[1],
        dev_rows="500000..549999", dev_shard_sha256=DEV_SHA, error_corr_control_denoise=float(np.corrcoef(
            P[c]["pass60"] - y, P[d]["pass60"] - y)[0, 1]),
        mean_signed_error_meV={k: 1000 * float((P[k]["pass60"] - y).mean()) if k in P else 1000 * float((sc - y).mean())
                               for k in (c, d, "scratch")})
    masks = {"gap<4": y < 4, "gap4-6": (y >= 4) & (y < 6), "gap>=6": y >= 6, "acyclic": rings == 0, "rings>=1": rings >= 1,
             "rotatable==0": rot == 0, "rotatable>=3": rot >= 3, "control_err<200": err[c] < .2, "control_err>=200": err[c] >= .2}
    for n, m in masks.items():
        if m.any():
            res["slices"][n] = dict(n=int(m.sum()), control=1000 * float(err[c][m].mean()), denoise=1000 * float(err[d][m].mean()),
                                    scratch=1000 * float(err["scratch"][m].mean()),
                                    denoise_minus_control=1000 * float((err[d][m] - err[c][m]).mean()))
    a.out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("arms", "paired", "checks", "slices")}, indent=1)[:200])


if __name__ == "__main__":
    main()
