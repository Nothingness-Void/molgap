"""Independent read-only verification of the retrieved Stage 1A T4x2 run."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from molgap.packed_graph_dataset import PackedGraphDataset

ARMS = ("scratch", "teacher_2d_cos", "shuffled_3d_cos", "real_3d_cos")
DEV_SHA = "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"
PAIRS = [("real_3d_cos", "scratch"), ("real_3d_cos", "teacher_2d_cos"), ("real_3d_cos", "shuffled_3d_cos"),
         ("teacher_2d_cos", "scratch"), ("shuffled_3d_cos", "scratch")]


def boot(delta, draws=10_000, seed=42):
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(0, draws, 100):
        means[i:i + 100] = delta[rng.integers(0, len(delta), size=(100, len(delta)))].mean(1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return dict(delta_meV=1000 * float(delta.mean()), lo_meV=1000 * float(lo), hi_meV=1000 * float(hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dev-shard", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args()
    if hashlib.sha256(a.dev_shard.read_bytes()).hexdigest() != DEV_SHA:
        raise SystemExit("dev shard hash mismatch")
    graphs = list(PackedGraphDataset(a.dev_shard).topology_only())
    idx = np.array([int(g.source_idx) for g in graphs])
    assert np.array_equal(idx, np.arange(500_000, 550_000))
    truth = np.array([float(g.y) for g in graphs], dtype=np.float64)
    natoms = np.array([g.x.shape[0] for g in graphs])
    nedges = np.array([g.edge_index.shape[1] // 2 for g in graphs])
    rings = nedges - natoms + 1  # cyclomatic number (connected molecules)
    root = a.output / "stage1a"
    prov = json.loads((root / "run_provenance.json").read_text())
    res = dict(gpus=prov["gpus"], arms={}, paired={}, slices={})
    err, inits = {}, set()
    for arm in ARMS:
        s = json.loads((root / arm / "summary.json").read_text())
        log = [json.loads(l) for l in (root / arm / "train_log.jsonl").read_text().splitlines() if l.strip()]
        p60 = np.load(root / arm / "dev_preds_pass60.npy").astype(np.float64)
        pb = np.load(root / arm / "dev_preds_best.npy").astype(np.float64)
        assert p60.shape == (50_000,) and np.isfinite(p60).all() and np.isfinite(pb).all()
        err[arm] = np.abs(p60 - truth)
        inits.add(s["initialization_sha256"])
        passes = s["passes"]
        assert [p["pass_index"] for p in passes] == list(range(1, 61)) and len(log) == 60
        maes = [p["dev_mae_eV"] for p in passes]
        res["arms"][arm] = dict(
            passes=len(passes), pass60_mae_meV=1000 * float(err[arm].mean()), log_pass60_meV=1000 * maes[-1],
            best_mae_meV=1000 * s["best_mae_eV"], best_pass=s["best_pass"],
            best_pred_mae_meV=1000 * float(np.abs(pb - truth).mean()),
            mean_pass_wall_s=float(np.mean([p["wall_seconds"] for p in passes])),
            mean_pass_train_s=float(np.mean([p["train_seconds"] for p in passes])),
            total_wall_s=float(sum(p["wall_seconds"] for p in passes)),
            final_pair_mse=passes[-1]["pair_mse"], final_gap_l1=passes[-1]["normalized_gap_l1"],
            peak_gb=s["peak_reserved_bytes"] / 1e9)
    res["initialization_sha256_unique"] = sorted(inits)
    for hi, lo in PAIRS:
        res["paired"][f"{hi}_minus_{lo}"] = boot(err[hi] - err[lo])
    # slices: per-slice MAE per arm (meV) and delta vs scratch
    masks = {
        "natoms<=15": natoms <= 15, "natoms16-20": (natoms > 15) & (natoms <= 20), "natoms>20": natoms > 20,
        "acyclic/1ring": rings <= 1, "2-3rings": (rings >= 2) & (rings <= 3), "4+rings": rings >= 4,
        "gap<4": truth < 4, "gap4-6": (truth >= 4) & (truth < 6), "gap>=6": truth >= 6,
        "scratch_err<200": err["scratch"] < .2, "scratch_err>=200": err["scratch"] >= .2,
    }
    for name, m in masks.items():
        if m.any():
            res["slices"][name] = dict(n=int(m.sum()), **{arm: 1000 * float(err[arm][m].mean()) for arm in ARMS})
    # error-band contribution of the real-vs-teacher gap
    d = err["real_3d_cos"] - err["teacher_2d_cos"]
    res["real_minus_teacher_by_teacher_err_band"] = {
        n: dict(n=int(m.sum()), delta_meV=1000 * float(d[m].mean()), share_of_total_delta=float(d[m].sum() / d.sum()))
        for n, m in {"teacher_err<200": err["teacher_2d_cos"] < .2, "teacher_err>=200": err["teacher_2d_cos"] >= .2}.items()}
    res["error_correlation"] = {f"{a_}~{b_}": float(np.corrcoef(err[a_], err[b_])[0, 1])
                                for a_, b_ in [("real_3d_cos", "teacher_2d_cos"), ("real_3d_cos", "scratch")]}
    a.out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
