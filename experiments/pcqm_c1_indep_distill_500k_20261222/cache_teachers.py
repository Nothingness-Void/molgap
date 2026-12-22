"""Step 0: K=1 predictions of three C1 teachers on fixed rows, one front pass per batch. Resumable per shard.

  cache_teachers.py --out DIR              GPU, through local_sched.py
  cache_teachers.py --out DIR --analyze    CPU report from the cached shards
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = Path("D:/molgap-artifacts")
TOPO = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train")
M1 = ART / "c1-passes40-20261216/dataset/m1_heavy.pt"
M1_SHA = "cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f"
S1 = ART / "c1-indep-m2-kaggle-slot1-retrieved/molgap-c1-indep-m2-slot1-500k"
S2 = ART / "c1-indep-m2-kaggle-slot2-retrieved/molgap-c1-indep-m2-slot2-500k"
TEACHERS = {"m2s42": S1 / "m2s42/B/C1_exrbf_frozen", "m2s44": S2 / "m2s44/B/C1_exrbf_frozen", "m2s45": S2 / "m2s45/B/C1_exrbf_frozen"}
SHARDS = {"train": list(range(10)), "dev": [10], "unseen": list(range(13, 59, 5))}
for p in (ROOT / "experiments/pcqm_tgt_stage3_exrbf_500k_20261206", ROOT / "experiments/pcqm_tgt_neural_dist_500k_20261204", ROOT / "src"):
    sys.path.insert(0, str(p))


def shard_batches(number, batch_size=256):
    """Pure-2D batches of one official topology shard (no coordinates exist in it)."""
    import torch
    from torch_geometric.data import Batch

    from molgap.gptrans_execution_backend import prepare_layout
    from molgap.packed_graph_dataset import PackedGraphDataset
    from sidecar import packed_indices

    packed = PackedGraphDataset(TOPO / f"train_shard_{number:04d}.pt", mmap=True).topology_only()
    data, spans = packed._data, packed.slices
    source = data.source_idx.numpy().astype(np.int64)
    assert np.array_equal(source, np.arange(number * 50_000, number * 50_000 + len(source))) and source[-1] < 3_250_000
    x, edge, bond = (a.numpy().astype(np.int32) for a in (data.x, data.edge_index, data.edge_attr))
    xptr, eptr = spans["x"].numpy(), spans["edge_index"].numpy()
    labels = data.y.reshape(-1).float().numpy().copy()
    order = np.argsort(np.diff(xptr), kind="stable")

    def batches():
        for o in range(0, len(order), batch_size):
            rows = order[o:o + batch_size]
            xi, ptr = packed_indices(xptr, rows)
            ei, e_ptr = packed_indices(eptr, rows)
            t = torch.from_numpy
            batch = Batch(x=t(x[xi]), edge_index=t(edge[:, ei] + np.repeat(ptr[:-1], np.diff(e_ptr))), edge_attr=t(bond[ei]),
                          y=t(labels[rows]), ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))))
            yield prepare_layout(batch), rows

    return batches(), source, labels


def cache(out):
    import engine  # noqa: F401
    import torch

    import exrbf_train as ex
    import runtime as rt
    from models import TGTNet

    import importlib.util
    _spec = importlib.util.spec_from_file_location("polar_chain", ROOT / "experiments/pcqm_polar_h_replicate_500k_20261216/polar_chain.py")
    _chain = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_chain)
    _chain.patch(None)  # the bare backbone builder needs the seed-42 patch every recent run uses
    assert rt.sha256_file(M1) == M1_SHA
    m1 = rt.load_ema("m1", M1).eval()
    teachers = {}
    for name, folder in TEACHERS.items():
        model = TGTNet("m2")
        model.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(model.dist_in)
        model.load_state_dict(torch.load(folder / "final_ema.pt", map_location="cpu", weights_only=False)["model"], strict=True)
        norm = json.loads((folder / "gate3_cloud.json").read_text(encoding="utf-8"))["task"]["norm"]
        teachers[name] = (model.cuda().eval(), norm)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "train", "unseen"):
        for number in SHARDS[split]:
            target = out / f"{split}_{number:02d}.npz"
            if target.exists():
                continue
            batches, source, labels = shard_batches(number)
            preds = {name: np.full(len(source), np.nan, np.float32) for name in teachers}
            with torch.no_grad():
                for cpu, rows in batches:
                    batch = ex.to_device_pure2d(ex.development_cpu_view(cpu))
                    mask = batch.execution_layout["mask"]
                    indices = ex.pair_index(batch, only_valid=False)
                    probs = ex.pair_log_probs(m1, batch, indices).exp()
                    for name, (model, norm) in teachers.items():
                        gap, _ = model(batch, delta=model.dist_in(probs, mask, indices))
                        preds[name][rows] = (gap.float() * norm[1] + norm[0]).cpu().numpy()
            np.savez(target.with_suffix(".tmp.npz"), source_idx=source, truth_eV=labels, **preds)
            target.with_suffix(".tmp.npz").replace(target)
            print(f"DONE {target.name}", flush=True)
            if split == "dev":
                check(out)
    analyze(out)


def check(out):
    z = np.load(out / "dev_10.npz")
    for name, folder in TEACHERS.items():
        old = np.load(folder / "dev_predictions.npz")
        assert np.array_equal(old["source_idx"], z["source_idx"])
        diff = float(np.abs(old["k1_single"] - z[name]).mean() * 1000)
        print(f"REPRODUCE {name} mean_abs_diff_meV {diff:.4f}", flush=True)
        assert diff <= 1.0, "teacher predictions do not reproduce"


def analyze(out):
    report = {}
    for split in SHARDS:
        parts = [np.load(out / f"{split}_{n:02d}.npz") for n in SHARDS[split]]
        keep = lambda a: np.concatenate([p[a][p["source_idx"] >= 501_000] if split == "dev" else p[a] for p in parts]).astype(np.float64)
        y = keep("truth_eV")
        P = np.stack([keep(name) for name in TEACHERS])
        single = float(np.mean([np.abs(p - y).mean() for p in P]) * 1000)
        ensemble = float(np.abs(P.mean(0) - y).mean() * 1000)
        errors = np.corrcoef(P - y)
        report[split] = dict(n=len(y), single_mae_meV=single, ensemble3_mae_meV=ensemble, gain_meV=ensemble - single,
                             teacher_spread_meV=float(P.std(0, ddof=1).mean() * 1000),
                             ensemble_minus_one_teacher_abs_meV=float(np.abs(P.mean(0) - P[0]).mean() * 1000),
                             error_corr=float(errors[np.triu_indices(len(P), 1)].mean()))
    report["in_fit_lane"] = "KEEP" if report["train"]["gain_meV"] <= report["dev"]["gain_meV"] / 3 else "DROP"
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("REPORT " + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    analyze(args.out) if args.analyze else cache(args.out)


if __name__ == "__main__":
    main()
