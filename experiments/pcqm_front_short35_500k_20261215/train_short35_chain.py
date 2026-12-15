"""Short-front chain: front M1 for 35 passes (full cosine), then the frozen-front C1 back half, then dev + sel scoring.
Owners: ../pcqm_tgt_neural_dist_500k_20261204/stage1_train.py and ../pcqm_tgt_stage3_exrbf_500k_20261206/exrbf_train.py.
Rules are frozen in protocol.md. Each finished step is skipped on rerun; training resumes from its own checkpoint.
Run through platforms/local/gpu_lock.py. Usage: python train_short35_chain.py [--out DIR] [--step front|back|score|all]"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRONT_DIR = ROOT / "experiments/pcqm_tgt_neural_dist_500k_20261204"
BACK_DIR = ROOT / "experiments/pcqm_tgt_stage3_exrbf_500k_20261206"
ARTIFACTS = Path("D:/molgap-artifacts")
SEL_SHARD = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train/train_shard_0012.pt")
PASSES = 35
ARM = "C1_exrbf_frozen"


def paths():
    sys.path[:0] = [str(BACK_DIR), str(FRONT_DIR), str(ROOT / "src")]


def front_checkpoint(out):
    return out / "M1_molmean" / "final_ema.pt"


def back(out):
    """Run the owner back-half trainer with this run's front registered as the accepted M1 (hash still checked)."""
    paths()
    import torch

    import exrbf_train
    import runtime as rt

    m1 = front_checkpoint(out)
    ck = torch.load(m1, map_location="cpu", weights_only=False)
    identity = ck["identity"]
    if ck["passes"] != PASSES or identity.get("rows") is not None or identity["arm"] != "M1_molmean" or identity["seed"] != 42:
        raise ValueError(f"Front checkpoint is not the registered 35-pass 500K front: {identity}")
    rt.CHECKPOINTS["m1"] = (str(m1), rt.sha256_file(m1))
    return exrbf_train.main(["--arm", ARM, "--m1", str(m1), "--out", str(out / "c1")])


def sel_batches(batch_size=256):
    """Pure-2D batches for rows [600000, 650000) from the official topology shard (no coordinates exist in it)."""
    import numpy as np
    import torch
    from torch_geometric.data import Batch

    from molgap.gptrans_execution_backend import prepare_layout
    from molgap.packed_graph_dataset import PackedGraphDataset
    from molgap.router import assert_disjoint_split
    from sidecar import packed_indices

    packed = PackedGraphDataset(SEL_SHARD, mmap=True).topology_only()
    data, spans = packed._data, packed.slices
    source = data.source_idx.numpy().astype(np.int64)
    if not np.array_equal(source, np.arange(600000, 650000)):
        raise ValueError("Sel shard rows differ")
    assert_disjoint_split(np.arange(500000), source, gap=1)
    x, edge, bond = (a.numpy().astype(np.int32) for a in (data.x, data.edge_index, data.edge_attr))
    xptr, eptr = spans["x"].numpy(), spans["edge_index"].numpy()
    labels = data.y.reshape(-1).float().numpy().copy()
    order = np.argsort(np.diff(xptr), kind="stable")
    out = []
    for o in range(0, len(order), batch_size):
        rows = order[o:o + batch_size]
        xi, ptr = packed_indices(xptr, rows)
        ei, e_ptr = packed_indices(eptr, rows)
        t = torch.from_numpy
        batch = Batch(x=t(x[xi]), edge_index=t(edge[:, ei] + np.repeat(ptr[:-1], np.diff(e_ptr))), edge_attr=t(bond[ei]),
                      y=t(labels[rows]), ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))))
        out.append((prepare_layout(batch), rows))
    return out, source, labels


def score(out):
    """Paired scoring against the stored 60-pass baseline and the polar-H run; applies the frozen rules."""
    paths()
    import engine  # noqa: F401
    import numpy as np
    import torch

    import exrbf_train
    import runtime as rt
    from molgap.router import block_bootstrap_widest

    record = json.loads((out / "c1" / ARM / "gate3_cloud.json").read_text(encoding="utf-8"))
    norm = tuple(record["task"]["norm"])
    m1 = rt.load_ema("m1", front_checkpoint(out))
    m3 = rt.load_ema("m2", rt.ARTIFACTS / rt.CHECKPOINTS["m2"][0])
    m3.dist_in = exrbf_train.ExpectedRBFDistanceInput.from_pretrained(m3.dist_in)
    m3.load_state_dict(torch.load(out / "c1" / ARM / "final_ema.pt", weights_only=False)["model"], strict=True)
    batches, source, labels = sel_batches()
    sel_pred = exrbf_train.predictions(m1.eval(), m3.eval(), batches, norm, 1)[0]
    np.savez(out / "sel_predictions.npz", source_idx=source, pred_eV=sel_pred, truth_eV=labels)
    dev = np.load(out / "c1" / ARM / "dev_predictions.npz")
    mine = {"dev": (dev["source_idx"], dev["k1_single"], dev["truth_eV"]), "sel": (source, sel_pred, labels)}
    refs = {"baseline60": ARTIFACTS / "acc1-ensemble-20261212/preds/c1@m1_molmean",
            "polar": ARTIFACTS / "polar-h-proof-20261215/run_500k_e2e/C1_polarH_exrbf"}
    result = {}
    for split, (src, pred, truth) in mine.items():
        order = np.argsort(src)
        src, pred, truth = src[order], pred[order].astype(np.float64), truth[order].astype(np.float64)
        other = {}
        for name, root in refs.items():
            z = np.load(root / (f"{split}.npz" if name == "baseline60" else f"{split}_predictions_c1_polar_h.npz"))
            o = np.argsort(z["source_idx"])
            if not np.array_equal(z["source_idx"][o], src):
                raise ValueError(f"{name} {split} rows differ")
            other[name] = np.abs(z["pred_eV"][o] - truth) * 1000
        mine_err = np.abs(pred - truth) * 1000

        def compare(a, b):
            d = a - b
            ci = block_bootstrap_widest(d, src, n_bootstrap=2000, seed=0)["ci95"]
            return dict(delta_meV=round(float(d.mean()), 3), ci95=[round(float(ci[0]), 3), round(float(ci[1]), 3)])

        result[split] = dict(mae_meV=round(float(mine_err.mean()), 3),
                             short35_minus_baseline60=compare(mine_err, other["baseline60"]),
                             polar_minus_short35=compare(other["polar"], mine_err),
                             polar_minus_baseline60=compare(other["polar"], other["baseline60"]))
    a = [result[s]["short35_minus_baseline60"] for s in ("dev", "sel")]
    h = [result[s]["polar_minus_short35"] for s in ("dev", "sel")]
    recovered = [result[s]["short35_minus_baseline60"]["delta_meV"] / result[s]["polar_minus_baseline60"]["delta_meV"] for s in ("dev", "sel")]
    result["rules"] = dict(
        schedule_non_inferior=all(x["ci95"][1] < 1.0 for x in a),
        accuracy_gain=all(x["ci95"][1] < 0 and x["delta_meV"] <= -2.0 for x in a),
        polar_h_supported=all(x["ci95"][1] < 0 for x in h),
        polar_h_no_independent_evidence=all(r >= 0.7 for r in recovered) and all(x["ci95"][0] < 0 < x["ci95"][1] for x in h),
        share_of_polar_gain_recovered=[round(float(r), 3) for r in recovered])
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "front-short35-20261215")
    parser.add_argument("--step", choices=("front", "back", "score", "all"), default="all")
    args = parser.parse_args()
    if args.step == "back":
        return back(args.out)
    if args.step == "score":
        return score(args.out)
    if args.step == "front":
        return subprocess.call([sys.executable, "-B", str(FRONT_DIR / "stage1_train.py"), "--arm", "M1_molmean",
                                "--passes", str(PASSES), "--out", str(args.out)])
    done = {"front": args.out / "M1_molmean" / "gate1.json", "back": args.out / "c1" / ARM / "gate3_cloud.json",
            "score": args.out / "result.json"}
    for step, marker in done.items():
        if marker.exists():
            print(f"skip {step}: {marker} exists", flush=True)
            continue
        code = subprocess.call([sys.executable, "-B", __file__, "--out", str(args.out), "--step", step])
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
