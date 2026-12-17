"""Score the polar-H replicate under protocol.md (both addenda). Run through platforms/local/gpu_lock.py or local_sched.

  score_replicate.py --step check   sanity: re-predict sel with two stored seed-42 chains, must match their files
  score_replicate.py --step sel     pure-2D sel inference for every lane that has final weights (cached per lane)
  score_replicate.py --step judge   apply the frozen rule; writes result.json

Retrieved outputs: --heavy-root (first retrieval, pair.py retrieve) and --polar-root (retrieval after the resume).
Dev = kernel K=1 predictions (rows 500,000-549,999). Sel = rows 600,000-649,999 from the official topology shard.
No tail, official valid or test row is read.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRONT_DIR = ROOT / "experiments/pcqm_tgt_neural_dist_500k_20261204"
BACK_DIR = ROOT / "experiments/pcqm_tgt_stage3_exrbf_500k_20261206"
ARTIFACTS = Path("D:/molgap-artifacts")
WORK = ARTIFACTS / "polar-h-replicate-20261216"
SEL_SHARD = Path("D:/molgap-data/pcqm_full_train_v1/store/topology/train/train_shard_0012.pt")
SUFFIX = {43: "", 44: "44", 45: "45", 46: "46"}
ARM = "C1_exrbf_frozen"
H_FEAT, H_BOND, POLAR_Z_IDX = (0, 0, 1, 5, 0, 0, 5, 0, 0), (0, 0, 0), {6, 7, 15}  # N, O, S; OGB features of a bonded H
REFS = {  # seed-42 chains, report only
    "heavy_short35_s42": ("front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz", "k1_single",
                          "front-short35-20261215/sel_predictions.npz", "pred_eV"),
    "heavy_60pass_s42": ("acc1-ensemble-20261212/preds/c1@m1_molmean/dev.npz", "pred_eV",
                         "acc1-ensemble-20261212/preds/c1@m1_molmean/sel.npz", "pred_eV"),
    "polar_s42": ("polar-h-proof-20261215/run_500k_e2e/C1_polarH_exrbf/dev_predictions_c1_polar_h.npz", "pred_eV",
                  "polar-h-proof-20261215/run_500k_e2e/C1_polarH_exrbf/sel_predictions_c1_polar_h.npz", "pred_eV"),
}


def setup():
    sys.path[:0] = [str(BACK_DIR), str(FRONT_DIR), str(ROOT / "src")]


def lane_dir(root, seed, lane):
    found = sorted((Path(root) / f"s{seed}").glob(f"*/{lane}{SUFFIX[seed]}"))
    if len(found) != 1:
        raise FileNotFoundError(f"{lane} s{seed} under {root}: {found}")
    return found[0]


def read_norm(gate3):
    return tuple(json.loads(Path(gate3).read_text(encoding="utf-8"))["task"]["norm"])


def lane_files(root, seed, lane):
    base = lane_dir(root, seed, lane)
    return base / "B/M1_molmean/final_ema.pt", base / f"C/{ARM}/final_ema.pt", base / f"C/{ARM}/gate3_cloud.json", \
        base / f"C/{ARM}/dev_predictions.npz"


def sel_batches(polar, batch_size=256):
    """Pure-2D batches for the sel shard. polar=True expands every N/O/S atom's H count into explicit H nodes (2D rule)."""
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
    assert_disjoint_split(np.arange(500000), source)
    old_x, old_e, old_b = (a.numpy().astype(np.int32) for a in (data.x, data.edge_index, data.edge_attr))
    old_xp, old_ep = spans["x"].numpy(), spans["edge_index"].numpy()
    labels = data.y.reshape(-1).float().numpy().copy()
    xs, es, bs = [], [], []
    new_xp, new_ep = np.zeros(len(labels) + 1, dtype=np.int64), np.zeros(len(labels) + 1, dtype=np.int64)
    for r in range(len(labels)):
        x0, x1, e0, e1 = int(old_xp[r]), int(old_xp[r + 1]), int(old_ep[r]), int(old_ep[r + 1])
        xr, er, br = old_x[x0:x1].copy(), old_e[:, e0:e1].copy(), old_b[e0:e1].copy()
        nh = len(xr)
        if er.size and er.max() >= nh:
            er = er - x0
        parents = []
        if polar:
            for j in range(nh):
                if int(xr[j, 0]) in POLAR_Z_IDX and int(xr[j, 4]) > 0:
                    count = int(xr[j, 4])
                    parents += [j] * count
                    xr[j, 2] = min(11, int(xr[j, 2]) + count)
                    xr[j, 4] = 0
        if parents:
            xr = np.concatenate([xr, np.tile(np.array(H_FEAT, dtype=np.int32), (len(parents), 1))])
            he = np.empty((2, 2 * len(parents)), dtype=np.int32)
            for k, parent in enumerate(parents):
                he[0, 2 * k], he[1, 2 * k], he[0, 2 * k + 1], he[1, 2 * k + 1] = parent, nh + k, nh + k, parent
            er = np.concatenate([er, he], axis=1) if er.size else he
            hb = np.tile(np.array(H_BOND, dtype=np.int32), (2 * len(parents), 1))
            br = np.concatenate([br, hb]) if br.size else hb
        xs.append(xr), es.append(er), bs.append(br)
        new_xp[r + 1], new_ep[r + 1] = new_xp[r] + len(xr), new_ep[r] + er.shape[1]
    all_x, all_e, all_b = np.concatenate(xs), np.concatenate(es, axis=1), np.concatenate(bs)
    order = np.argsort(np.diff(new_xp), kind="stable")
    out, t = [], torch.from_numpy
    for o in range(0, len(order), batch_size):
        rows = order[o:o + batch_size]
        xi, ptr = packed_indices(new_xp, rows)
        ei, e_ptr = packed_indices(new_ep, rows)
        batch = Batch(x=t(all_x[xi]), edge_index=t(all_e[:, ei] + np.repeat(ptr[:-1], np.diff(e_ptr))), edge_attr=t(all_b[ei]),
                      y=t(labels[rows]), ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))))
        out.append((prepare_layout(batch), rows))
    return out, source, labels


def predict(front, back, norm, batches):
    import torch

    import exrbf_train
    import runtime as rt

    m1 = rt.load_ema("m1", front)
    m3 = rt.load_ema("m2", rt.ARTIFACTS / rt.CHECKPOINTS["m2"][0])  # architecture shell only; weights come from the back file
    m3.dist_in = exrbf_train.ExpectedRBFDistanceInput.from_pretrained(m3.dist_in)
    m3.load_state_dict(torch.load(back, map_location="cpu", weights_only=False)["model"], strict=True)
    return exrbf_train.predictions(m1.eval(), m3.eval(), batches, norm, 1)[0]


def check():
    """Both stored seed-42 chains must be reproduced by this script's sel inference."""
    import numpy as np

    setup()
    import engine  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)

    cases = {"heavy_short35_s42": (False, ARTIFACTS / "front-short35-20261215/M1_molmean/final_ema.pt",
                                   ARTIFACTS / f"front-short35-20261215/c1/{ARM}"),
             "polar_s42": (True, ARTIFACTS / "polar-h-proof-20261215/run_500k_e2e/M1_polarH_molmean/final_ema.pt",
                           ARTIFACTS / f"polar-h-proof-20261215/run_500k_e2e/C1_polarH_exrbf")}
    for name, (polar, front, back_dir) in cases.items():
        batches, source, labels = sel_batches(polar)
        norm = read_norm(ARTIFACTS / f"front-short35-20261215/c1/{ARM}/gate3_cloud.json")  # label stats are the same for every chain
        pred = predict(front, back_dir / "final_ema.pt", norm, batches)
        stored = np.load(ARTIFACTS / REFS[name][2])
        order = np.argsort(stored["source_idx"]) if "source_idx" in stored.files else np.arange(len(pred))
        ref = stored[REFS[name][3]][order]
        print(f"CHECK {name}: max |new - stored| = {np.abs(pred - ref).max():.2e} eV; MAE new "
              f"{1000 * np.abs(pred - labels).mean():.3f} meV", flush=True)


def sel_step(args):
    import numpy as np

    setup()
    import engine  # noqa: F401

    cache = {}
    for seed in SUFFIX:
        for lane, root in (("heavy", args.heavy_root), ("polar", args.polar_root)):
            target = WORK / f"sel_{lane}_s{seed}.npz"
            if target.exists():
                continue
            try:
                front, back, gate3, _ = lane_files(root, seed, lane)
            except FileNotFoundError as error:
                print(f"skip {lane} s{seed}: {error}", flush=True)
                continue
            if not (front.is_file() and back.is_file() and gate3.is_file()):
                print(f"skip {lane} s{seed}: weights not final yet", flush=True)
                continue
            if lane not in cache:
                cache[lane] = sel_batches(lane == "polar")
            batches, source, labels = cache[lane]
            pred = predict(front, back, read_norm(gate3), batches)
            np.savez(target, source_idx=source, pred_eV=pred, truth_eV=labels)
            print(f"SEL {lane} s{seed}: MAE {1000 * np.abs(pred - labels).mean():.3f} meV", flush=True)


def judge(args):
    import numpy as np

    setup()
    from molgap.router import block_bootstrap_widest

    def load(path, key, rows_key="source_idx"):
        z = np.load(path)
        order = np.argsort(z[rows_key])
        return z[rows_key][order], z[key][order].astype(np.float64), z["truth_eV"][order].astype(np.float64)

    preds = {"dev": {}, "sel": {}}
    for seed in SUFFIX:
        for lane, root in (("heavy", args.heavy_root), ("polar", args.polar_root)):
            preds["dev"][(lane, seed)] = load(lane_files(root, seed, lane)[3], "k1_single")
            preds["sel"][(lane, seed)] = load(WORK / f"sel_{lane}_s{seed}.npz", "pred_eV")
    for name, (dev, dev_key, sel, sel_key) in REFS.items():
        preds["dev"][(name, 42)] = load(ARTIFACTS / dev, dev_key)
        preds["sel"][(name, 42)] = load(ARTIFACTS / sel, sel_key)

    def err(split, lane, seed):
        rows, pred, truth = preds[split][(lane, seed)]
        return rows, 1000 * np.abs(pred - truth)

    def compare(split, a, b):
        (rows, ea), (rows_b, eb) = err(split, *a), err(split, *b)
        if not np.array_equal(rows, rows_b):
            raise ValueError(f"{split} rows differ between {a} and {b}")
        d = ea - eb
        ci = block_bootstrap_widest(d, rows, n_bootstrap=2000, seed=0)["ci95"]
        return {"delta_meV": round(float(d.mean()), 3), "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)]}

    result = {"pairs": {}, "report_only": {}}
    for seed in SUFFIX:
        diff = {split: compare(split, ("polar", seed), ("heavy", seed)) for split in ("dev", "sel")}
        verdict = "REPLICATED" if all(d["ci95"][1] < 0 for d in diff.values()) else "NOT REPLICATED"
        result["pairs"][seed] = {"polar_minus_heavy": diff, "verdict": verdict,
                                 "mae": {s: {l: round(float(err(s, l, seed)[1].mean()), 3) for l in ("heavy", "polar")} for s in diff}}
    pairs = result["pairs"].values()
    result["overall"] = {"replicated_pairs": sum(p["verdict"] == "REPLICATED" for p in pairs),
                         "any_positive_difference": any(d["delta_meV"] > 0 for p in pairs for d in p["polar_minus_heavy"].values())}
    result["overall"]["verdict"] = ("REPLICATED" if result["overall"]["replicated_pairs"] >= 3
                                    and not result["overall"]["any_positive_difference"] else "NOT REPLICATED")
    for split in ("dev", "sel"):
        ro = result["report_only"].setdefault(split, {})
        for lane in ("heavy", "polar"):
            maes = [float(err(split, lane, s)[1].mean()) for s in SUFFIX]
            stack = np.mean([preds[split][(lane, s)][1] for s in SUFFIX], axis=0)
            truth = preds[split][(lane, 43)][2]
            ro[f"{lane}_spread_across_seeds"] = {"maes": [round(m, 3) for m in maes], "range": round(max(maes) - min(maes), 3),
                                                 "sd": round(float(np.std(maes, ddof=1)), 3),
                                                 "mean_of_4_predictions_mae": round(float(1000 * np.abs(stack - truth).mean()), 3)}
        ro["heavy_s43_minus_short35_s42"] = compare(split, ("heavy", 43), ("heavy_short35_s42", 42))
        for ref in REFS:
            for lane in ("heavy", "polar"):
                ro[f"{lane}_minus_{ref}"] = {s: compare(split, (lane, s), (ref, 42)) for s in SUFFIX}
    text = json.dumps(result, indent=1, default=str)
    (WORK / "result.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=("check", "sel", "judge"), required=True)
    parser.add_argument("--heavy-root", type=Path, default=WORK / "out")
    parser.add_argument("--polar-root", type=Path, default=WORK / "out_resume")
    args = parser.parse_args()
    {"check": lambda: check(), "sel": lambda: sel_step(args), "judge": lambda: judge(args)}[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
