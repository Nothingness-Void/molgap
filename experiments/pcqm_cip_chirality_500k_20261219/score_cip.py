"""Score the CIP-chirality chain against the frozen rule in protocol.md. Dev rows [501000, 550000) only; no tail, sel, official row.

  python score_cip.py --run D:/molgap-artifacts/cip-chirality-20261219/run_s42 --out result.json     (front part needs the GPU:
        queue it with local_sched.py submit --gpu; --skip-front scores only the C1 predictions on the CPU)
  python score_cip.py --selftest                                                                      (stand-in files, no GPU)

--run DIR holds front/M1_molmean/final_ema.pt and c1/C1_exrbf_frozen/dev_predictions.npz (key k1_single). The matched control is the
seed-42 35-pass local chain `front-short35-20261215` (its M1 and its dev predictions), scored with the same code on the same rows.
Verdict (frozen): WORSE if the CI lower bound of the all-row delta > 0; else PROMOTE_FOR_REPLICATION if delta <= -1.0 meV and CI upper < 0;
else LIMITED if the chiral-marked subset CI upper < 0; else NULL. Interval: paired block bootstrap, 1000-row blocks, 2000 draws, seed 0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cip_chain  # noqa: E402
import cip_labels  # noqa: E402

ART = cip_chain.ARTIFACTS
CONTROL_RUN = ART / "front-short35-20261215"
CONTROL_C1 = CONTROL_RUN / "c1/C1_exrbf_frozen/dev_predictions.npz"
CONTROL_FRONT = CONTROL_RUN / "M1_molmean/final_ema.pt"
CONTROL_C1_SHA = "78435ff4341770163fe7a8bc1391265bdcae3e2e49143002fcb348af0c8b3025"
CONTROL_GATE_MAE, CONTROL_FRONT_MAE50K = 91.490, 0.21463085010441846  # protocol: gate rows C1; gate1.json mae_all (50,000 rows)
GAP_ROWS, DEV_START, DEV_STOP = 1000, 500_000, 550_000
PROMOTE_MEV = -1.0
BANDS = (("h1", 1, 1), ("h2", 2, 2), ("h3", 3, 3), ("h4_6", 4, 6), ("h7p", 7, 10 ** 9))


def verdict(delta, ci, chiral_ci):
    """The frozen rule. delta in meV (negative is better); ci and chiral_ci are [lo, hi]."""
    if ci[0] > 0:
        return "WORSE"
    if delta <= PROMOTE_MEV and ci[1] < 0:
        return "PROMOTE_FOR_REPLICATION"
    if chiral_ci[1] < 0:
        return "LIMITED"
    return "NULL"


def interval(delta, source):
    from molgap.router import block_bootstrap_widest, paired_bootstrap_mean

    one = paired_bootstrap_mean(delta, rows=source, block_rows=1000, n_bootstrap=2000, seed=0)
    wide = block_bootstrap_widest(delta, source, n_bootstrap=2000, seed=0)
    return dict(delta_meV=round(float(np.mean(delta)), 3), ci95_block1000=[round(c, 3) for c in one["ci95"]],
                ci95_widest_report_only=[round(c, 3) for c in wide["ci95"]], rows=int(len(delta)))


def load_c1(path):
    z = np.load(path, allow_pickle=True)
    order = np.argsort(z["source_idx"])
    return z["source_idx"][order], z["k1_single"][order].astype(np.float64), z["truth_eV"][order].astype(np.float64)


def chiral_mask(source):
    _, tag, ptr = cip_labels.load()
    marked = np.add.reduceat((tag > 0).astype(np.int64), ptr[:-1]) > 0
    return marked[source]


def score_c1(pred_path, control_path=CONTROL_C1, standin_pred=None):
    from molgap.router import assert_disjoint_split

    csrc, cpred, ctruth = load_c1(control_path)
    source, pred, truth = (load_c1(pred_path) if standin_pred is None else (csrc, standin_pred, ctruth))
    if not np.array_equal(csrc, source) or not np.allclose(ctruth, truth):
        raise ValueError("Prediction rows or labels differ from the control")
    if source.min() != DEV_START or source.max() >= DEV_STOP or len(source) != DEV_STOP - DEV_START:
        raise ValueError("Expected exactly dev rows [500000, 550000)")
    keep = source >= DEV_START + GAP_ROWS
    assert_disjoint_split(np.arange(DEV_START), source[keep])
    mine, ctl = np.abs(pred - truth) * 1000, np.abs(cpred - ctruth) * 1000
    chiral = chiral_mask(source)
    parts = {"all": keep, "chiral_marked": keep & chiral, "non_chiral": keep & ~chiral}
    out = dict(mae_gate_meV=round(float(mine[keep].mean()), 3), control_mae_gate_meV=round(float(ctl[keep].mean()), 3),
               mae_50k_meV=round(float(mine.mean()), 3), control_mae_50k_meV=round(float(ctl.mean()), 3),
               subset_rows={k: int(v.sum()) for k, v in parts.items()},
               subset_mae_meV={k: dict(f_cip=round(float(mine[v].mean()), 3), control=round(float(ctl[v].mean()), 3)) for k, v in parts.items()})
    out["paired"] = {k: interval((mine - ctl)[v], source[v]) for k, v in parts.items()}
    out["harness_control_ok"] = abs(out["control_mae_gate_meV"] - CONTROL_GATE_MAE) < 5e-4
    out["verdict"] = verdict(out["paired"]["all"]["delta_meV"], out["paired"]["all"]["ci95_block1000"],
                             out["paired"]["chiral_marked"]["ci95_block1000"])
    return out


def front_bands(model, batches, chiral):
    """Mode-bin distance error (heavy-atom pairs i<j, true d < 8 A) by hops on the gate rows, for all / chiral / non-chiral molecules."""
    import torch

    from sidecar import centers_to_distance, pair_index, shortest_paths, to_device, true_bins

    keys = [b[0] for b in BANDS] + ["all"]
    sums = {part: {k: [0.0, 0] for k in keys} for part in ("gate_all", "gate_chiral", "gate_non_chiral", "all50k")}
    with torch.no_grad():
        for cpu, rows in batches:
            rows = np.asarray(rows)
            batch = to_device(cpu)
            _, pair = model(batch)
            g, i, j = pair_index(batch)
            d, _ = true_bins(batch, g, i, j)
            hops = shortest_paths(batch)[g, i, j]
            error = (centers_to_distance(model.logits(pair, g, i, j).argmax(-1)) - d).abs()
            near = d < 8.0
            late = torch.as_tensor(rows >= GAP_ROWS, device=g.device)[g]
            marked = torch.as_tensor(chiral[rows], device=g.device)[g]
            for part, base in (("all50k", near), ("gate_all", near & late), ("gate_chiral", near & late & marked),
                               ("gate_non_chiral", near & late & ~marked)):
                sums[part]["all"][0] += float(error[base].sum())
                sums[part]["all"][1] += int(base.sum())
                for name, lo, hi in BANDS:
                    pick = base & (hops >= lo) & (hops <= hi)
                    sums[part][name][0] += float(error[pick].sum())
                    sums[part][name][1] += int(pick.sum())
    return {part: {k: v[0] / max(v[1], 1) for k, v in tab.items()} | {"pairs": {k: v[1] for k, v in tab.items()}}
            for part, tab in sums.items()}


def score_front(cip_front_path):
    import torch

    chain = cip_chain.owner(cip_chain.POLAR, "polar_chain")
    chain.INIT_SEED = cip_chain.SEED
    chain.patch(None)
    import engine
    import models
    import sidecar

    local = engine.LOCAL
    shards = sidecar.sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    tag_dev = sidecar.Cohort(local["fixed"], shards, "development")  # unpatched: the control sees the RDKit tags
    cip_chain.install_cip()
    cip_dev = sidecar.Cohort(local["fixed"], shards, "development")  # column 1 = CIP slot
    chiral = chiral_mask(np.arange(DEV_START, DEV_STOP))
    out = {}
    for name, path, cohort in (("control_tags", CONTROL_FRONT, tag_dev), ("f_cip", cip_front_path, cip_dev)):
        model = models.TGTNet("m1").cuda()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
        out[name] = front_bands(model.eval(), cohort.batches(256), chiral)
        del model
        torch.cuda.empty_cache()
    out["harness_control_mae_all50k_ok"] = abs(out["control_tags"]["all50k"]["all"] - CONTROL_FRONT_MAE50K) < 2e-4
    out["delta_f_cip_minus_control"] = {part: {k: out["f_cip"][part][k] - out["control_tags"][part][k]
                                               for k in [b[0] for b in BANDS] + ["all"]} for part in ("gate_all", "gate_chiral", "gate_non_chiral")}
    return out


def selftest(args):
    """Stand-in files: the control's own predictions against themselves (delta 0 -> NULL), then error scaled by 0.97 (-> PROMOTE) and 1.03 (-> WORSE).
    The verdict map is also run on hand-made intervals. Writes a result marked standin with every verdict removed."""
    csrc, cpred, ctruth = load_c1(CONTROL_C1)
    result = dict(standin=True, note="control predictions used as stand-ins; no verdict here is a result")
    result["self"] = score_c1(CONTROL_C1)
    for name, scale in (("scaled_0.97", 0.97), ("scaled_1.03", 1.03)):
        stand = ctruth + scale * (cpred - ctruth)
        result[name] = score_c1(CONTROL_C1, standin_pred=stand)
    result["verdict_map"] = {name: verdict(*case) for name, case in {
        "all_worse": (0.4, [0.1, 0.7], [0.0, 1.0]), "promote": (-1.2, [-2.0, -0.4], [-3.0, -1.0]),
        "improve_ge1_ci_crosses_0_chiral_sig": (-1.2, [-2.4, 0.1], [-3.0, -1.0]), "improve_ge1_ci_crosses_0_no_chiral": (-1.2, [-2.4, 0.1], [-2.0, 0.5]), "small_but_chiral_significant": (-0.5, [-1.0, 0.0], [-1.6, -0.2]),
        "small_but_ci_below_0_no_chiral": (-0.5, [-0.9, -0.1], [-1.0, 0.3]), "null": (-0.2, [-1.0, 0.6], [-1.0, 0.8])}.items()}
    expected = dict(self="NULL", **{"scaled_0.97": "PROMOTE_FOR_REPLICATION", "scaled_1.03": "WORSE"})
    result["selftest_ok"] = (all(result[k]["verdict"] == v for k, v in expected.items()) and result["self"]["harness_control_ok"]
                             and result["verdict_map"] == dict(all_worse="WORSE", promote="PROMOTE_FOR_REPLICATION", improve_ge1_ci_crosses_0_chiral_sig="LIMITED", improve_ge1_ci_crosses_0_no_chiral="NULL",
                                                               small_but_chiral_significant="LIMITED", small_but_ci_below_0_no_chiral="NULL", null="NULL"))
    for key in expected:
        result[key].pop("verdict")  # a stand-in carries no verdict
    if not args.skip_front:
        result["front_standin"] = score_front(CONTROL_FRONT)  # the control front on the CIP cohort: exercises the GPU path only
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print("SELFTEST " + text)
    return 0 if result["selftest_ok"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=cip_chain.DEFAULT_OUT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--skip-front", action="store_true", help="C1 predictions only (CPU)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest(args)
    import hashlib

    if hashlib.sha256(CONTROL_C1.read_bytes()).hexdigest() != CONTROL_C1_SHA:
        raise ValueError("Control dev predictions differ from the protocol's file")
    result = dict(standin=False, c1=score_c1(args.run / "c1/C1_exrbf_frozen/dev_predictions.npz"))
    if not args.skip_front:
        result["front"] = score_front(args.run / "front/M1_molmean/final_ema.pt")
    result["verdict"] = result["c1"]["verdict"] if result["c1"]["harness_control_ok"] else "INVALID_HARNESS"
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print("RESULT " + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
