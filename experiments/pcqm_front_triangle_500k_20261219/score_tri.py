"""Score the triangle-front test against the frozen rules in protocol.md. Dev rows [500000, 550000) and train rows
[0, 50000) only; no tail or official row. Reads retrieved lane directories, writes result.json, prints the verdict.

  python score_tri.py --lane 42=DIR42 --lane 43=DIR43 [--out result.json] [--check-controls-only]

Verdict (protocol.md, frozen 2026-12-19): Gate B decides, both seeds. The front bands are a mechanism check and are only reported
(and tag a PASS as "explained" when 3-hop and 4-6-hop front MAE are both below both controls in both seeds).

A lane directory holds A/M1_molmean/final_ema.pt (the F_tri front) and B/C1_exrbf_frozen/dev_predictions.npz (its C1).
Gate rows are dev [501000, 550000) (49,000 rows; `assert_disjoint_split` keeps a 1000-row gap to the training rows). The
50,000-row figures are kept only for the harness check against gate1.json and the brief's literal numbers.
Controls (read-only, same code, same rows): the accepted 60-pass front, the seed-42 35-pass front, and the seed-43
35-pass heavy-atom front of the polar-H replicate (each with its stored C1 dev predictions). Front metric = mode-bin distance error of heavy-atom pairs i < j with
true distance < 8 A (stage1_train's `mae_all`), split by shortest-path hops 1, 2, 3, 4-6 and 7+.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import tri_chain

chain = tri_chain.owner(tri_chain.POLAR, "polar_chain")
chain.patch(None)
import engine  # noqa: E402
import tri_model  # noqa: E402
from sidecar import Cohort, centers_to_distance, pair_index, shortest_paths, sidecar_shards, to_device, true_bins  # noqa: E402

ART = Path(os.environ.get("MOLGAP_ARTIFACTS", "D:/molgap-artifacts"))  # root of the retained control runs
CONTROLS = {
    "control60_s42": ART / "tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt",
    "control35_s42": ART / "front-short35-20261215/M1_molmean/final_ema.pt",
    "control35_s43": ART / "polar-h-replicate-20261216/out/s43/molgap-polar-h-replicate-500k-s43/heavy/B/M1_molmean/final_ema.pt",
}
C1_CONTROLS = {  # per-row dev K=1 predictions of each control's C1 chain: (file, key)
    "control60_s42": (ART / "acc1-ensemble-20261212/preds/c1@m1_molmean/dev.npz", "pred_eV"),
    "control35_s42": (ART / "front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz", "k1_single"),
    "control35_s43": (ART / "polar-h-replicate-20261216/out/s43/molgap-polar-h-replicate-500k-s43/heavy/C/C1_exrbf_frozen/dev_predictions.npz", "k1_single"),
}
BANDS = (("h1", 1, 1), ("h2", 2, 2), ("h3", 3, 3), ("h4_6", 4, 6), ("h7p", 7, 10 ** 9))
BRIEF_B_MEV, GATE_B_BAR, GAP_ROWS = 88.7, 3.0, 1000
MATCHED = {42: "control35_s42", 43: "control35_s43"}


def load_front(path, tri):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = (tri_model.TGTNetTri("m1") if tri else tri_model._STOCK("m1")).cuda()
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


@torch.no_grad()
def front_bands(model, batches):
    """Bands over all rows ("all50k") and over rows with local index >= 1000 ("gate49k")."""
    keys = [name for name, _, _ in BANDS] + ["all"]
    sums = {part: {k: [0.0, 0] for k in keys} for part in ("all50k", "gate49k")}
    for cpu, rows in batches:
        batch = to_device(cpu)
        _, pair = model(batch)
        g, i, j = pair_index(batch)
        d, _ = true_bins(batch, g, i, j)
        hops = shortest_paths(batch)[g, i, j]
        error = (centers_to_distance(model.logits(pair, g, i, j).argmax(-1)) - d).abs()
        near = d < 8.0
        late = torch.as_tensor(np.asarray(rows) >= GAP_ROWS, device=g.device)[g]
        for part, base in (("all50k", near), ("gate49k", near & late)):
            sums[part]["all"][0] += float(error[base].sum())
            sums[part]["all"][1] += int(base.sum())
            for name, lo, hi in BANDS:
                pick = base & (hops >= lo) & (hops <= hi)
                sums[part][name][0] += float(error[pick].sum())
                sums[part][name][1] += int(pick.sum())
    return {part: {k: v[0] / max(v[1], 1) for k, v in tab.items()} | {"pairs": {k: v[1] for k, v in tab.items()}}
            for part, tab in sums.items()}


def score_front(paths, cohorts):
    out = {}
    for name, (path, tri) in paths.items():
        model = load_front(path, tri)
        out[name] = {split: front_bands(model, batches) for split, batches in cohorts.items()}
        del model
        torch.cuda.empty_cache()
    return out


def c1_rows(path, key):
    z = np.load(path, allow_pickle=True)
    order = np.argsort(z["source_idx"])
    return z["source_idx"][order], z[key][order].astype(np.float64), z["truth_eV"][order].astype(np.float64)


def gate_rows(source):
    keep = source >= 500_000 + GAP_ROWS
    from molgap.router import assert_disjoint_split
    assert_disjoint_split(np.arange(500_000), source[keep])
    return keep


def c1_controls():
    out = {}
    for name, (path, key) in C1_CONTROLS.items():
        source, pred, truth = c1_rows(path, key)
        keep = gate_rows(source)
        err = np.abs(pred - truth) * 1000
        out[name] = dict(mae50k_meV=float(err.mean()), mae49k_meV=float(err[keep].mean()), _rows=(source, pred, truth))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane", action="append", default=[], help="SEED=DIR (repeat for each lane)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-controls-only", action="store_true", help="score the controls and stop")
    parser.add_argument("--rows", type=int, help="cut the cohorts (local smoke only)")
    args = parser.parse_args()
    lanes = {int(s): Path(d) for s, d in (x.split("=", 1) for x in args.lane)}
    local = engine.LOCAL
    shards = sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    dev = Cohort(local["fixed"], shards, "development", rows=args.rows)
    train = Cohort(local["fixed"], shards, "train", rows=args.rows or 50_000)  # exposure slice: first 50,000 train rows
    cohorts = {"dev": dev.batches(256), "train_slice": train.batches(256)}
    models = {name: (path, False) for name, path in CONTROLS.items()}
    for seed, lane in lanes.items():
        models[f"F_tri_s{seed}"] = (lane / "A/M1_molmean/final_ema.pt", True)
    front = score_front(models, cohorts)
    result = dict(front=front)
    controls = c1_controls()
    result["c1_controls"] = {k: {m: v for m, v in c.items() if m != "_rows"} for k, c in controls.items()}
    ref = front["control60_s42"]["dev"]["all50k"]["all"]
    result["harness_check"] = dict(control60_dev_mae=ref, reference=0.21355786724243983, ok=abs(ref - 0.21355786724243983) < 2e-4)
    if not args.check_controls_only:
        result["seeds"] = {}
        from molgap.router import block_bootstrap_widest
        for seed, lane in lanes.items():
            tri, matched = front[f"F_tri_s{seed}"]["dev"]["gate49k"], MATCHED[seed]
            ctl = {c: front[c]["dev"]["gate49k"] for c in ("control60_s42", matched)}
            report = {c: {k: dict(f_tri=tri[k], control=ctl[c][k], delta=tri[k] - ctl[c][k])
                          for k in ("all", "h1", "h2", "h3", "h4_6", "h7p")} for c in ctl}
            mechanism = dict(report_only=report, h3_below_controls=all(tri["h3"] < ctl[c]["h3"] for c in ctl),
                          h4_6_below_controls=all(tri["h4_6"] < ctl[c]["h4_6"] for c in ctl))
            mechanism["mechanism_explained"] = mechanism["h3_below_controls"] and mechanism["h4_6_below_controls"]
            entry = dict(mechanism=mechanism)
            if (lane / "B/C1_exrbf_frozen/dev_predictions.npz").is_file():
                source, pred, truth = c1_rows(lane / "B/C1_exrbf_frozen/dev_predictions.npz", "k1_single")
                keep = gate_rows(source)
                mae49 = float(np.abs(pred - truth)[keep].mean() * 1000)
                bars = {c: controls[c]["mae49k_meV"] - GATE_B_BAR for c in ("control60_s42", matched)}
                gate_b = dict(dev_k1_mae49k_meV=mae49, bars_meV=bars, ok={c: mae49 <= b for c, b in bars.items()},
                              report_only_mae50k_meV=float(np.abs(pred - truth).mean() * 1000), brief_bar_88_7_on_50k_ok=bool(
                                  np.abs(pred - truth).mean() * 1000 <= BRIEF_B_MEV))
                gate_b["pass_"] = all(gate_b["ok"].values())
                for name in ("control60_s42", "control35_s42", matched):
                    csrc, cpred, ctruth = controls[name]["_rows"]
                    if not np.array_equal(csrc, source):
                        raise ValueError(f"{name} rows differ")
                    delta = (np.abs(pred - truth) - np.abs(cpred - ctruth))[keep] * 1000
                    ci = block_bootstrap_widest(delta, source[keep], n_bootstrap=2000, seed=0)["ci95"]
                    gate_b[f"delta_vs_{name}"] = dict(meV=round(float(delta.mean()), 3), ci95=[round(float(c), 3) for c in ci])
                entry["gate_b"] = gate_b
            result["seeds"][seed] = entry
        done = len(result["seeds"]) == 2 and all("gate_b" in e for e in result["seeds"].values())
        passed = [e.get("gate_b", {}).get("pass_", False) for e in result["seeds"].values()]
        explained = all(e["mechanism"]["mechanism_explained"] for e in result["seeds"].values())
        result["verdict"] = ("INCOMPLETE" if not done else ("PASS" if explained else "PASS_B_UNEXPLAINED") if all(passed)
                             else "BELOW_GATE" if any(passed) else "NEGATIVE")
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print("RESULT " + text)


if __name__ == "__main__":
    main()
