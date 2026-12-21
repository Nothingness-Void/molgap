"""Frozen scorer for pcqm_m2_noise_coherence_kaggle_500k_20261222 (CPU only; protocol.md owns the rules).

Dev rows [501000, 550000), K=1 final EMA, delta = new lane minus an existing member (per-row absolute error, meV),
row-block bootstrap widest of 500/1000/2000 blocks (molgap.router.block_bootstrap_widest). No tail row is read.

  score_noise_coherence.py --retrieved DIR [--out result.json]
DIR is the `pair.py retrieve` destination: DIR/<kernel slug>/{nu3,tors}/{A,B}/... Use --pred LANE=FILE.npz to score a
lane from a prediction file directly (wiring test only).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402

GAP = 1_000
ROWS = np.arange(500_000 + GAP, 550_000)
BLOCKS = (500, 1000, 2000)
LANES = ("nu3", "tors")
ARMS = {"nu3": "M2_nu3", "tors": "M2_tors"}
ARTIFACTS = Path("D:/molgap-artifacts")
S1 = ARTIFACTS / "c1-indep-m2-kaggle-slot1-retrieved/molgap-c1-indep-m2-slot1-500k"
S2 = ARTIFACTS / "c1-indep-m2-kaggle-slot2-retrieved/molgap-c1-indep-m2-slot2-500k"
MEMBERS = {  # the four existing members, C1 seed 42 (stage B), K=1 final EMA
    "m2s42": S1 / "m2s42/B/C1_exrbf_frozen/dev_predictions.npz", "m2s43": S1 / "m2s43/B/C1_exrbf_frozen/dev_predictions.npz",
    "m2s44": S2 / "m2s44/B/C1_exrbf_frozen/dev_predictions.npz", "m2s45": S2 / "m2s45/B/C1_exrbf_frozen/dev_predictions.npz"}
CONTROL = "m2s44"  # same init seed (44) and C1 seed (42) as both new lanes
PASS_MEV, KILL_MEV, MARGIN_MEV, LEAD_MEV = 91.40, 92.27, -0.5, -0.5  # protocol.md, frozen (stage-B members; KILL 92.266 rounded up to 92.27)
STAGE_C_REPORT_ONLY = (91.28, 92.22)  # earlier thresholds from stage-C members; printed only
GATE2_BAND_MEV = (55.0, 60.0)
M1_SHA256 = "39c5563bb4ea14b9c3f380e04ba595b3a5de2eade5af4fda55c46c4be8f95732"


def load(path):
    npz = np.load(path)
    if not np.array_equal(npz["source_idx"][GAP:], ROWS):
        raise ValueError(f"Row mismatch in {path}")
    return npz["truth_eV"][GAP:].astype(np.float64), npz["k1_single"][GAP:].astype(np.float64)


def abs_err(pred, truth):
    return np.abs(pred - truth) * 1000.0


def compare(new, old):
    delta = new - old
    boot = block_bootstrap_widest(delta, ROWS, sizes=BLOCKS)
    return dict(delta_meV=float(delta.mean()), ci95_meV=boot["ci95"], ci_method=boot["ci_method"])


def judge(point, vs, thresholds):
    """vs: member -> compare(); returns PASS, KILL or INCONCLUSIVE under the frozen rules."""
    pass_mev, kill_mev = thresholds
    control = vs[CONTROL]
    if point <= pass_mev and all(v["ci95_meV"][1] < 0 for v in vs.values()):
        return "PASS"
    if point >= kill_mev or (control["delta_meV"] > MARGIN_MEV and control["ci95_meV"][0] <= 0 <= control["ci95_meV"][1]):
        return "KILL"
    return "INCONCLUSIVE"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", type=Path)
    parser.add_argument("--pred", action="append", default=[], help="LANE=FILE.npz (wiring test only)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    assert_disjoint_split(np.arange(500_000), ROWS)
    members, truth = {}, None
    for name, path in MEMBERS.items():
        t, p = load(path)
        truth = t if truth is None else truth
        if not np.array_equal(truth, t):
            raise ValueError(f"Truth mismatch in {name}")
        members[name] = abs_err(p, truth)
    direct = dict(item.split("=", 1) for item in args.pred)
    lanes, notes = {}, {}
    for lane in LANES:
        if lane in direct:
            lanes[lane], notes[lane] = abs_err(load(direct[lane])[1], truth), dict(source=direct[lane], status="DIRECT")
            continue
        base = next(args.retrieved.glob(f"*/{lane}"), None) if args.retrieved else None
        c1 = None if base is None else base / "B/C1_exrbf_frozen"
        done = c1 is not None and (c1 / "completion.json").is_file() and json.loads((c1 / "completion.json").read_text())["completed"] == 20
        if not done:
            notes[lane] = dict(status="INCOMPLETE")
            continue
        gate2 = json.loads((base / "A" / ARMS[lane] / "gate2.json").read_text(encoding="utf-8"))
        g3 = json.loads((c1 / "gate3_cloud.json").read_text(encoding="utf-8"))
        clean = float(gate2["clean_dft_mae_meV"])
        in_band = GATE2_BAND_MEV[0] <= clean <= GATE2_BAND_MEV[1]
        t, p = load(c1 / "dev_predictions.npz")
        if not np.array_equal(truth, t):
            raise ValueError(f"Truth mismatch in {lane}")
        lanes[lane] = abs_err(p, truth)
        notes[lane] = dict(status="OK" if in_band and g3.get("frozen_m1_unchanged") and g3.get("m1_weight_sha256") == M1_SHA256 else "INVALID",
                           gate2_clean_dft_mae_meV=clean, gate2_in_band=in_band, frozen_m1_unchanged=g3.get("frozen_m1_unchanged"),
                           m1_weight_sha256=g3.get("m1_weight_sha256"))
    best_b, mean_b = min(m.mean() for m in members.values()), float(np.mean([m.mean() for m in members.values()]))
    result = dict(rows=[int(ROWS[0]), int(ROWS[-1]) + 1], n=len(ROWS), blocks=list(BLOCKS),
                  members_mae_meV={k: float(v.mean()) for k, v in members.items()},
                  member_best_mean_stage_B_meV=[float(best_b), mean_b],
                  thresholds_frozen=dict(pass_le=PASS_MEV, kill_ge=KILL_MEV, margin=MARGIN_MEV),
                  thresholds_stage_C_report_only=dict(pass_le=STAGE_C_REPORT_ONLY[0], kill_ge=STAGE_C_REPORT_ONLY[1]), lanes={})
    for lane in LANES:
        entry = dict(notes[lane])
        if lane in lanes:
            point = float(lanes[lane].mean())
            vs = {name: compare(lanes[lane], err) for name, err in members.items()}
            entry.update(point_mae_meV=point, vs_members=vs)
            if entry["status"] in ("OK", "DIRECT"):
                entry["verdict"] = judge(point, vs, (PASS_MEV, KILL_MEV))
                entry["verdict_with_stage_C_thresholds_report_only"] = judge(point, vs, STAGE_C_REPORT_ONLY)
            else:
                entry["verdict"] = "INVALID"
        else:
            entry["verdict"] = "INCOMPLETE"
        result["lanes"][lane] = entry
    if all(lane in lanes for lane in LANES):
        second = compare(lanes["tors"], lanes["nu3"])
        result["secondary_tors_minus_nu3"] = dict(second, lead=bool(second["delta_meV"] <= LEAD_MEV and (second["ci95_meV"][1] < 0)))
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
