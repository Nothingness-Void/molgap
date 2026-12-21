"""Local smoke of the CIP chain on 20,000 train and 20,000 dev rows, 3 passes per stage (about 240 steps each). Run it as ONE
local_sched GPU job (never directly): front pause -> resume -> done, then C1 pause -> resume -> done on that front.
Output goes to --out (never run_s42). Writes evidence/smoke_cip.json.  Exit 0 only if every expectation holds.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAIN = HERE / "cip_chain.py"


def run(label, args, expect, log):
    code = subprocess.call([sys.executable, "-B", "-u", str(CHAIN), *args])
    log[label] = dict(exit=code, expected=expect)
    print(f"SMOKE {label} exit {code} (expected {expect})", flush=True)
    if code != expect:
        raise SystemExit(f"smoke step {label} exited {code}, expected {expect}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("D:/molgap-artifacts/cip-chirality-20261219/smoke"))
    args = parser.parse_args()
    out, log = args.out, {}
    common = ["--smoke-rows", "20000", "--passes", "3", "--out", str(out)]
    run("front_pause", ["--stage", "front", *common, "--wall-seconds", "1"], 2, log)
    run("front_resume", ["--stage", "front", *common], 0, log)
    m1 = out / "front" / "M1_molmean" / "final_ema.pt"
    c1 = ["--stage", "c1", *common, "--m1", str(m1), "--m2", str(Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"))]
    run("c1_pause", [*c1, "--wall-seconds", "1"], 2, log)
    run("c1_resume", c1, 0, log)

    import numpy as np
    import torch

    front_logs = [json.loads(line) for line in (out / "front/M1_molmean/train_log.jsonl").read_text().splitlines()]
    c1_logs = [json.loads(line) for line in (out / "c1/C1_exrbf_frozen/train_log.jsonl").read_text().splitlines()]
    gate3 = json.loads((out / "c1/C1_exrbf_frozen/gate3_cloud.json").read_text())
    pred = np.load(out / "c1/C1_exrbf_frozen/dev_predictions.npz", allow_pickle=True)
    ck = torch.load(m1, map_location="cpu", weights_only=False)
    report = dict(
        steps=log, front_passes_logged=len(front_logs), c1_passes_logged=len(c1_logs),
        front_pass_seconds=[round(r["pass_seconds"], 1) for r in front_logs], c1_pass_seconds=[round(r["pass_seconds"], 1) for r in c1_logs],
        front_ce_pair=[round(r["dev_ce_pair"], 4) for r in front_logs], c1_dev_k1_mae_meV=[round(r["dev_k1_mae_meV"], 2) for r in c1_logs],
        vram_peak_gb=max(r["vram_peak_gb"] for r in front_logs + c1_logs), rss_gb=max(r["rss_gb"] for r in front_logs + c1_logs),
        front_identity_chirality=ck["identity"]["task"]["chirality"], frozen_m1_unchanged=gate3["frozen_m1_unchanged"],
        dev_predictions_keys=sorted(pred.files), dev_rows=int(len(pred["k1_single"])), source_idx_first=int(pred["source_idx"][0]),
        finite=bool(np.isfinite(pred["k1_single"]).all()), smoke_not_a_result=True)
    ok = (report["front_passes_logged"] == 3 and report["c1_passes_logged"] == 3 and report["frozen_m1_unchanged"]
          and "k1_single" in report["dev_predictions_keys"] and report["finite"] and report["vram_peak_gb"] < 7.2)
    report["ok"] = bool(ok)
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence" / "smoke_cip.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("SMOKE_REPORT " + json.dumps(report), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
