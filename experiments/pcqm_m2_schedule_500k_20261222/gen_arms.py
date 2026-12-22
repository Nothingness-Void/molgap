"""Write warm/arm.json, long/arm.json and pair.json from the noise-coherence recipe (same datasets and pip pins)."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = HERE.name
SOURCE = Path("D:/molgap-worktrees/m2-noise-coherence-20261222/experiments/pcqm_m2_noise_coherence_kaggle_500k_20261222/nu3/arm.json")
argparse.ArgumentParser(description=__doc__).parse_args()
base = json.loads(SOURCE.read_text(encoding="utf-8"))
common = ["--fixed", "{dataset:fixed}", "--sidecar-dir", "{dataset:sidecar}", "--dev-dir", "{dataset:sidecar}",
          "--train-manifest", "{dataset:sidecar}/train_manifest.json", "--dev-manifest", "{dataset:sidecar}/dev_manifest.json",
          "--out", "{arm_out}", "--wall-seconds", "{wall_seconds}"]
for lane, m2_flags, hours in (("warm", ["--warm-m1", "{dataset:fronts}/m1_heavy.pt"], 4.6),
                              ("long", ["--passes", "75"], 6.9)):
    arm = dict(base, arm_id=lane, entry=f"experiments/{NAME}/m2_chain.py", compare_key="m2-schedule-kaggle-500k")
    arm["extra_source_files"] = [f for f in base["extra_source_files"] if "noise_" not in Path(f).name or f.endswith("noise.py")
                                 and "coherent" not in f] + [f"experiments/{NAME}/m2_chain.py"]
    arm["extra_source_files"] = [f for f in arm["extra_source_files"] if "m2_noise_coherence" not in f]
    arm["resume"] = {"required_files": [f"{d}/{f}" for d in ("M2_sigma015", "C1_exrbf_frozen")
                                        for f in ("last_checkpoint.pt", "train_log.jsonl", "final_ema.pt")]}
    arm["stages"] = [
        {"name": "A", "args": ["--stage", "m2", *m2_flags, *common, "--ready-file", "{ready_file}"], "est_hours": hours},
        {"name": "B", "args": ["--stage", "c1", "--m1", "{dataset:fronts}/m1_heavy.pt", "--m2",
                               "{arm_out}/../A/M2_sigma015/final_ema.pt", *common], "est_hours": 2.57}]
    (HERE / lane / "arm.json").write_text(json.dumps(arm, indent=1) + "\n", encoding="utf-8")
(HERE / "pair.json").write_text(json.dumps(dict(
    owner="kaseichou", slug="molgap-m2-schedule-500k", wall_cap_hours=10.5,
    lanes=[f"experiments/{NAME}/{lane}/arm.json" for lane in ("warm", "long")]), indent=1) + "\n", encoding="utf-8")
