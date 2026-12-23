"""Write half/arm.json, full/arm.json and pair.json."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = HERE.name
SOURCE = Path("D:/molgap-worktrees/m2-noise-coherence-20261222/experiments/pcqm_m2_noise_coherence_kaggle_500k_20261222/nu3/arm.json")
TEACHER = Path("D:/molgap-artifacts/c1-indep-distill-20261222/upload/teacher_mean_train.npy")
argparse.ArgumentParser(description=__doc__).parse_args()
base = json.loads(SOURCE.read_text(encoding="utf-8"))
for lane, weight in (("half", "0.5"), ("full", "1.0")):
    arm = dict(base, arm_id=lane, entry=f"experiments/{NAME}/distill_chain.py", compare_key="c1-indep-distill-500k")
    arm["extra_source_files"] = [f for f in base["extra_source_files"] if "m2_noise_coherence" not in f] + [f"experiments/{NAME}/distill_chain.py"]
    arm["datasets"] = {"teacher": {"ref": "molgap-c1-distill-teacher-500k", "witness": "teacher_mean_train.npy",
                                   "witness_digest": hashlib.sha256(TEACHER.read_bytes()).hexdigest()}}
    arm["resume"] = {"required_files": [f"C1_exrbf_frozen/{f}" for f in ("last_checkpoint.pt", "train_log.jsonl", "final_ema.pt")]}
    arm["stages"] = [{"name": "A", "est_hours": 2.6, "args": [
        "--teacher", "{dataset:teacher}/teacher_mean_train.npy", "--weight", weight,
        "--m1", "{dataset:teacher}/m1_heavy.pt", "--m2", "{dataset:teacher}/m2s43_final_ema.pt",
        "--fixed", "{dataset:fixed}", "--sidecar-dir", "{dataset:sidecar}", "--dev-dir", "{dataset:sidecar}",
        "--train-manifest", "{dataset:sidecar}/train_manifest.json", "--dev-manifest", "{dataset:sidecar}/dev_manifest.json",
        "--out", "{arm_out}", "--wall-seconds", "{wall_seconds}", "--ready-file", "{ready_file}"]}]
    (HERE / lane / "arm.json").write_text(json.dumps(arm, indent=1) + "\n", encoding="utf-8")
(HERE / "pair.json").write_text(json.dumps(dict(owner="nvoid912", slug="molgap-c1-distill-500k", wall_cap_hours=5.0,
                                                lanes=[f"experiments/{NAME}/{lane}/arm.json" for lane in ("half", "full")]), indent=1) + "\n",
                                encoding="utf-8")
