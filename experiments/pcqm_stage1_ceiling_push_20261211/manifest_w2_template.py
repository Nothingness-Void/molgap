"""Write manifest_w2_<account>.json: two C1 seed arms on one Kaggle account (python manifest_w2_template.py owner slug seedA seedB)."""
import json
import sys

owner, slug, seeds = sys.argv[1], sys.argv[2], sys.argv[3:5]
here = "experiments/pcqm_stage1_ceiling_push_20261211"
exrbf = "experiments/pcqm_tgt_stage3_exrbf_500k_20261206"
neural = "experiments/pcqm_tgt_neural_dist_500k_20261204"
arm = lambda s: dict(arm_id=f"c1_s{s}", entry=f"{here}/c1_seed.py", args=[
    "--seed", s, "--arm", "C1_exrbf_frozen", "--precision", "fp32", "--m1", "{dataset:ckpt}/m1.pt",
    "--m2", "{dataset:ckpt}/m2_arm1.pt", "--fixed", "{dataset:fixed}", "--sidecar-dir", "{dataset:sidecar}",
    "--dev-dir", "{dataset:sidecar}", "--train-manifest", "{dataset:sidecar}/train_manifest.json",
    "--dev-manifest", "{dataset:sidecar}/dev_manifest.json", "--out", "{out}", "--wall-seconds", "{wall_seconds}"],
    pythonpath=[exrbf, neural])
files = [f"{here}/c1_seed.py", f"{here}/protocol.md", f"{here}/trajectory.json"] + [
    f"{exrbf}/{n}" for n in ("exrbf_train.py", "infer_diag.py", "runtime.py", "train_config.json", "eval_gates.py")] + [
    f"{neural}/{n}" for n in ("engine.py", "models.py", "sidecar.py", "eval_gates.py", "noise.py", "train_config.json")]
manifest = dict(owner=owner, slug=slug, title=slug.replace("-", " "), data_preset="pcqm500k-dft",
                datasets={"ckpt": {"ref": "molgap-c1-ckpts-500k-v1", "witness": "m1.pt"}},
                extra_source_files=sorted(set(files)), pip_packages=[
                    {"module": "torch_geometric", "spec": "torch-geometric==2.6.1"}, {"module": "ogb", "spec": "ogb==1.3.6"}],
                wall_cap_hours=6.5, slack_seconds=900, arms=[arm(s) for s in seeds])
open(f"manifest_w2_{owner}.json", "w", encoding="utf-8").write(json.dumps(manifest, indent=1))
