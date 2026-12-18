"""Write manifest_w2_c1fine.json: C1 finetune on the frozen fine front, two arms of two chained seeds (python manifest_w2_c1fine.py owner)."""
import json
import sys

owner = sys.argv[1]
here = "experiments/pcqm_stage1_ceiling_push_20261211"
exrbf = "experiments/pcqm_tgt_stage3_exrbf_500k_20261206"
neural = "experiments/pcqm_tgt_neural_dist_500k_20261204"
arm = lambda name, seeds: dict(arm_id=name, entry=f"{here}/c1_fine_chain.py", args=[
    "--seeds", *seeds, "--arm", "C1_exrbf_frozen", "--precision", "fp32", "--fine-ckpt", "{dataset:fine}/final_ema.pt",
    "--m1", "{dataset:ckpt}/m1.pt", "--m2", "{dataset:ckpt}/m2_arm1.pt", "--fixed", "{dataset:fixed}",
    "--sidecar-dir", "{dataset:sidecar}", "--dev-dir", "{dataset:sidecar}",
    "--train-manifest", "{dataset:sidecar}/train_manifest.json", "--dev-manifest", "{dataset:sidecar}/dev_manifest.json",
    "--out", "{out}", "--wall-seconds", "{wall_seconds}"], pythonpath=[here, exrbf, neural])
files = [f"{here}/{n}" for n in ("c1_fine.py", "c1_fine_chain.py", "arms.py", "score.py", "protocol.md", "trajectory.json")] + [
    f"{exrbf}/{n}" for n in ("exrbf_train.py", "infer_diag.py", "runtime.py", "train_config.json")] + ["src/molgap/pcqm_wedge.py"] + [
    f"{neural}/{n}" for n in ("engine.py", "models.py", "sidecar.py", "eval_gates.py", "noise.py", "train_config.json")]
manifest = dict(owner=owner, slug="molgap-s1-ceiling-w2-c1fine", title="molgap s1 ceiling w2 c1fine", data_preset="pcqm500k-dft",
                datasets={"ckpt": {"ref": "molgap-c1-ckpts-500k-v1", "witness": "m1.pt"},
                          "fine": {"ref": "molgap-s1-fine-front-v1", "witness": "final_ema.pt"}},
                extra_source_files=sorted(set(files)), pip_packages=[
                    {"module": "torch_geometric", "spec": "torch-geometric==2.6.1"}, {"module": "ogb", "spec": "ogb==1.3.6"}],
                wall_cap_hours=8.5, slack_seconds=900, arms=[arm("c1fine_a", ["42", "43"]), arm("c1fine_b", ["44", "45"])])
open("manifest_w2_c1fine.json", "w", encoding="utf-8").write(json.dumps(manifest, indent=1))
