"""Local qualification recipes: 100K final-only, torch 2.7.1 (IMS runtime), 3 short passes, seed 42.
Base: the chain's J1 100K DeMol recipe (already torch 2.7.1, IMS-style local fixed root). Run from the worktree root with the repo python."""
import hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, "src")
from molgap.family_training_runner import read_recipe
HERE = Path(__file__).parent
base = json.loads(subprocess.check_output(["git", "show",
    "codex/exp/demol-fast-20261126:experiments/pcqm_demol_cin_s43_100k_ims_20261120/j1_demol_cin/recipe.json"]))
out = HERE / "recipes"; out.mkdir(exist_ok=True)
for name, mode in (("droppath010", "demol_cin_droppath"), ("nodroppath", "demol_cin")):
    r = json.loads(json.dumps(base))
    r["mode"], r["seed"] = mode, 42
    r["dataset"]["development"] = False
    r["development_rows"], r["development_role_identity"], r["selection"] = 0, None, "final-ema"
    r["schedule"].update(reference_epochs=3, total_units=3, warmup_units=1)
    r["optimizer_steps"] = 781 * 3
    r["acceptance_requirements"] = {"optimizer_steps": 781 * 3, "sample_presentations": 781 * 3 * 128, "completed_passes": 3, "next_batch": 0,
                                    "development_rows": 0, "source_idx_sha256": None, "target_sha256": None, "precision": "fp32"}
    if name == "droppath010":  # the real recipe carries the auxiliary EMA
        r["auxiliary_ema_decays"] = [0.9999]; r["execution_policy"]["auxiliary_ema"] = ["0.9999"]
    p = out / f"{name}.recipe.json"
    p.write_text(json.dumps(r, sort_keys=True, indent=1), encoding="utf-8")
    rec, recipe = read_recipe(p)
    print(name, "OK", hashlib.sha256(p.read_bytes()).hexdigest(), recipe.identity[:12])
