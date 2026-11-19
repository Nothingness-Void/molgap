"""Derive the three local trial contracts from the retained r2 DeMol-CIN recipe.

`recipes` writes <trial>/recipe.json. `plan` (run after the preregistration
commit) writes <trial>/spec.json, <trial>/plan_input.json and the policy record.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
HERE = Path(__file__).resolve().parent
EXP = "experiments/pcqm_demol_cin_late_giveback_20261119"
R2 = ROOT / "experiments/pcqm_demol_cin_100k_20261118"
R2_RECIPE = R2 / "generated/2e8b995acdba22b8e448557da76d12518473322f07860004aac78b81d48b5f9a/demol_cin/recipe.json"
R2_SPEC = Path("D:/molgap-artifacts/runs/pcqm-demol-cin-100k-20261118-r2-s42/v1/inputs/experiment_spec.json")
R2_PLAN = R2 / "generated/2e8b995acdba22b8e448557da76d12518473322f07860004aac78b81d48b5f9a/demol_cin/plan_input.json"
INITIAL_STATE = "D:/molgap-artifacts/initializations/structural-bias-norm-100k/gptrans.pt"
POLICY = "pcqm-demol-cin-late-giveback-20261119"
STEPS_PER_PASS = 781
TRIALS = {  # name: (seed, passes, weight_decay)
    "a36": (42, 36, 0.05),
    "wd2": (42, 60, 0.10),
    "s43": (43, 60, 0.05),
}


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def run_id(name):
    return f"local-pcqm-demol-cin-late-giveback-{name}-100k-20261119-s{TRIALS[name][0]}"


def build_recipes():
    from molgap.family_training_runner import read_recipe
    base = json.loads(R2_RECIPE.read_text(encoding="utf-8"))
    for name, (seed, passes, decay) in TRIALS.items():
        record = json.loads(json.dumps(base))
        record.update(seed=seed, weight_decay=decay, optimizer_steps=STEPS_PER_PASS * passes, torch_version="2.7.1")
        record["schedule"].update(total_units=passes, reference_epochs=passes)
        record["execution_policy"]["torch_version"] = "2.7.1"
        record["acceptance_requirements"].update(completed_passes=passes, optimizer_steps=STEPS_PER_PASS * passes,
            sample_presentations=STEPS_PER_PASS * passes * 128, next_batch=0)
        (HERE / name).mkdir(exist_ok=True)
        path = HERE / name / "recipe.json"
        path.write_text(dump(record), encoding="utf-8", newline="")
        read_recipe(path)
        print(name, "recipe ok")


def build_plan():
    from molgap.experiment_spec import ExperimentSpec
    from molgap.family_training_runner import family_arm_bindings, read_recipe, validate_screen_recipe
    from molgap.research_memory.trace import file_digest
    from molgap.training_reproducibility import canonical_fingerprint
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    protocol = HERE / "protocol.md"
    policy = json.loads((R2 / "../../research_memory/policies/pcqm-demol-cin-100k-20261118.1.json").resolve().read_text())
    policy.update(policy_id=POLICY, comparability_selector={"scientific_contract": POLICY},
        created_from_source_digest=file_digest(protocol))
    (ROOT / f"research_memory/policies/{POLICY}.1.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    spec0 = json.loads(R2_SPEC.read_text(encoding="utf-8"))
    plan0 = json.loads(R2_PLAN.read_text(encoding="utf-8"))
    demol = next(arm for arm in spec0["arms"] if arm["arm_id"] == "demol_cin")
    for name, (seed, passes, decay) in TRIALS.items():
        recipe_path = HERE / name / "recipe.json"
        record, recipe = read_recipe(recipe_path)
        run, trajectory = run_id(name), "T-" + run_id(name) + "-demol_cin"
        arm = json.loads(json.dumps(demol))
        arm["initialization"]["seed"] = seed
        arm["training"]["recipe"]["sha256"] = file_digest(recipe_path)
        bindings = family_arm_bindings(recipe)
        arm["base"] = bindings["base"]
        for key in ("sampler", "transform", "objective"):
            arm["training"][key] = bindings[key]
        arm["scientific_role"] = "candidate"
        plan = json.loads(json.dumps(plan0))
        plan_path = HERE / name / "plan_input.json"
        cost = f"cost-{trajectory}-planned"
        hours = round(passes * 85 / 3600, 2)
        plan["costs"] = [{**plan0["costs"][0], "attempt_id": "demol_cin-v1", "cost_event_id": cost,
            "evidence_ref": f"{EXP}/protocol.md", "hardware": "NVIDIA GeForce RTX 5060 FP32", "platform": "local",
            "run_id": run + ":demol_cin:downstream", "trajectory_id": trajectory,
            "measurement": {"cpu_hours": {"status": "measurement_missing", "value": None},
                "device_hours": {"status": "estimated", "value": hours},
                "queue_hours": {"status": "measurement_missing", "value": None},
                "wall_hours": {"status": "estimated", "value": hours}}}]
        state = plan["decision_state"]
        state.update(policy_id=POLICY, source_commit=commit, budget_snapshot_ref=f"{EXP}/protocol.md",
            role_snapshot_refs=[f"{EXP}/protocol.md"], state_timestamp="2026-11-19T12:00:00+09:00",
            available_actions=["RUN_PAIRED_100K", "DEFER"], chosen_action="RUN_PAIRED_100K")
        traj = plan["trajectory"]
        traj["actions"] = [{**traj["actions"][0], "attempt_ids": ["demol_cin-v1"], "cost_event_ids": [cost],
            "evidence_refs": [f"{EXP}/{name}/recipe.json"], "run_ids": [run + ":demol_cin:downstream"],
            "source_commit": commit}]
        traj["decision"]["decision_ref"] = f"{EXP}/decision.md"
        traj.update(family_id=POLICY, trajectory_id=trajectory,
            question="Does a schedule that ends at the best pass, or doubled weight decay, remove the late "
                     "dev-MAE give-back of DeMol-CIN at 100K without losing the 134.6 meV best?")
        hypothesis = traj["hypothesis"]
        hypothesis.update(hypothesis_id="H-" + trajectory, expected_native_cost_ref=cost,
            changed_mechanism={"a36": "demol-cin-schedule-ends-at-best-pass-36",
                "wd2": "demol-cin-weight-decay-0.10",
                "s43": "demol-cin-seed-43-noise-reference"}[name],
            observed_deficiency="DeMol-CIN dev MAE rose from 134.6 meV (pass 35) to 138.4 meV (pass 60) while "
                                "online train MAE fell from 67 to 28 meV.",
            cheapest_falsifier="One local 100K run per trial; improvement >= 3 meV and give-back < 1 meV, else not supported.",
            decision_changed_if_negative="Report late give-back as not fixable by this lever; no further grid.",
            decision_changed_if_positive="Report overfit as fixable; any scale-up needs a separate decision.",
            alternative_explanations=["Seed noise explains the 134.6 meV best",
                "Platform (Torch 2.7.1 vs 2.11) shifts the curve", "Effect is below the 3 meV gate"])
        start = traj["state_at_start"]
        start.update(source_commit=commit, budget_snapshot_ref=f"{EXP}/protocol.md",
            role_snapshot_refs=[f"{EXP}/protocol.md"],
            contract_refs=[f"{EXP}/{name}/recipe.json", f"{EXP}/protocol.md"],
            source_config_identity=canonical_fingerprint(arm))
        plan_path.write_text(dump(plan), encoding="utf-8", newline="")
        spec = json.loads(json.dumps(spec0))
        spec.update(arms=[arm], experiment_id="pcqm_demol_cin_late_giveback_20261119", logical_run_id=run,
            platform={"accelerator": "NVIDIA GeForce RTX 5060", "atomic_checkpoints": True, "cpu_cores": 4,
                "device_count": 1, "memory_gib": 8, "name": "local", "retrievable_chunks": True},
            prospective={"arms": [{"arm_id": "demol_cin", "output": f"{EXP}/prospective/{name}",
                "plan_spec_ref": f"{EXP}/{name}/plan_input.json", "plan_spec_sha256": file_digest(plan_path),
                "trajectory_id": trajectory}]})
        spec.pop("same_run_replay", None)
        spec_path = HERE / name / "spec.json"
        spec_path.write_text(dump(spec), encoding="utf-8", newline="")
        loaded = ExperimentSpec.from_json(spec_path.read_text(encoding="utf-8"))
        validate_screen_recipe(loaded, "demol_cin", record)
        (HERE / name / "preparation.json").write_text(dump({"arms": [{"arm_id": "demol_cin", "device": 0,
            "initial_state": INITIAL_STATE, "recipe": f"{EXP}/{name}/recipe.json"}],
            "format": "molgap-family-training-preparation-v1", "source_files": [f"{EXP}/protocol.md", "src/molgap/local_training.py"],
            "spec_identity": loaded.identity}), encoding="utf-8", newline="")
        print(name, "plan ok", loaded.identity)


if __name__ == "__main__":
    {"recipes": build_recipes, "plan": build_plan}[sys.argv[1]]()
