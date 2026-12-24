"""Close prep shared by the platform close commands.

check_judgement and write_package are the checks and the closure package any platform's close-prep uses. An experiment whose
experiment.json or run_spec.json says cpu_test true (a route test, no science) gets its judgement, decision.md and RML plan
generated here, every record marked cpu_test: INFRASTRUCTURE_ONLY, no effect, no borrowed evidence, roles not_applicable,
and the RML trajectory flagged cpu_test (a prospective record needs supporting evidence, which a route test has none of: validate_trajectory exempts that flag only)."""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

POSITIVE = ("POSITIVE_UNDER_CONTRACT", "POSITIVE_BELOW_GATE", "READY_FOR_DESKTOP")


def is_cpu_test(exp: Path) -> bool:
    for name in ("experiment.json", "run_spec.json"):
        try:
            if json.loads((exp / name).read_text(encoding="utf-8")).get("cpu_test") is True:
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return False


FULL_SCALE_ROWS = 3_000_000  # the PCQM full training set is 3.25M rows; 100K and 500K runs are small


def declared_scale(exp: Path) -> tuple[list[int], bool]:
    """Declared training rows, and whether the experiment says it changes the recommended model."""
    rows, changes = [], False
    for path in (*exp.glob("*.json"), *exp.glob("*/recipe.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict):
            changes = changes or record.get("recommended_model_change") is True
            rows += [record["train_rows"]] if type(record.get("train_rows")) is int else []
    return rows, changes


def needs_trajectory(exp: Path) -> bool:
    """A declared full-scale run or recommended-model change is never a small experiment."""
    rows, changes = declared_scale(exp)
    return changes or max(rows, default=0) >= FULL_SCALE_ROWS


def current_state_missing(root: Path, exp: Path, keys) -> bool:
    """A full-scale run or a recommended-model change needs a CURRENT_STATE.md line; so does a run of unknown scale."""
    if is_cpu_test(exp):  # a route test is not project state
        return False
    rows, changes = declared_scale(exp)
    if rows and max(rows) < FULL_SCALE_ROWS and not changes:
        return False
    try:
        state = (root / "CURRENT_STATE.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    return not any(k and re.search(rf"(?<![A-Za-z0-9_-]){re.escape(k)}(?![A-Za-z0-9_-])", state) for k in keys)


def cpu_test_judgement(repo: Path, exp: Path, run_id: str) -> dict:
    rel = exp.relative_to(repo).as_posix()
    mark = "cpu_test_route"
    return {"cpu_test": True, "trajectory": f"{rel}/rml/trajectory.json", "action_id": "cpu-test-run", "run_id": run_id, "evidence_id": f"cpu-test-{exp.name}",
            "scope": mark, "outcome": "INFRASTRUCTURE_ONLY", "verdict": "KEEP", "decision_ref": f"{rel}/decision.md",
            "v5_outcome": {"execution_status": "complete", "artifact_status": "local_hash_verified", "comparison_status": "not_evaluated",
                           "scientific_status": mark, "transfer_status": "not_tested", "budget_decision": mark, "full_handoff_status": "not_nominated"},
            "facts": {"effect_meV": None, "ci_meV": None, "failure_mode": None, "search_terms": ["cpu_test", "route_test"], "source": f"{rel}/decision.md"},
            "next_allowed_actions": ["none: a cpu_test route test is not a result"], "reopen_conditions": [],
            "roles": {"role_use": dict.fromkeys(("official_validation", "test_dev", "test_challenge", "tail_holdout_v1"), "not_applicable"), "events": []},
            "gate": {"batch_size": 1, "passes": 1, "precision": "fp64"}}  # the job is 8 float weights; these only fill the closure's number fields


def check_judgement(jd: dict, done: bool, cpu_test: bool) -> None:
    gate, facts = jd.get("gate") or {}, jd.get("facts") or {}
    missing = [k for k in ("trajectory", "action_id", "run_id", "evidence_id", "scope", "outcome", "v5_outcome", "facts", "next_allowed_actions",
                           "reopen_conditions", "decision_ref", "verdict") if k not in jd] + [f"gate.{k}" for k in ("batch_size", "passes", "precision") if k not in gate]
    if missing or jd["verdict"] not in ("KEEP", "STOP", "INCONCLUSIVE"):
        raise ValueError(f"judgement needs {missing or 'verdict KEEP, STOP or INCONCLUSIVE'}; see close --help")
    if jd["outcome"] == "POSITIVE_BELOW_GATE" and jd["verdict"] != "STOP":  # the same word `cli close` accepts
        raise ValueError("improved but below the line (POSITIVE_BELOW_GATE) closes with verdict STOP")
    positive = jd["outcome"] in POSITIVE
    if positive and not (done and facts.get("effect_meV") is not None and facts.get("ci_meV")) or jd["verdict"] == "KEEP" and not positive and not (cpu_test and jd["outcome"] == "INFRASTRUCTURE_ONLY"):
        raise ValueError("a positive outcome needs every arm finished and effect_meV with ci_meV, and KEEP needs a positive outcome")
    if not done and not facts.get("failure_mode"):
        raise ValueError("an arm did not finish: facts.failure_mode must say why")


def _trajectory(repo: Path, exp: Path, jd: dict) -> None:
    """decision.md and <exp>/rml/trajectory.json, flagged cpu_test: written at close, not before the run, and never usable as a real plan."""
    rel, slug = exp.relative_to(repo).as_posix(), exp.name.replace("_", "-")
    if (exp / "rml").exists():
        return
    if not (exp / "decision.md").exists():
        (exp / "decision.md").write_text(f"# Decision: {exp.name}\n\ncpu_test route test: it shows the close route works and decides nothing. No effect, no comparison, no protected role used.\n", encoding="utf-8")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, encoding="utf-8").strip()
    cost = f"cost-cpu-test-{slug}"  # the planned cost every prospective action cites: nothing measured, nothing claimed
    (exp / "rml/costs").mkdir(parents=True)
    (exp / f"rml/costs/{cost}.json").write_text(json.dumps({
        "schema": "molgap-cost-event-v1", "cost_event_id": cost, "trajectory_id": f"T-cpu-test-{slug}", "action_id": jd["action_id"], "run_id": jd["run_id"], "attempt_id": "v1",
        "platform": "LOCAL", "hardware": "CPU only", "category": "training", "evidence_ref": jd["decision_ref"],
        "measurement": {k: {"value": None, "status": "measurement_missing"} for k in ("device_hours", "wall_hours", "cpu_hours", "queue_hours")}}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (exp / "rml/trajectory.json").write_text(json.dumps({
        "schema": "molgap-trajectory-v1", "trajectory_id": f"T-cpu-test-{slug}", "record_mode": "prospective", "cpu_test": True, "track": "B", "owner": "desktop",
        "family_id": "cpu-test-route", "question": "cpu_test route test: does this run close through the pipeline?",
        "hypothesis": {"hypothesis_id": f"H-cpu-test-{slug}", "observed_deficiency": "cpu_test route test", "changed_mechanism": "none", "cheapest_falsifier": "the close route fails",
                       "decision_changed_if_positive": "none", "decision_changed_if_negative": "fix the close route", "expected_native_cost_ref": f"cost-cpu-test-{slug}", "supporting_evidence_ids": [], "alternative_explanations": ["cpu_test route test; no scientific claim"], "related_closed_family_ids": []},
        "state_at_start": {"source_commit": head, "contract_refs": [jd["decision_ref"]], "reference_ids": [], "parent_trajectory_ids": [], "prior_evidence_ids": [],
                           "role_snapshot_refs": [jd["decision_ref"]], "prior_trajectory_ids": [], "source_config_identity": jd["decision_ref"], "budget_snapshot_ref": jd["decision_ref"]},
        "actions": [{"action_id": jd["action_id"], "type": "training", "source_commit": head, "run_ids": [jd["run_id"]], "attempt_ids": ["v1"],
                     "evidence_refs": [jd["decision_ref"]], "cost_event_ids": [cost]}],
        "decision": {"outcome": "ACTIVE", "decision_ref": jd["decision_ref"], "next_allowed_actions": jd["next_allowed_actions"], "reopen_conditions": []},
        "result": {"evidence_ids": [], "evidence_refs": []}}, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def write_package(repo: Path, exp: Path, jd: dict, roles: dict, costs: dict, evidence: dict) -> dict:
    """closure_in/, evidence/<name>.json, the legacy terminal in rml_closure/ and, if absent, train_config.json. Returns what the CLI close needs."""
    from .research_memory.finalize import legacy_terminal
    rel = lambda p: p.relative_to(repo).as_posix()  # noqa: E731
    put = lambda path, obj: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8"))  # noqa: E731
    if jd.get("cpu_test"):
        _trajectory(repo, exp, jd)
    dec = {k: v for k, v in jd.items() if k not in ("trajectory", "action_id", "run_id", "gate", "verdict", "roles")}
    put(exp / "closure_in/decision.json", {"finalized_at": datetime.now().astimezone().isoformat(timespec="seconds"), **dec})
    put(exp / "closure_in/roles.json", roles)
    put(exp / "closure_in/costs.json", costs)
    for name, obj in evidence.items():
        put(exp / "evidence" / name, obj)
    gate = jd["gate"]
    tc, cfg = exp / "train_config.json", {"batch_size": gate["batch_size"], "total_passes": gate["passes"], "precision": gate["precision"]}
    kept = json.loads(tc.read_text(encoding="utf-8")) if tc.exists() else None  # the vault and the closure gate read these numbers from here
    made = legacy_terminal(repo, jd["trajectory"], jd["action_id"], jd["run_id"], str(exp / "closure_in/decision.json"), [rel(exp / "evidence")],
                           str(exp / "closure_in/roles.json"), rel(exp / "rml_closure"), str(exp / "closure_in/costs.json"))
    if kept is None:
        put(tc, cfg)  # after the closure is built, so a failed attempt leaves no stale numbers
    return {"train_config": "written" if kept is None else {"kept": {k: kept.get(k) for k in cfg}, "judgement": cfg}, **made}
