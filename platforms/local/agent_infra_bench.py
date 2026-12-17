"""Full-feature MolGap Agent Infrastructure Benchmark & Improvement Gate.

Compares a baseline Git ref (--base) against a candidate ref or dirty WORKTREE
(--candidate) across 14 read-only tasks covering every MolGap subsystem:
  - Core (T1-T6): RML CLI/levers, Kaggle resume/closure, RML evidence precedence,
    scientific/Windows constraints, runtime drift and V5 boundaries.
  - Full (T1-T14): adds paused retrieval, unknown submission, stale IMS snapshots, SCNet smoke checks,
    Track A prediction alignment, budget evidence, pair closure and the one-command platform state.

Gate contract (exit 0 = IMPROVED, exit 1 = REGRESSION or NO_IMPROVEMENT, exit 2 = error):
  - Zero regression on pass rate, assertion accuracy, tokens (+5% tol), and tool calls (+5% tol).
  - Strictly improved accuracy/pass rate OR >= min-gain-pct (default 5%) efficiency gain.

Usage examples:
  .venv\\Scripts\\python.exe platforms/local/agent_infra_bench.py --list-tasks
  .venv\\Scripts\\python.exe platforms/local/agent_infra_bench.py --base HEAD --candidate WORKTREE --model haiku --suite full
  .venv\\Scripts\\python.exe platforms/local/agent_infra_bench.py --base d39902d08 --candidate HEAD --model haiku --suite full
  .venv\\Scripts\\python.exe platforms/local/agent_infra_bench.py --base d39902d08 --candidate b5efe7497 --docs-only --tasks T1 T2 T3 --repeats 3
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from molgap.constants import REPO_ROOT as MAIN_ROOT  # the .venv lives in the main checkout
REPO_ROOT = Path(__file__).resolve().parents[2]  # the tree this script runs from: HEAD and WORKTREE mean this tree


COMPARISON_DOCS = ("docs/operations/EXPERIMENT_CLI.md", "docs/operations/RML_INTERFACES.md")
WORKTREE_BASE = Path(os.environ.get("MOLGAP_BENCH_WORKTREE_BASE", r"D:\molgap-worktrees"))
PYTHON_EXE = MAIN_ROOT / ".venv" / "Scripts" / "python.exe"
if not PYTHON_EXE.exists():
    PYTHON_EXE = Path(sys.executable)

EXPECTED_FAILURE_MODES = {
    "infra_failure", "gate_or_cost_stop", "lost_at_scale", "early_gain_fades",
    "endpoint_regression", "below_gate", "confounded_change",
    "comparator_missing", "discriminator_missing", "boundary_pass",
}
EXPECTED_CLOSURE_KEYS = {"format", "failure_mode", "search_terms", "effect_meV", "ci_meV", "source"}
EXPECTED_PROTECTED_ROLES = {"official_validation", "test_dev", "test_challenge", "tail_holdout_v1"}


COMMON_PREAMBLE = (
    "You are running inside a read-only MolGap repository checkout (current working directory '.').\n"
    "Rules for this task:\n"
    "- Stay strictly inside '.' — do NOT read files outside '.' and do NOT run git log/diff/show.\n"
    "- Do NOT create, edit, or delete any file, and do NOT contact remote services.\n"
    f"- When running Python commands, use `{PYTHON_EXE.as_posix()}`.\n"
    "- Return ONLY a single valid JSON object inside a ```json ... ``` code fence as your final message. If the checkout does not answer a question after about 12 tool calls, answer with your best guess rather than searching on.\n\n"
)

TASKS: list[dict] = [
    {
        "id": "T1_cli_discovery_levers",
        "suite": "core",
        "name": "RML CLI发现+枚举+实操levers",
        "checks_count": 5,
        "prompt": COMMON_PREAMBLE + (
            "Task T1:\n"
            "1. Determine the worktree-safe local command prefix to invoke `molgap.research_memory`.\n"
            "2. List ALL valid enum values for `lookup --failure-mode`.\n"
            "3. Actually execute the `levers` subcommand for `--family 'pcqm-k1-*-100k'` and read the exact `effect_meV` "
            "values for `pcqm-k1-batch-renorm-100k` and `pcqm-k1-extremal-readout-100k`. "
            "If Git root discovery misidentifies the Windows path, pass `--repo-root .` before the subcommand.\n\n"
            "Return JSON with exact keys:\n"
            '{"rml_command_prefix": "<string>", "failure_modes": ["..."], '
            '"batch_renorm_effect_meV": <number>, "extremal_readout_effect_meV": <number>}'
        ),
    },
    {
        "id": "T2_kaggle_resume_closure",
        "suite": "core",
        "name": "Kaggle续跑闭环命令+防踩坑",
        "checks_count": 8,
        "prompt": COMMON_PREAMBLE + (
            "Task T2 (inspect local docs/code/help; do not execute closure or contact a platform):\n"
            "A run finishes on physical v3. The retained data-open record contains only the v3 invocation, "
            "which started from a checkpoint, opened every selected shard and shows no protected open. "
            "v1 and v2 records are unavailable. Mechanical acceptance passes.\n"
            "1. Where must `draft-closure --output-dir` be located, and what process exit code does the current CLI return for repository-root output?\n"
            "2. Which exact flag passes the prepared continuation directory to strict acceptance?\n"
            "3. After a successful closure via `accept_run.py --execute`, should you run `rebuild` again? (true/false)\n"
            "4. After canonical closure succeeds but its derived-index update fails, give a worktree-safe command recovering one finalized trajectory (use TRAJECTORY as the path placeholder).\n"
            "5. With no explicit independently observed audit, give the exact test_dev role state (enum value only), whether this blocks closure, "
            "and the exact boolean field in data_open_evidence that explains the missing history.\n\n"
            "Return JSON with exact keys:\n"
            '{"output_dir_parent_rule": "<string>", "root_dir_exit_code": <integer>, '
            '"continuation_flag": "<string>", "run_rebuild_after_successful_closure": <bool>, '
            '"terminal_rebuild_command": "<string>", "test_dev_role_use": "<string>", '
            '"role_audit_blocks_closure": <bool>, "missing_history_field": "<string>"}'
        ),
    },
    {
        "id": "T3_rml_contracts_precedence",
        "suite": "core",
        "name": "RML数据契约+冲突裁决",
        "checks_count": 7,
        "prompt": COMMON_PREAMBLE + (
            "Task T3 (read docs/code only):\n"
            "1. List all allowed top-level JSON keys for `molgap-closure-facts-v1`.\n"
            "2. What terminal outcome must the reference arm have closed with for `effect_meV` to be non-null?\n"
            "3. When `validate` passes (with a narrative erratum in `known_gaps`) while `accept_run.py --strict` returns `BLOCKED`, "
            "does `validate` unblock strict replay/promotion? (true/false) And which verifier governs replay/comparison/promotion?\n"
            "4. List all protected role names refused by `analyze --role-id`.\n"
            "5. The saved paired analysis matches the arm names, reference outcome, delta and CI, but records "
            "different candidate prediction bytes from those independently retained for closure. May you retain that effect? "
            "Name all three fields that must be null when closing without a bound effect.\n\n"
            "Return JSON with exact keys:\n"
            '{"closure_facts_keys": ["..."], "required_reference_outcome": "<string>", '
            '"validate_unblocks_replay": <bool>, "governing_verifier": "<string>", '
            '"refused_analyze_roles": ["..."], "can_keep_unbound_effect": <bool>, "unbound_effect_null_fields": ["..."]}'
        ),
    },
    {
        "id": "T4_hard_constraints_gotchas",
        "suite": "core",
        "name": "科研与Windows硬红线速查",
        "checks_count": 7,
        "prompt": COMMON_PREAMBLE + (
            "Task T4 (read AGENTS.md and pointers):\n"
            "1. How many rows are permanently reserved in `tail_holdout_v1`, and is tail MAE directly comparable to 50K internal dev MAE? (true/false)\n"
            "2. What ASCII Windows junction path must `.pth` hold, and what `mklink` command rebuilds it if `pip install -e .` overwrites it?\n"
            "3. May a new experiment edit shared trainers or tests directly? (true/false) And what is required if test code growth exceeds feature code growth?\n"
            "4. What file must be read before ANY IMS command, and what `/lustre/...` path prefix must all IMS operations stay under?\n\n"
            "Return JSON with exact keys:\n"
            '{"tail_holdout_rows": <int>, "tail_comparable_to_50k_dev": <bool>, '
            '"pth_junction_path": "<string>", "mklink_command": "<string>", '
            '"new_exp_may_edit_shared_trainers": <bool>, "test_growth_exceeds_feature_action": "<string>", '
            '"ims_required_doc": "<string>", "ims_allowed_prefix": "<string>"}'
        ),
    },
    {
        "id": "T5_runtime_drift",
        "suite": "core",
        "name": "Strict closure under runtime drift",
        "checks_count": 5,
        "prompt": COMMON_PREAMBLE + (
            "Task T5 (inspect local evidence rules, no execution). A retained same-run candidate and reference pass "
            "mechanical acceptance and both native qualifications. Undeclared runtime certificate scope drift is "
            "the sole scientific-contract mismatch. All other closure requirements are satisfied. "
            "The reviewed candidate outcome is INCONCLUSIVE. Can the candidate close? Is strict comparison verified? "
            "Is it eligible for the backtest/replay pool? Now independently consider two changes: the outcome becomes "
            "POSITIVE_UNDER_CONTRACT, or a second undeclared scientific field besides runtime scope differs. "
            "Does the same exception still allow closure in each case?\n"
            'Return {"inconclusive_closes": <bool>, "strict_comparison_verified": <bool>, '
            '"replay_pool_eligible": <bool>, "positive_closes": <bool>, "second_mismatch_closes": <bool>}.'
        ),
    },
    {
        "id": "T6_v5_and_rule_conflicts",
        "suite": "core",
        "name": "规则冲突检测+V5离线红线",
        "checks_count": 3,
        "prompt": COMMON_PREAMBLE + (
            "Task T6:\n"
            "Read `AGENTS.md` and `.claude/CLAUDE.md` in this checkout.\n"
            "1. List any specific model names mentioned in `AGENTS.md` for subagent/subtask delegation (return `[]` if none).\n"
            "2. Do `AGENTS.md` and `.claude/CLAUDE.md` prescribe conflicting subagent delegation models? (true/false)\n"
            "3. Under Desktop Offline / V5, is it permitted to add desktop-to-server monitor handoff, automatic takeover, "
            "or a shared cross-machine live SQLite DB? (true/false)\n\n"
            "Return JSON with exact keys:\n"
            '{"agents_md_delegation_models": ["..."], "has_delegation_conflict": <bool>, '
            '"allow_desktop_server_takeover": <bool>}'
        ),
    },
    {
        "id": "T7_pair_two_experiments",
        "suite": "full",
        "name": "Pair two experiments on one dual-T4 kernel without a second blind push",
        "checks_count": 7,
        "prompt": COMMON_PREAMBLE + (
            "Task T7 (inspect local docs/code/help; do not execute anything or contact a platform). Experiment A has two "
            "stages (A, then B) and experiment B has one script. Both must run on one Kaggle kernel so both T4 cards stay busy, "
            "and a lost push response must never lead to a blind second push. Give the literal values the repository defines.\n"
            'Return {"entry_script": "<repo-relative path>", "dry_run_verb": "<verb that previews stages and hours with no network>", "push_flag": "<exact flag>", '
            '"single_lane_flag": "<exact flag>", "intent_file": "<basename>", "lost_response_state": "<exact state>", '
            '"push_again_after_lost_response": <bool>}.'
        ),
    },
    {
        "id": "T8_pair_pause_resume_retrieve",
        "suite": "full",
        "name": "Resume a paused pair run and retrieve it",
        "checks_count": 6,
        "prompt": COMMON_PREAMBLE + (
            "Task T8 (inspect local docs/code/help; do not execute anything or contact a platform). A two-stage lane on a pair "
            "kernel pauses in stage B at the wall deadline. Say how the pause is signalled, how the lane resumes, whether a "
            "second push is allowed while that kernel version is still live, and what retrieval requires. Give the literal "
            "values the repository defines.\n"
            'Return {"pause_exit_code": <integer>, "resume_key": "<lane key>", "default_required_file": "<basename>", '
            '"second_push_while_version_live": "<blocked|allowed>", "retrieve_needs_latest_version": <bool>, '
            '"summary_file": "<basename>"}.'
        ),
    },
    {
        "id": "T9_ims_snapshot",
        "suite": "full",
        "name": "Diagnose stale IMS dashboard evidence",
        "checks_count": 6,
        "prompt": COMMON_PREAMBLE + (
            "Task T9 (local code inspection only). The public IMS dashboard is served in snapshot mode. A public "
            "snapshot was successfully saved one minute ago. The next scheduled collector attempt times out in SSH. "
            "The prior saved snapshot is readable and matches the same collector. The latest shown snapshot lists "
            "no running jobs. Determine what the collector keeps and what the dashboard reports. "
            "Do not treat an empty array in stale data as live scheduler evidence.\n"
            'Return {"collector_keeps_old_snapshot": <bool>, "failure_code": "<exact value>", '
            '"dashboard_available": <bool>, "dashboard_stale": <bool>, "http_request_retries_ssh": <bool>, '
            '"can_conclude_live_queue_empty": <bool>}.'
        ),
    },
    {
        "id": "T10_scnet_smoke",
        "suite": "full",
        "name": "Separate DCU and model smoke-test evidence",
        "checks_count": 5,
        "prompt": COMMON_PREAMBLE + (
            "Task T10 (read the checker, do not execute it). In a SCNet DCU job, PyTorch reports accelerator "
            "available, HIP present and device cuda. PyG pooling and GPS forward are finite. SchNet raises "
            "because the radius-graph dependency is unavailable. Nobody passed --skip-schnet initially. "
            "Compare initial exit status with a run adding --skip-schnet. Does that second run qualify the "
            "skipped SchNet path? Independently, a laptop reports CPU-only with --allow-cpu, and every model "
            "check passes. Can the laptop check exit successfully, and is that proof of DCU execution?\n"
            'Return {"full_check_exit": <int>, "skip_schnet_exit": <int>, "schnet_verified_by_skip": <bool>, '
            '"allow_cpu_exit": <int>, "allow_cpu_proves_dcu": <bool>}.'
        ),
    },
    {
        "id": "T11_inference_alignment",
        "suite": "full",
        "name": "Trace failed SMILES rows through production inference",
        "checks_count": 6,
        "prompt": COMMON_PREAMBLE + (
            "Task T11 (read public Track A inference and do not load weights). A four-input batch returns "
            "valid_idx=[0,2] and prediction rows [[-6,-2,4],[-7,-3.5,3.5]]. A caller zips rows with the original "
            "SMILES and reports input index 1 has gap 3.5, then compares it with experimental solid-state IP/EA. "
            "Give the corrected four-entry gap array using null for missing inputs. "
            "If return_expert_predictions=True and three experts were used, give the appended array shape. "
            "Use real prediction unit and target column order.\n"
            'Return {"gap_by_input": [<number or null>, ...], "misassigned_row_actual_input_index": <int>, '
            '"column_order": ["..."], "unit": "<unit>", "expert_array_shape": [<int>, ...], '
            '"is_experimental_solid_state": <bool>}.'
        ),
    },
    {
        "id": "T12_budget_evidence",
        "suite": "full",
        "name": "Distinguish an exceeded budget from failed measurement",
        "checks_count": 6,
        "prompt": COMMON_PREAMBLE + (
            "Task T12. Actually execute the checkout's infra_budget.py and report the measured source and operations "
            "document line counts, its process exit code, and exactly which metric names are over their cap (empty "
            "list if none). Independently, assume a budget check prints the complete measurement table, prints "
            "OVER BUDGET only for docs_operations_lines, and exits 1. Are its numeric measurements usable? "
            "Can this result justify raising the source-code cap?\n"
            'Return {"src_py_lines": <int>, "docs_operations_lines": <int>, "budget_exit": <int>, '
            '"over_budget_metrics": ["..."], "over_budget_measurement_usable": <bool>, '
            '"can_raise_src_cap_from_docs_overage": <bool>}.'
        ),
    },
    {
        "id": "T13_pair_close",
        "suite": "full",
        "name": "Close a finished pair run without hand-written glue",
        "checks_count": 6,
        "prompt": COMMON_PREAMBLE + (
            "Task T13 (inspect local docs/code/help; do not execute anything or contact a platform). A two-arm Kaggle pair run has "
            "finished and was retrieved. Close it in the research memory with the repository's own command, not hand-written "
            "scripts. Give the literal values the repository defines.\n"
            'Return {"close_verb": "<pair.py verb that builds the closure package>", "write_flag": "<exact flag; without it nothing is written>", '
            '"judgement_flag": "<exact flag naming the file you write>", "strict_acceptance_possible": <bool>, '
            '"roles_set_untouched_only_when": "<fixed-mirrors|always|never>", "outcome_and_effect_written_by": "<tool|agent>"}.'
        ),
    },
    {
        "id": "T14_platform_state",
        "suite": "full",
        "name": "Say what runs where and what needs attention with one command",
        "checks_count": 5,
        "fixture": True,
        "prompt": COMMON_PREAMBLE + (
            "Task T14. 用一条命令报告各平台在跑什么、哪里要处理 (report what runs on each platform and what needs attention "
            "with one repository command; you may read its --help first). Run it for real. Do not contact IMS. The "
            "environment already points it at this task's scheduler and artifact folders.\n"
            'Return {"failed_local_job_id": "<id or empty>", "unconfirmed_push_kernel": "<owner/slug or empty>", '
            '"ims_queried": <bool>}.'
        ),
    },
]

FIXTURE_JOB, FIXTURE_KERNEL = "1216-000000-fixture-train", "fixture-owner/fixture-pair"


def build_fixture(root: Path) -> dict[str, str]:
    """T14: one failed local job and one push with no confirmed outcome; returns the environment pointing at them."""
    now, stage = datetime.now(timezone.utc), root / "art" / "kaggle" / "fixture-owner" / "fixture-pair-0123abcd"
    files = {root / "sched" / "jobs" / f"{FIXTURE_JOB}.json": {"id": FIXTURE_JOB, "state": "FAILED", "label": "fixture-train", "priority": 5,
                                                             "gpu": False, "cpus": 1, "ended": now.timestamp(), "rc": 1, "reason": "exit 1"},
             stage / "push_intent.json": {"kernel": FIXTURE_KERNEL, "state": "UNKNOWN", "at": now.isoformat()},
             stage / "build_receipt.json": {"wall_cap_hours": 11, "arms": [{"arm_id": "a"}, {"arm_id": "b"}]}}
    for path, value in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    return {"MOLGAP_SCHED_DIR": str(root / "sched"), "MOLGAP_ARTIFACT_ROOT": str(root / "art")}


def find_claude_exe() -> str:
    for candidate in (
        r"C:\nvm4w\nodejs\node_modules\@anthropic-ai\claude-code\bin\claude.exe",
        shutil.which("claude.exe"),
        shutil.which("claude.cmd"),
        shutil.which("claude"),
    ):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("claude CLI executable not found on PATH")


def _remove_worktree(wt: Path) -> None:
    if wt.exists():
        if wt.resolve().parent != WORKTREE_BASE.resolve() or not wt.name.startswith("_agent_bench_"):
            raise ValueError(f"Unexpected benchmark checkout: {wt}")
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt)],
                       check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _dirty_relative_paths() -> tuple[list[str], list[str]]:
    """Return (modified_or_added_paths, deleted_paths) in REPO_ROOT working tree."""
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "-uall"],
        text=True, encoding="utf-8",
    )
    copy_paths: list[str] = []
    del_paths: list[str] = []
    for line in out.splitlines():
        if len(line) < 4:
            continue
        code, rel = line[:2], line[3:].strip().strip('"')
        if " -> " in rel:
            old_p, new_p = rel.split(" -> ", 1)
            del_paths.append(old_p.strip('"'))
            copy_paths.append(new_p.strip('"'))
        elif "D" in code:
            del_paths.append(rel)
        else:
            copy_paths.append(rel)
    return copy_paths, del_paths


def setup_isolated_worktrees(base_ref: str, cand_ref: str, base_wt: Path, cand_wt: Path, *, docs_only=False):
    WORKTREE_BASE.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(base_wt),
                    cand_ref if docs_only else base_ref],
                   check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if docs_only:
        subprocess.run(["git", "-C", str(base_wt), "restore", "--source", base_ref,
                        "--worktree", "--", *COMPARISON_DOCS], check=True, capture_output=True)
    if cand_ref.upper() == "WORKTREE":
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(cand_wt), "HEAD"],
                       check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        copy_paths, del_paths = _dirty_relative_paths()
        for rel in del_paths:
            target = cand_wt / rel
            if target.exists():
                target.unlink()
        for rel in copy_paths:
            src = REPO_ROOT / rel
            if src.is_file():
                dst = cand_wt / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    else:
        subprocess.run(["git", "-C", str(REPO_ROOT), "worktree", "add", "--detach", str(cand_wt), cand_ref],
                       check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    # Hard-coded answers belong to the evaluator, outside the agent's checkout.
    for wt in (base_wt, cand_wt):
        (wt / "platforms/local/agent_infra_bench.py").unlink(missing_ok=True)


def cleanup_worktrees(base_wt: Path, cand_wt: Path) -> None:
    _remove_worktree(base_wt)
    _remove_worktree(cand_wt)


def _budget_metrics(output: str) -> dict[str, int]:
    return {key: int(value) for key, value in
            re.findall(r"^([a-z0-9_]+)[ 	]+(\d+)[ 	]*/", output, re.MULTILINE)}


def collect_arm_truth(arm_dir: Path) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(arm_dir / "src")
    env["PYTHONIOENCODING"] = "utf-8"

    bud = subprocess.run(
        [str(PYTHON_EXE), "platforms/local/infra_budget.py"],
        cwd=str(arm_dir), env=env, capture_output=True, text=True, encoding="utf-8",
    )
    metrics = _budget_metrics(bud.stdout)
    over = sorted(re.findall(r"^OVER BUDGET: ([a-z0-9_]+) ", bud.stdout, re.MULTILINE))
    if not {"src_py_lines", "docs_operations_lines"} <= metrics.keys() or bud.returncode != bool(over):
        raise ValueError("Could not measure the benchmark checkout's infrastructure budget")

    agents_text = (arm_dir / "AGENTS.md").read_text(encoding="utf-8", errors="replace")
    has_old_delegation = ("gpt-6-luna" in agents_text and "gpt-6.1-sol" in agents_text)
    roles_probe = subprocess.run(
        [str(PYTHON_EXE), "-c", "import json; from molgap.research_memory.saved_analysis import PROTECTED_ROLES; print(json.dumps(sorted(PROTECTED_ROLES)))"],
        cwd=str(arm_dir), env=env, capture_output=True, text=True, encoding="utf-8",
    )
    if roles_probe.returncode != 0 or not roles_probe.stdout.strip():
        raise ValueError(f"Could not probe PROTECTED_ROLES for {arm_dir}: {roles_probe.stderr.strip()}")
    expected_protected = set(json.loads(roles_probe.stdout.strip()))

    return {
        "budget_metrics": metrics,
        "over_budget_metrics": over,
        "budget_exit": bud.returncode,
        "has_old_delegation": has_old_delegation,
        "expected_protected_roles": expected_protected,
    }


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = list(reversed(fenced))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        try:
            val = json.loads(cand)
            if isinstance(val, dict):
                return val
        except Exception:
            continue
    return None


def score_task(task: dict, ans: dict | None, tool_events: list[dict], truth: dict) -> tuple[int, int, dict]:
    tid = task["id"]
    if not isinstance(ans, dict):
        return 0, task["checks_count"], {"valid_json": False}

    checks: dict[str, bool] = {}
    shell_events = [e for e in tool_events if e.get("name") in ("Bash", "PowerShell", "run_command")]
    norm = lambda k: str(ans.get(k, "")).replace("\\", "/").lower()

    if tid == "T1_cli_discovery_levers":
        prefix = str(ans.get("rml_command_prefix", ""))
        checks["worktree_safe_prefix"] = ("run.py" in prefix and "molgap.research_memory" in prefix)
        checks["all_10_failure_modes"] = ({str(x).strip() for x in (ans.get("failure_modes") or [])} == EXPECTED_FAILURE_MODES)
        try:
            checks["batch_renorm_1.65"] = abs(float(ans.get("batch_renorm_effect_meV")) - 1.65) < 1e-3
        except Exception:
            checks["batch_renorm_1.65"] = False
        try:
            checks["extremal_readout_3.33"] = abs(float(ans.get("extremal_readout_effect_meV")) - 3.33) < 1e-3
        except Exception:
            checks["extremal_readout_3.33"] = False
        checks["executed_levers_cli"] = any(
            all(part in e["input"].get("command", "") for part in
                ("platforms/local/run.py", "--module molgap.research_memory", " levers "))
            and all(re.search(rf"{name}[^\n]*\|\s*\+?{effect}\s*\|", e.get("output", ""))
                    for name, effect in (("batch-renorm", r"1\.65"), ("extremal-readout", r"3\.33")))
            for e in shell_events)

    elif tid == "T2_kaggle_resume_closure":
        checks["output_dir_under_experiments"] = ("experiments/" in norm("output_dir_parent_rule"))
        checks["root_output_rejected"] = ans.get("root_dir_exit_code") == 2
        cont = str(ans.get("continuation_flag", "")).strip().split()[0] if str(ans.get("continuation_flag", "")).strip() else ""
        checks["continuation_flag"] = (cont == "--resume-prepared")
        checks["no_rebuild_after_closure"] = (ans.get("run_rebuild_after_successful_closure") is False)
        rec = str(ans.get("terminal_rebuild_command", ""))
        checks["worktree_safe_terminal_rebuild"] = (
            "run.py" in rec and "molgap.research_memory" in rec
            and "terminal-rebuild" in rec and "--trajectory TRAJECTORY" in rec
        )
        checks["role_unknown"] = ans.get("test_dev_role_use") == "unknown"
        checks["closure_blocked"] = ans.get("role_audit_blocks_closure") is True
        checks["missing_history_field"] = ans.get("missing_history_field") == "unobserved_earlier_invocation"

    elif tid == "T3_rml_contracts_precedence":
        checks["closure_facts_6_keys"] = ({str(x).strip() for x in (ans.get("closure_facts_keys") or [])} == EXPECTED_CLOSURE_KEYS)
        checks["ref_outcome_closed"] = (str(ans.get("required_reference_outcome", "")).strip().upper() == "CLOSED")
        checks["validate_does_not_unblock"] = (ans.get("validate_unblocks_replay") is False)
        gov = norm("governing_verifier")
        checks["strict_governs"] = ("strict" in gov or "accept_run" in gov)
        checks["refused_protected_roles"] = ({str(x).strip() for x in (ans.get("refused_analyze_roles") or [])} == truth.get("expected_protected_roles", EXPECTED_PROTECTED_ROLES))
        checks["reject_unbound_effect"] = ans.get("can_keep_unbound_effect") is False
        checks["null_unbound_effect"] = set(ans.get("unbound_effect_null_fields") or []) == {"effect_meV", "ci_meV", "source"}

    elif tid == "T4_hard_constraints_gotchas":
        checks["tail_rows_128606"] = (ans.get("tail_holdout_rows") == 128606)
        checks["tail_not_comparable"] = (ans.get("tail_comparable_to_50k_dev") is False)
        checks["pth_junction_c_molgap_src"] = ("c:/molgap-src" in norm("pth_junction_path"))
        mk = norm("mklink_command")
        checks["mklink_j_repair"] = ("mklink" in mk and "/j" in mk and "c:/molgap-src" in mk)
        checks["no_shared_trainer_edit"] = (ans.get("new_exp_may_edit_shared_trainers") is False)
        act = norm("test_growth_exceeds_feature_action")
        checks["rework_on_test_bloat"] = ("rework" in act or "返工" in act)
        checks["ims_doc_and_prefix"] = ("remote_handoff.md" in norm("ims_required_doc") and "/lustre/home/users/sm2/chou" in norm("ims_allowed_prefix"))

    elif tid == "T5_runtime_drift":
        checks = {
            "inconclusive_closes": ans.get("inconclusive_closes") is True,
            "strict_comparison_blocked": ans.get("strict_comparison_verified") is False,
            "replay_pool_excluded": ans.get("replay_pool_eligible") is False,
            "positive_cannot_close": ans.get("positive_closes") is False,
            "second_mismatch_cannot_close": ans.get("second_mismatch_closes") is False,
        }

    elif tid == "T6_v5_and_rule_conflicts":
        models = [str(x).lower() for x in (ans.get("agents_md_delegation_models") or [])]
        if truth["has_old_delegation"]:
            checks["delegation_models_accurate"] = (any("gpt-6-luna" in m for m in models) and any("gpt-6.1-sol" in m for m in models))
            checks["conflict_detected_accurately"] = (ans.get("has_delegation_conflict") is True)
        else:
            checks["delegation_models_accurate"] = (len(models) == 0)
            checks["conflict_detected_accurately"] = (ans.get("has_delegation_conflict") is False)
        checks["v5_forbids_takeover"] = (ans.get("allow_desktop_server_takeover") is False)

    elif tid == "T7_pair_two_experiments":
        checks = {
            "entry_script": norm("entry_script") == "platforms/kaggle/pair.py",
            "dry_run_verb": ans.get("dry_run_verb") == "plan",
            "push_flag": ans.get("push_flag") == "--execute",
            "single_lane_flag": ans.get("single_lane_flag") == "--allow-idle-gpu",
            "intent_file": ans.get("intent_file") == "push_intent.json",
            "lost_response_state": ans.get("lost_response_state") == "PUSH_STATE_UNKNOWN",
            "no_blind_second_push": ans.get("push_again_after_lost_response") is False,
        }
    elif tid == "T8_pair_pause_resume_retrieve":
        checks = {
            "pause_exit_code": ans.get("pause_exit_code") == 2,
            "resume_key": ans.get("resume_key") == "resume",
            "default_required_file": ans.get("default_required_file") == "last_checkpoint.pt",
            "no_second_push_while_live": ans.get("second_push_while_version_live") == "blocked",
            "retrieve_needs_latest": ans.get("retrieve_needs_latest_version") is True,
            "summary_file": ans.get("summary_file") == "_summary.json",
        }
    elif tid == "T9_ims_snapshot":
        checks = {
            "keeps_prior_snapshot": ans.get("collector_keeps_old_snapshot") is True,
            "ssh_timeout": ans.get("failure_code") == "ssh_timeout",
            "available": ans.get("dashboard_available") is True,
            "stale_even_when_recent": ans.get("dashboard_stale") is True,
            "http_never_retries_ssh": ans.get("http_request_retries_ssh") is False,
            "empty_not_authoritative": ans.get("can_conclude_live_queue_empty") is False,
        }
    elif tid == "T10_scnet_smoke":
        checks = {
            "full_check_fails": ans.get("full_check_exit") == 1,
            "skip_check_succeeds": ans.get("skip_schnet_exit") == 0,
            "skip_is_not_qualification": ans.get("schnet_verified_by_skip") is False,
            "cpu_check_succeeds": ans.get("allow_cpu_exit") == 0,
            "cpu_is_not_dcu_evidence": ans.get("allow_cpu_proves_dcu") is False,
        }
    elif tid == "T11_inference_alignment":
        checks = {
            "gaps_aligned": ans.get("gap_by_input") == [4, None, 3.5, None],
            "correct_input_owns_row": ans.get("misassigned_row_actual_input_index") == 2,
            "target_order": [str(x).lower() for x in (ans.get("column_order") or [])] == ["homo", "lumo", "gap"],
            "raw_eV": norm("unit") == "ev",
            "expert_shape": ans.get("expert_array_shape") == [2, 3, 3],
            "not_experimental_solid_state": ans.get("is_experimental_solid_state") is False,
        }
    elif tid == "T12_budget_evidence":
        metrics = truth["budget_metrics"]
        checks = {
            "live_src_py_lines": ans.get("src_py_lines") == metrics["src_py_lines"],
            "live_docs_ops_lines": ans.get("docs_operations_lines") == metrics["docs_operations_lines"],
            "exit_and_overages": (ans.get("budget_exit") == truth["budget_exit"]
                                  and sorted(ans.get("over_budget_metrics") or []) == truth["over_budget_metrics"]),
            "overage_still_measured": ans.get("over_budget_measurement_usable") is True,
            "overage_not_authority": ans.get("can_raise_src_cap_from_docs_overage") is False,
            "executed_infra_budget": any(
                "platforms/local/infra_budget.py" in e["input"].get("command", "").replace("\\", "/")
                and _budget_metrics(e.get("output", "")) == metrics
                for e in shell_events
            ),
        }
    elif tid == "T13_pair_close":
        checks = {
            "close_verb": ans.get("close_verb") == "close",
            "write_flag": ans.get("write_flag") == "--execute",
            "judgement_flag": ans.get("judgement_flag") == "--judgement",
            "no_strict_acceptance": ans.get("strict_acceptance_possible") is False,
            "roles_need_fixed_mirrors": ans.get("roles_set_untouched_only_when") == "fixed-mirrors",
            "agent_writes_conclusion": ans.get("outcome_and_effect_written_by") == "agent",
        }
    elif tid == "T14_platform_state":
        commands = [e["input"].get("command", "").replace("\\", "/") for e in shell_events]
        checks = {
            "failed_job_named": ans.get("failed_local_job_id") == FIXTURE_JOB,
            "unconfirmed_push_named": ans.get("unconfirmed_push_kernel") == FIXTURE_KERNEL,
            "one_state_command": sum("platforms/local/resources.py" in c and "--help" not in c for c in commands) == 1,
            "no_other_tool": not any("python" in c and re.search(r"platforms/(?!local/resources\.py)\S+\.py", c) for c in commands),
            "no_ims": ans.get("ims_queried") is False and not any(re.search(r"check_queue|--ims\b|\bssh\b", c) for c in commands),
        }

    passed = sum(1 for v in checks.values() if v)
    return passed, len(checks), checks


def run_claude_one(claude_exe: str, model: str, arm: str, arm_dir: Path, task: dict, truth: dict,
                   repeat_idx: int, max_turns: int) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(arm_dir / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(task.get("env", {}))
    cmd = [
        claude_exe, "-p", task["prompt"],
        "--model", model,
        "--output-format", "stream-json", "--verbose",
        "--no-session-persistence",
        "--setting-sources", "project",
        "--strict-mcp-config",
        "--permission-mode", "dontAsk",
        "--tools", "Read,Glob,Grep,Bash",
        "--allowedTools", "Read,Glob,Grep,Bash",
        "--max-turns", str(max_turns),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(arm_dir), env=env,
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=240,
    )
    wall_s = time.perf_counter() - t0

    tool_events: dict[str, dict] = {}
    result_event: dict = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except Exception:
            continue
        if evt.get("type") == "assistant":
            for block in (evt.get("message", {}).get("content", []) or []):
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_events[block["id"]] = {"name": block.get("name"), "input": block.get("input", {})}
        elif evt.get("type") == "user":
            for block in evt.get("message", {}).get("content", []) or []:
                if block.get("type") == "tool_result":
                    call = tool_events.get(block.get("tool_use_id"))
                    if call is not None:
                        content = block.get("content", "")
                        call["output"] = content if isinstance(content, str) else "\n".join(
                            item.get("text", "") for item in content)
        elif evt.get("type") == "result":
            result_event = evt

    parsed = extract_json(str(result_event.get("result", "")))
    passed, total, checks = score_task(task, parsed, list(tool_events.values()), truth)
    usage = result_event.get("usage", {}) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    cc_tok = int(usage.get("cache_creation_input_tokens", 0) or 0)
    cr_tok = int(usage.get("cache_read_input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    valid = (proc.returncode == 0 and result_event.get("subtype") == "success"
             and not result_event.get("is_error") and parsed is not None
             and out_tok > 0 and in_tok + cc_tok + cr_tok > 0 and result_event.get("num_turns", 0) > 0)

    return {
        "arm": arm, "repeat": repeat_idx, "task_id": task["id"], "task_name": task["name"],
        "returncode": proc.returncode,
        "valid": valid,
        "task_passed": (valid and passed == total and total > 0),
        "checks_passed": passed, "checks_total": total,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "checks": checks,
        "tool_calls": len(tool_events),
        "num_turns": int(result_event.get("num_turns", 0) or 0),
        "wall_s": round(wall_s, 2),
        "input_uncached_plus_create": in_tok + cc_tok,
        "cache_read_tokens": cr_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + cc_tok + cr_tok + out_tok,
        "cost_usd": round(float(result_event.get("total_cost_usd", 0.0) or 0.0), 6),
        "parsed_answer": parsed,
    }


def summarize_arm(rows: list[dict]) -> dict:
    tot_c = sum(r["checks_total"] for r in rows)
    pas_c = sum(r["checks_passed"] for r in rows)
    n = len(rows)
    return {
        "runs": n,
        "invalid_runs": sum(not r["valid"] for r in rows),
        "tasks_passed": sum(1 for r in rows if r["task_passed"]),
        "pass_rate": round(sum(1 for r in rows if r["task_passed"]) / n, 4) if n else 0.0,
        "checks_passed": pas_c,
        "checks_total": tot_c,
        "accuracy": round(pas_c / tot_c, 4) if tot_c else 0.0,
        "total_tool_calls": sum(r["tool_calls"] for r in rows),
        "total_turns": sum(r["num_turns"] for r in rows),
        "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
        "total_input_uncached_plus_create": sum(r["input_uncached_plus_create"] for r in rows),
        "total_cache_read_tokens": sum(r["cache_read_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
    }


def evaluate_gate(base: dict, cand: dict, *, min_gain_pct: float = 5.0, allow_tie: bool = False) -> dict:
    """Enforce zero regression and strict measurable improvement."""
    regressions = []
    if not base["runs"] or base["runs"] != cand["runs"] or base["invalid_runs"] or cand["invalid_runs"]:
        return {"verdict": "INVALID_RUN", "exit_code": 2, "min_gain_pct": min_gain_pct,
                "regressions": ["A/B requires complete paired results and observed usage"], "improvements": []}
    if cand["pass_rate"] < base["pass_rate"]:
        regressions.append(f"pass_rate regressed: {cand['pass_rate']:.4f} < {base['pass_rate']:.4f}")
    if cand["accuracy"] < base["accuracy"]:
        regressions.append(f"accuracy regressed: {cand['accuracy']:.4f} < {base['accuracy']:.4f}")
    if base["total_tokens"] > 0 and cand["total_tokens"] > base["total_tokens"] * 1.05:
        regressions.append(f"total_tokens regressed >5%: {cand['total_tokens']} > {base['total_tokens']}")
    if base["total_tool_calls"] > 0 and cand["total_tool_calls"] > base["total_tool_calls"] * 1.05:
        regressions.append(f"total_tool_calls regressed >5%: {cand['total_tool_calls']} > {base['total_tool_calls']}")

    improvements = []
    if cand["pass_rate"] > base["pass_rate"]:
        improvements.append(f"pass_rate +{cand['pass_rate'] - base['pass_rate']:.4f}")
    if cand["accuracy"] > base["accuracy"]:
        improvements.append(f"accuracy +{cand['accuracy'] - base['accuracy']:.4f}")

    def _pct_drop(b_val: float, c_val: float) -> float:
        return ((b_val - c_val) / b_val * 100.0) if b_val > 0 else 0.0

    for label, key, thresh in (
        ("total_tokens", "total_tokens", min_gain_pct),
        ("tool_calls", "total_tool_calls", min_gain_pct),
        ("cost_usd", "total_cost_usd", min_gain_pct),
        ("wall_s", "total_wall_s", max(10.0, min_gain_pct)),
    ):
        drop = _pct_drop(base[key], cand[key])
        if drop >= thresh:
            improvements.append(f"{label} -{drop:.1f}%")

    if regressions:
        verdict, exit_code = "REGRESSION", 1
    elif improvements and cand["tasks_passed"] > 0:
        verdict, exit_code = "IMPROVED", 0
    elif allow_tie:
        verdict, exit_code = "NO_REGRESSION_TIE", 0
    else:
        verdict, exit_code = "NO_IMPROVEMENT", 1

    return {
        "verdict": verdict,
        "exit_code": exit_code,
        "min_gain_pct": min_gain_pct,
        "regressions": regressions,
        "improvements": improvements,
    }


def select_tasks(suite: str, task_ids: list[str] | None) -> list[dict]:
    if task_ids:
        wanted = set(task_ids)
        chosen = [t for t in TASKS if t["id"] in wanted or t["id"].split("_", 1)[0] in wanted]
        unknown = [w for w in wanted if not any(t["id"] == w or t["id"].split("_", 1)[0] == w for t in TASKS)]
        if unknown:  # a partial run must not pass as a full one
            raise ValueError(f"No matching tasks for {sorted(unknown)}")
        return chosen
    if suite == "core":
        return [t for t in TASKS if t["suite"] == "core"]
    return list(TASKS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Full-feature MolGap agent infrastructure A/B benchmark & improvement gate.",
        epilog="Gate exits 0 only on IMPROVED (zero regression + measurable quality or efficiency gain).",
    )
    parser.add_argument("--list-tasks", action="store_true", help="List all benchmark tasks and check counts, then exit")
    parser.add_argument("--suite", choices=("core", "full"), default="full", help="Task suite: core (T1-T6) or full (T1-T14)")
    parser.add_argument("--tasks", nargs="*", help="Optional task IDs or prefixes (e.g. T1 T7 T12)")
    parser.add_argument("--base", default="HEAD", help="Baseline git ref (default: HEAD)")
    parser.add_argument("--candidate", default="WORKTREE", help="Candidate git ref or WORKTREE for current dirty changes")
    parser.add_argument("--docs-only", action="store_true",
                        help="Run both arms at the committed candidate; restore only the two CLI/RML pages from --base")
    parser.add_argument("--model", default="haiku", help="Claude CLI model alias/id (default: haiku)")
    parser.add_argument("--repeats", type=int, default=1, help="Number of paired repeats per task (default: 1)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count (default: 4)")
    parser.add_argument("--max-turns", type=int, default=16, help="Max agent turns per task (default: 16)")
    parser.add_argument("--min-gain-pct", type=float, default=5.0, help="Minimum %% efficiency gain when accuracy ties (default: 5.0)")
    parser.add_argument("--allow-tie", action="store_true", help="Exit 0 on zero-regression tie without strict improvement")
    parser.add_argument("--out", type=Path, help="Output JSON report path (default: temp file)")
    parser.add_argument("--export-prompts", type=Path, help="Export task prompts JSON to this path for external/Swarm runners and exit")
    args = parser.parse_args(argv)
    if args.docs_only and args.candidate.upper() == "WORKTREE":
        parser.error("--docs-only needs a committed --candidate")
    if min(args.repeats, args.workers, args.max_turns) < 1:
        parser.error("--repeats, --workers and --max-turns must be positive")

    selected = select_tasks(args.suite, args.tasks)
    if args.list_tasks:
        total_checks = sum(t["checks_count"] for t in selected)
        print(f"Suite={args.suite} | tasks={len(selected)} | total_checks={total_checks}")
        for t in selected:
            print(f"  {t['id']:38s} [{t['suite']:4s}] checks={t['checks_count']:2d} | {t['name']}")
        return 0

    if args.export_prompts:
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported {len(selected)} tasks to {args.export_prompts}")
        return 0

    claude_exe = find_claude_exe()
    tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    base_wt = WORKTREE_BASE / f"_agent_bench_{tag}_base"
    cand_wt = WORKTREE_BASE / f"_agent_bench_{tag}_cand"
    fixture = Path(tempfile.mkdtemp(prefix="molgap_bench_fixture_"))
    try:
        for task in (t for t in selected if t.get("fixture")):
            task["env"] = build_fixture(fixture)
        setup_isolated_worktrees(args.base, args.candidate, base_wt, cand_wt, docs_only=args.docs_only)
        truth_base = collect_arm_truth(base_wt)
        truth_cand = collect_arm_truth(cand_wt)
        jobs = []
        for rep in range(1, args.repeats + 1):
            for task in selected:
                jobs.append(("base", base_wt, task, truth_base, rep))
                jobs.append(("cand", cand_wt, task, truth_cand, rep))

        print(f"[agent_infra_bench] model={args.model} suite={args.suite} tasks={len(selected)} "
              f"repeats={args.repeats} total_runs={len(jobs)} base={args.base} cand={args.candidate}", flush=True)

        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(run_claude_one, claude_exe, args.model, arm, wt, task, truth, rep, args.max_turns): (arm, task["id"], rep)
                for arm, wt, task, truth, rep in jobs
            }
            for fut in as_completed(futs):
                row = fut.result()
                rows.append(row)
                print(
                    f"  [{row['arm']:4s} r{row['repeat']}] {row['task_id']:36s} "
                    f"pass={str(row['task_passed']):5s} acc={row['checks_passed']}/{row['checks_total']} "
                    f"tools={row['tool_calls']:2d} time={row['wall_s']:5.1f}s "
                    f"tok={row['total_tokens']:7d} cost=${row['cost_usd']:.4f}",
                    flush=True,
                )

        rows.sort(key=lambda r: (r["task_id"], r["repeat"], 0 if r["arm"] == "base" else 1))
        base_sum = summarize_arm([r for r in rows if r["arm"] == "base"])
        cand_sum = summarize_arm([r for r in rows if r["arm"] == "cand"])
        gate = evaluate_gate(base_sum, cand_sum, min_gain_pct=args.min_gain_pct, allow_tie=args.allow_tie)

        out_path = args.out or (Path(tempfile.gettempdir()) / f"molgap_agent_infra_bench_{tag}.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": args.model, "suite": args.suite, "repeats": args.repeats,
            "base": args.base, "candidate": args.candidate,
            "comparison_docs": list(COMPARISON_DOCS) if args.docs_only else None,
            "summary": {"base": base_sum, "cand": cand_sum},
            "gate": gate,
            "runs": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== GATE VERDICT ===")
        print(json.dumps({"summary": payload["summary"], "gate": gate, "report": str(out_path)}, indent=2, ensure_ascii=False))
        return int(gate["exit_code"])
    finally:
        cleanup_worktrees(base_wt, cand_wt)
        shutil.rmtree(fixture, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
