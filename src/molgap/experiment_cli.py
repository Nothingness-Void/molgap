"""Thin local ExperimentSpec CLI; no submission or scientific authority."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import shutil
import sys

from . import platform_registry as _reg
from .common.spec import require
from .closure_prep import is_cpu_test
from .experiment_launch import (
    _safe_local, build_launch_receipt, canonical_json,
    reconcile_platform_response, write_launch_receipt,
)
from .experiment_package import build_experiment_source_package
from .experiment_preflight import LOADER_MODE, MODEL_MODE, run_experiment_preflight, check_release_inputs, _atomic
from .experiment_prospective import plan_prospective
from .experiment_spec import ExperimentSpec
from .experiment_workflow import check_experiment_preparation, prepare_experiment_release
from .experiment_terminal import (
    TerminalDescriptor, execute_terminal_descriptor, translate_terminal_descriptor,
)
from .research_memory.schemas import TRAJECTORY_OUTCOMES

_SUCCESS = {"COMPLETE", "MECHANICALLY_VERIFIED"}  # any other status exits 1
_OUTCOMES = tuple(sorted(TRAJECTORY_OUTCOMES))
_DEFAULT_RECEIPT = Path("D:/molgap-artifacts/retirement/baseline_receipt.json")
# Cleanup scopes of platforms/local/reclaim_storage.py: keep in step with its EPHEMERAL_DIR_* tuples.
_EPHEMERAL_PREFIXES = ("verify_work", "smoke", "pre_pi_fix", "frozen_init_rehearsal", "rehearsal", "resume_dataset",
                       "interrupted-", "scratch", "source_roundtrip", "mirror-dev")
_EPHEMERAL_SUFFIXES = ("-roundtrip", "-error-output")
_RECLAIM_OK = frozenset({"CLEAN", "REMOVED", "OK"})
_VERDICT_OUTCOMES = {  # RML trajectory outcomes (schemas.TRAJECTORY_OUTCOMES) a verdict may close with; ACTIVE never
    "KEEP": frozenset({"POSITIVE_UNDER_CONTRACT", "READY_FOR_DESKTOP", "INFRASTRUCTURE_ONLY", "CLOSED"}),
    "STOP": frozenset({"NEGATIVE_UNDER_CONTRACT", "POSITIVE_BELOW_GATE", "STOP_FOR_COST", "NO_TRAIN", "DUPLICATE_EVIDENCE",
                       "INFRASTRUCTURE_ONLY", "CLOSED"}),
    "INCONCLUSIVE": frozenset({"INCONCLUSIVE"})}
CLOSURE_FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".pkl", ".parquet")  # weights and arrays stay on the owner branch
_ROLE_HELP = "Observed truth ROLE=STATE (official_validation|test_dev|test_challenge = untouched|consumed|not_applicable|unknown)"
_LOOP_HELP = {
    "check-workflow": "Check frozen spec and RML policy blockers before submission",
    "prepare-resume": "Stage continuation inputs from a paused retrieval directory",
}
_LOOP_DESC = {
    "validate-spec": "Validate canonical ExperimentSpec JSON and print its spec identity.",
    "package": "Build a deterministic commit-bound source package from allowlist or AST dependencies.",
    "preflight": "Run local loader/model preflight against a pinned dataset shard manifest.",
    "launch-receipt": "Build or reconcile a verified local launch receipt.",
    "terminal": "Translate or execute a canonical TerminalDescriptor JSON.",
    "plan-prospective": "Generate prospective RML planning records from a frozen spec.",
    "check-release": "Verify packaged release inputs, recipes, modules and manifests.",
    "check-acceptance": "Check mechanical acceptance prerequisites for a workflow plan.",
    "inspect-output": "Inspect one arm's retrieved artifacts against frozen expectations.",
    "accept-terminal": "Verify and optionally execute a terminal descriptor against retrieved outputs.",
    "prepare-workflow": "Prepare platform-neutral workflow staging from a frozen plan.",
    "prepare-family-training": "Stage shared K1/GPTrans family training source and inputs.",
    "accept-workflow": "Mechanically inspect, diagnose, stage or close a retrieved run (use via platforms/local/accept_run.py).",
    "build-terminal": "Build a terminal package descriptor from retrieved observations or execution state.",
    "prepare-release": "Prepare a release payload from a staged workflow directory.",
    "check-preparation": "Verify a staged workflow preparation directory.",
    "workflow-info": "Print resolved metadata for a frozen workflow spec.",
    "check-workflow": "Check frozen spec and RML policy blockers before submission.",
    "build-resume": "Build a single-arm resume payload from incomplete run output.",
    "prepare-resume": "Stage continuation inputs from a paused retrieval directory.",
    "source-dependencies": "Compute AST source dependency closure for a frozen spec.",
}

class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **dict(kwargs, allow_abbrev=False))

    def error(self, message):  # an unknown command must not list the hidden plumbing commands
        raise ValueError("unknown command; run '-- --help' for the command list" if message.startswith("argument <command>: invalid choice") else message)

    def print_help(self, file=None):
        print(canonical_json({"help": self.format_help()}), file=file or sys.stdout)

def _local(value: str) -> Path:
    path = Path(value).absolute()
    # Reuse the launch boundary: no network, traversal, link or reparse paths.
    _safe_local(path)
    return path

def _json(path: Path):
    """Strict canonical JSON loader owned by the family workflow (imported lazily)."""
    from .experiment_family_workflow import _json as load
    return load(path)

def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")

def _bindings(values, local=False):
    result = {}
    for entry in values:
        arm, separator, value = entry.partition("=")
        require(separator and arm and value and (arm not in result), "Expected unique ARM=VALUE bindings")
        result[arm] = _local(value) if local else value
    return result

def _add(command, flags: str, **kwargs):
    """Add several flags that share one configuration."""
    for flag in flags.split():
        command.add_argument(flag, **kwargs)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="platforms/local/run.py --",
        description="Local MolGap experiment CLI (no submission or scientific authority). "
                    "Run '<command> --help' for flags; internal plumbing commands are omitted below "
                    "(see docs/operations/LIFECYCLE_MAP.md).",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    catalog = commands.add_parser("catalog", help="List families and addons (--compact; runnable=false does not forbid work)")
    catalog.add_argument("--compact", action="store_true",
        help="One text line per family/addon: id, runnable_via_compiler, reason, purpose")
    freeze = commands.add_parser("freeze-input", help="Freeze editable experiment.json, protocol.md and decision.md to HEAD")
    freeze.add_argument("--experiment", required=True, type=_local, help="Path to editable experiment.json")
    _add(freeze, "--repo-root", required=True, type=_local)
    locate = commands.add_parser("locate-run", help="Resolve a frozen local run's files and SHA-256 without network access")
    _add(locate, "--profile --repo-root", required=True, type=_local)
    _add(locate, "--run-id --attempt-id", required=True)
    draft = commands.add_parser("draft-role-audit", description="Draft observed protected-role audit records for a run.")
    _add(draft, "--profile --repo-root --output-dir", required=True, type=_local)
    _add(draft, "--run-id --attempt-id", required=True)
    _add(draft, "--retrieved-root --continuation-receipt", type=_local)
    draft.add_argument("--protected-role-use", action="append", default=[], metavar="ROLE=STATE", help=_ROLE_HELP)
    closure = commands.add_parser("draft-closure", help="Draft closure_input.draft.json, facts and role audit under experiments/<exp>/")
    _add(closure, "--profile --repo-root", required=True, type=_local)
    closure.add_argument("--output-dir", type=_local, help="Must be under experiments/<experiment>/ (default: audit_closure; repo-root path exits 2)")
    _add(closure, "--run-id --attempt-id", required=True)
    _add(closure, "--retrieved-root --continuation-receipt", type=_local)
    closure.add_argument("--resume-prepared", type=_local, help="Resolve the bound successor receipt")
    closure.add_argument("--protected-role-use", action="append", default=[], metavar="ROLE=STATE", help=_ROLE_HELP)
    imported = commands.add_parser("import-closure", help="Import one closed experiment's evidence into the checked-out parent branch")
    _add(imported, "--repo-root", required=True, type=_local)
    imported.add_argument("--experiment", required=True, help="directory name under experiments/")
    _add(imported, "--source-branch", required=True)
    imported.add_argument("--apply", action="store_true", help="default: list the paths only")
    imported.add_argument("--baseline-receipt", type=_local, default=_DEFAULT_RECEIPT)
    diagnose = commands.add_parser("diagnose", help="Compare control vs candidate predictions and curves (read-only)")
    _add(diagnose, "--control --candidate", type=_local)
    _add(diagnose, "--run-id --attempt-id")
    _add(diagnose, "--profile", type=_local)
    _add(diagnose, "--repo-root", type=_local, default=Path.cwd())
    _add(diagnose, "--retrieved-root --outputs --output", type=_local)
    _add(diagnose, "--threshold-ev --noninferiority-margin-ev", type=float)
    _add(diagnose, "--bootstrap-samples", type=int)
    _add(diagnose, "--seed", type=int, default=42)
    _add(diagnose, "--verbose", action="store_true")
    for name in _LOOP_DESC:
        command = commands.add_parser(name, description=_LOOP_DESC[name], **({"help": _LOOP_HELP[name]} if name in _LOOP_HELP else {}))
        by_run = name in {"inspect-output", "accept-workflow", "build-resume", "prepare-resume", "build-terminal"}
        if by_run:
            identity = command.add_mutually_exclusive_group(required=True)
            _add(identity, "--spec", type=_local)
            _add(identity, "--run-id")
            _add(command, "--profile", type=_local)
            _add(command, "--attempt-id")
        else:
            _add(command, "--spec", required=True, type=_local)
        if name == "inspect-output":
            _add(command, "--repo-root", type=_local)
        if name in {"package", "terminal", "plan-prospective", "check-acceptance", "accept-terminal", "prepare-workflow", "prepare-family-training", "accept-workflow", "prepare-release", "check-preparation", "build-terminal", "build-resume", "prepare-resume", "source-dependencies", "check-workflow"}:
            _add(command, "--repo-root", required=True, type=_local)
        if name in {"package", "preflight", "prepare-workflow", "prepare-family-training", "prepare-release", "build-resume", "prepare-resume"}:
            _add(command, "--output", required=True, type=_local)
        if name in {"preflight", "launch-receipt", "check-release", "inspect-output", "accept-terminal", "accept-workflow", "build-terminal", "build-resume", "prepare-resume"}:
            _add(command, "--package", required=not by_run, type=_local)
            _add(command, "--expected-package-identity", required=not by_run)
        if name in {"build-resume", "prepare-resume"}:
            _add(command, "--prepared --receipt", type=_local)
            if name == "build-resume":
                _add(command, "--arm", required=True)
                _add(command, "--source-output", required=True, type=_local)
                _add(command, "--recovery-repair", type=_local, help="Pinned repair declaration (commit/files), retaining the original package")
            else:
                source = command.add_mutually_exclusive_group(required=True)
                _add(source, "--resume-plan", type=_local)
                _add(source, "--paused-root", type=_local, help="Retrieved version directory containing every paused arm")
                _add(command, "--pause-after-step --allocation-wall-limit-seconds --cleanup-reserve-seconds", type=int)
        elif name in {"prepare-release", "check-preparation"}:
            _add(command, "--workflow", required=True, type=_local)
        elif name == "build-terminal":
            _add(command, "--receipt", type=_local)
            source = command.add_mutually_exclusive_group(required=True)
            _add(source, "--observations --execution-state", type=_local)
            _add(command, "--locations", type=_local)
            _add(command, "--output", required=True, type=_local)
            _add(command, "--retrieved-root", type=_local)
            _add(command, "--outcome", choices=_OUTCOMES)
            _add(command, "--decision-ref", type=_local)
        elif name in {"prepare-workflow", "prepare-family-training", "check-workflow"}:
            _add(command, "--plan", required=True, type=_local)
            if name == "prepare-family-training":
                _add(command, "--auto-dependencies", action="store_true")
        elif name == "accept-workflow":
            _add(command, "--receipt --outputs --locations --retrieved-root", type=_local)
            _add(command, "--diagnose --stage-terminal", action="store_true")
            outcomes = command.add_mutually_exclusive_group()
            _add(outcomes, "--outcome", choices=_OUTCOMES)
            _add(outcomes, "--arm-outcome", action="append", metavar="ARM=OUTCOME",
                help="Per-arm terminal outcome; repeat per arm. Valid OUTCOME: " + "|".join(_OUTCOMES))
            decisions = command.add_mutually_exclusive_group()
            _add(decisions, "--decision-ref", type=_local)
            _add(decisions, "--arm-decision-ref", action="append", metavar="ARM=PATH",
                help="Per-arm repository-local decision path; repeat for each arm")
            _add(command, "--arm-facts-ref", action="append", metavar="ARM=PATH",
                help="Optional per-arm closure_facts JSON, hash-bound into the decision")
            _add(command, "--role-audit", help="relative paths resolve against --repo-root")
            _add(command, "--output", type=_local, help="Optional diagnostic JSON file or report directory")
            _add(command, "--bootstrap-samples", type=int)
            _add(command, "--seed", type=int, default=42)
            _add(command, "--execute", action="store_true")
            _add(command, "--execution-root --continuation-receipt", type=_local)
            _add(command, "--resume-prepared", type=_local, help="Existing prepare-resume directory; derive continuation evidence from its pins")
            _add(command, "--resume-authority", type=_local, help="Explicit recovery decision/authority retained for this continuation")
            _add(command, "--strict", action="store_true", help="Recheck retained native, strict comparison and canonical replay evidence")
            _add(command, "--dry-run", action="store_true",
                help="With --strict: read-only recheck; no closure, and new strict_qualification records are removed")
            _add(command, "--strict-inputs", type=_local, help="Per-arm local proof/comparison locations; recheck existing strict owners")
            _add(command, "--physical-runs", type=_local, help="Hash-bound physical allocation records; count each job/version once")
            _add(command, "--physical-observation", type=_local, help="Observed entry for this one job/version; requires --execution-root")
        elif name == "check-acceptance":
            _add(command, "--plan", required=True, type=_local)
        elif name in {"inspect-output", "accept-terminal"}:
            _add(command, "--receipt", required=not by_run, type=_local)
            if name == "inspect-output":
                _add(command, "--arm", required=True)
                _add(command, "--artifact-root --expectations", required=True, type=_local)
            else:
                _add(command, "--descriptor --outputs", required=True, type=_local)
                _add(command, "--execute", action="store_true")
        elif name == "package":
            source = command.add_mutually_exclusive_group(required=True)
            _add(source, "--allowlist", nargs="+", action="extend")
            _add(source, "--auto-dependencies", action="store_true")
        elif name == "source-dependencies":
            _add(command, "--extra-source", action="append", default=[])
            _add(command, "--strict-dynamic", action="store_true")
        elif name == "check-release":
            _add(command, "--dataset-manifest", action="append", default=[], metavar="ARM=LOCAL_MANIFEST")
            _add(command, "--recipe-file", required=True, action="append", metavar="ARM=PACKAGED_PATH")
            _add(command, "--initial-state", action="append", default=[], metavar="ARM=LOCAL_PATH")
            _add(command, "--required-module", required=True, action="append")
            _add(command, "--pickle-input", action="append", default=[], type=_local)
            _add(command, "--entry-script --input-root --output-report", type=_local)
        elif name == "preflight":
            _add(command, "--shard-root", required=True, type=_local)
            _add(command, "--expected-shard-manifest-sha256", required=True)
            _add(command, "--mode", choices=(LOADER_MODE, MODEL_MODE), default=LOADER_MODE)
        elif name == "launch-receipt":
            _add(command, "--output-dir", required=True, type=_local)
            _add(command, "--response", type=_local)
        elif name == "terminal":
            _add(command, "--descriptor", required=True, type=_local)
            _add(command, "--execute", action="store_true")
    who = commands.add_parser("whoami", help="read-only: environment, disk, GPU, adapters", description="One-line environment, disk, GPU, and adapter summary.")
    who.add_argument("--profile", type=_local, default=Path("D:/molgap-machine-profile.json"))
    sub = commands.add_parser("submit", help="validate and submit; dry-run unless --execute; refuses finished experiments", description="Validate spec and submit via platform adapter (dry-run by default).")
    sub.add_argument("--experiment", required=True)
    sub.add_argument("--allow-idle-gpu", action="store_true")
    sub.add_argument("--cpu-test", action="store_true", help="route test on CPU only; accepted only for a config with top-level cpu_test true, which in turn needs this flag")
    sub.add_argument("--dry-run", action="store_true", help="explicit form of the default: validate only, submit nothing")
    sub.add_argument("--resume", action="store_true", help="continue a paused run on any platform; the adapter reads the pause markers itself")
    st = commands.add_parser("status", help="read-only: arm states (local unless --remote)", description="Query arm statuses via platform adapter and fold job state.")
    st.add_argument("--experiment", required=True)
    st.add_argument("--retrieved-root", type=_local)
    st.add_argument("--remote", action="store_true")
    ret = commands.add_parser("retrieve", help="fetch arm outputs and build evidence pack; dry-run unless --execute", description="Retrieve arm outputs via platform adapter and build evidence_pack.json (dry-run by default).")
    ret.add_argument("--experiment", required=True)
    ret.add_argument("--destination", required=True, type=_local)
    close = commands.add_parser("close", help="close one experiment: --execute registers, --execute --push archives and pushes; dry-run without", description="Close one experiment in two steps (dry-run by default). --execute registers: RML terminal, index and a local commit of the closure files. --execute --push then merges or archives, removes the worktree, runs the closure gate and pushes. Nothing is pushed without --push.")
    close.add_argument("--experiment", required=True)
    close.add_argument("--verdict", required=True, choices=("KEEP", "STOP", "INCONCLUSIVE"))
    close.add_argument("--route", choices=("archive",), help="INCONCLUSIVE closes only with --route archive")
    close.add_argument("--branch", help="experiment branch to merge; its worktree is removed")
    close.add_argument("--push", action="store_true", help="with --execute: after registering, merge/archive and push (needs the user's yes)")
    for flag in ("--retrieved-root", "--trajectory", "--terminal"):
        close.add_argument(flag, type=_local)
    close.add_argument("--baseline-receipt", type=_local, default=_DEFAULT_RECEIPT)
    close.add_argument("--remote", default="origin")
    close.add_argument("--target-branch", default="molgap-desktop", help="branch a KEEP closure merges into (route tests close into a scratch clone's branch)")
    reindex = commands.add_parser("reindex", help="list unindexed experiment folders in experiments/README.md; --rml also rebuilds RML derived files and the vault", description="Add each experiments/<q>/ the index does not name (dry-run unless --execute). --rml rebuilds research_memory/derived and refreshes the vault from the primary checkout.")
    reindex.add_argument("--rml", action="store_true")
    for command, executes in ((who, 0), (sub, 1), (st, 0), (ret, 1), (close, 1), (reindex, 1)):
        command.add_argument("--repo-root", type=_local, default=Path.cwd())
        command.add_argument("--verbose", action="store_true")
        if executes: command.add_argument("--execute", action="store_true")
    for name in ("prepare-workflow", "prepare-family-training", "prepare-release", "accept-workflow"):
        commands.choices[name].add_argument("--verbose", action="store_true",
            help="Print the full owner report rather than its summary")
    return parser

def _resume_options(args) -> dict:
    """Options shared by the run-keyed and spec-keyed forms of build-resume / prepare-resume."""
    if args.command == "build-resume":
        return dict(arm_id=args.arm, source_output=args.source_output,
                    recovery_repair=_json(args.recovery_repair) if args.recovery_repair else None)
    return dict(plan=_json(args.resume_plan) if args.resume_plan is not None else None,
                paused_root=args.paused_root, pause_after_step=args.pause_after_step,
                allocation_wall_limit_seconds=args.allocation_wall_limit_seconds,
                cleanup_reserve_seconds=args.cleanup_reserve_seconds)

def _resume_code(args, result: dict) -> int:
    return 0 if args.command == "build-resume" or result["status"] == "RESUME_INPUTS_PREPARED" else 1

def _dispatch(args) -> tuple[dict, int]:
    if args.command == "diagnose":
        from .experiment_attribution import analyze_family_pair
        if args.run_id is not None:
            if args.control is not None or args.candidate is not None:
                raise ValueError("Choose run identity or control/candidate directories")
            if args.profile is None or args.attempt_id is None:
                raise ValueError("Run diagnosis requires --profile and --attempt-id")
            if args.threshold_ev is not None or args.noninferiority_margin_ev is not None:
                raise ValueError("Run diagnosis uses the frozen comparison policy")
            from .experiment_attribution import diagnose_run
            result = diagnose_run(args.profile, args.repo_root, args.run_id, args.attempt_id,
                retrieved_root=args.retrieved_root,
                supplied=_json(args.outputs) if args.outputs is not None else None,
                output=args.output, n_bootstrap=args.bootstrap_samples or 0, seed=args.seed)
            return result, 1 if result.get("status") in {"BLOCKED", "INSUFFICIENT_EVIDENCE"} else 0
        require(args.control and args.candidate, "Directory diagnosis requires --control and --candidate")
        if any(value is not None for value in (args.profile, args.attempt_id, args.retrieved_root, args.outputs)):
            raise ValueError("Run lookup options require --run-id")
        result = analyze_family_pair(
            args.control,
            args.candidate,
            output_dir=args.output,
            threshold_eV=0.003 if args.threshold_ev is None else args.threshold_ev,
            noninferiority_margin_eV=0.0005 if args.noninferiority_margin_ev is None else args.noninferiority_margin_ev,
            n_bootstrap=10000 if args.bootstrap_samples is None else args.bootstrap_samples,
            seed=args.seed,
        )
        return result, 0
    if args.command == "locate-run":
        from .experiment_input import locate_run
        return locate_run(args.profile,args.repo_root,args.run_id,args.attempt_id),0
    if args.command == "draft-role-audit":
        from .experiment_terminal_staging import draft_run_role_audits
        return draft_run_role_audits(args.profile, args.repo_root, args.run_id, args.attempt_id,
            retrieved_root=args.retrieved_root, output_dir=args.output_dir,
            protected_role_use=_bindings(args.protected_role_use),
            continuation_receipt=args.continuation_receipt), 0
    if args.command == "import-closure":
        import re, subprocess
        git = lambda *a: subprocess.run(["git", "-C", str(args.repo_root), *a], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout.split(chr(10))
        scope = ("--", "experiments/" + args.experiment, "research_memory/policies", "audit_closure/decision.md")  # last: old root pointer
        changed = lambda *dots: {p for p in git("diff", "--name-only", "--diff-filter=ACMR", *dots, *scope) if p}
        # Changed on the source branch and still different here.
        paths = sorted(p for p in changed(f"HEAD...{args.source_branch}") & changed("HEAD", args.source_branch) if not p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES))
        # Policies: only this experiment's own (its files name the policy id); never the whole directory.
        own = lambda p: not p.startswith("research_memory/policies/") or subprocess.run(["git", "-C", str(args.repo_root), "grep", "-qF",
            re.sub(r"\.\d+\.json$", "", p.rsplit("/", 1)[1]), args.source_branch, "--", "experiments/" + args.experiment]).returncode == 0
        paths = [p for p in paths if own(p)]
        base = git("merge-base", "HEAD", args.source_branch)[0]
        both = sorted(set(paths) & changed(base, "HEAD"))  # also edited here since the fork: never overwritten
        allow, path_set = set(_verified_a2_allow_dirty_paths(args.repo_root, args.baseline_receipt)), set(paths)
        dirty = [f"{xy} {p}" for xy, p in _status_entries(args.repo_root) if not (xy[0] in " ?" and p in allow and p not in path_set)]
        result = {"parent": git("branch", "--show-current")[0], "source": args.source_branch, "paths": paths, "applied": args.apply,
                  "checks": {"worktree_clean": not dirty, "dirty": dirty, "changed_on_both_sides": both}}
        if args.apply and (dirty or both): result.update(applied=False, status="BLOCKED"); return result, 1
        if args.apply and paths:
            from .research_memory.compiler import frozen_differences
            from .research_memory.pipeline import recover_terminal_derived
            git("checkout", args.source_branch, "--", *paths)
            arms = sorted({p.split("/rml_finalized/")[0] for p in paths if "/rml_finalized/" in p})
            result["rebuild"] = [(r["pipeline_status"], r.get("vault_refresh")) for r in recover_terminal_derived(args.repo_root, arms)]
            result["frozen_differences"] = frozen_differences(args.repo_root)
        return result, 1 if result.get("frozen_differences") or any(s != "COMPLETE" for s, _ in result.get("rebuild", [])) else 0
    if args.command == "draft-closure":
        from .experiment_terminal_staging import draft_closure
        home = next(iter(args.repo_root.glob(f"experiments/*/runs/{args.run_id}")), None)
        if home is not None and args.output_dir is None:
            args.output_dir = home.parents[1] / "audit_closure"
        if args.output_dir is None or (home is not None and not args.output_dir.is_relative_to(home.parents[1])):
            raise ValueError("draft-closure output must be inside this run's experiments/<experiment>/ (default audit_closure)")
        return draft_closure(args.profile, args.repo_root, args.run_id, args.attempt_id,
            retrieved_root=args.retrieved_root, output_dir=args.output_dir,
            protected_role_use=_bindings(args.protected_role_use),
            continuation_receipt=args.continuation_receipt, resume_prepared=args.resume_prepared), 0
    if args.command == "catalog":
        from dataclasses import asdict
        from .experiment_execution import TRAINING_ADAPTERS, shared_training_adapters
        from .experiment_catalog import FAMILIES,ADDONS
        # The scientific input compiler accepts exactly the shared recipe owners
        # (family_training_runner.INTERFACES) and only the addons they register.
        compiler={a.family:a for a in shared_training_adapters().values()}
        families=[]
        for key,contract in FAMILIES.items():
            adapter=TRAINING_ADAPTERS.get(key)
            families.append({**asdict(contract),"execution_support":
                "DECLARATION_ONLY" if adapter is None else
                "CPU_SYNTHETIC_ONLY" if adapter.cpu_synthetic_only else "REGISTERED_REQUIRES_QUALIFICATION",
                "runnable_via_compiler":key in compiler,
                "runnable_reason":"shared recipe owner" if key in compiler else
                    "no training adapter" if adapter is None else "not a shared recipe owner ("+adapter.module+")"})
        addons=[]
        for (name,version),c in ADDONS.items():
            owners=[k for k in compiler if k[0]==c.family]
            runnable=any((name,version) in {(a.name,a.version) for a in compiler[k].addons} for k in owners)
            reason=("registered for compiler family "+"/".join(owners[0]) if runnable else
                "empty execution_modes (declaration only)" if not c.execution_modes else
                "no compiler family for "+c.family if not owners else
                "execution_modes cover versions "+",".join(v for v,_ in c.execution_modes)
                +"; compiler family is "+"/".join(owners[0]))
            addons.append({"name":name,"version":version,**asdict(c),
                           "runnable_via_compiler":runnable,"runnable_reason":reason})
        if args.compact:
            def doc(module):
                # First docstring paragraph, whitespace collapsed so each entry stays one line.
                import ast, importlib.util
                origin=importlib.util.find_spec(module).origin
                text=ast.get_docstring(ast.parse(Path(origin).read_text(encoding="utf-8"))) or ""
                return " ".join(text.strip().split("\n\n")[0].split())
            def one_line(*parts):
                return " ".join("; ".join(p for p in parts if p).split())
            family_modules={f["source_module"] for f in families}
            def addon_purpose(a):
                # Catalog data first: a family trainer's docstring describes the trainer, not the addon.
                modes=",".join(v+":"+m for v,m in a["execution_modes"]) or "none (declaration only)"
                slot=next((f["value"] for f in a["config_fields"] if f["name"]=="slot"),None)
                return one_line(a["exclusive_group"],"slot "+slot if slot else "","modes "+modes,
                                "" if a["source_module"] in family_modules else doc(a["source_module"]))
            rows=[f"family {f['name']}/{f['version']} runnable={str(f['runnable_via_compiler']).lower()} "
                  f"| {f['runnable_reason']} | {one_line('recipe '+f['recipe'],doc(f['source_module']))}" for f in families]
            rows+=[f"addon {a['name']}/{a['version']} ({a['family']}) runnable={str(a['runnable_via_compiler']).lower()} "
                   f"| {a['runnable_reason']} | {addon_purpose(a)}" for a in addons]
            return {"lines":rows},0
        return {"families":families,"addons":addons,"submitted":False},0
    if args.command == "freeze-input":
        from .experiment_input import freeze_experiment_input
        return freeze_experiment_input(args.experiment,args.repo_root),0
    if args.command == "whoami":
        return _cmd_whoami(args.repo_root, args.profile)
    if args.command == "submit":
        return _cmd_submit(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "retrieve":
        return _cmd_retrieve(args)
    if args.command == "close":
        return _cmd_close(args)
    if args.command == "reindex":
        added = _reindex(args.repo_root, args.execute)
        if args.rml and args.execute:
            from .research_memory.compiler import rebuild_research_memory
            from .research_memory.pipeline import refresh_vault
            rebuild_research_memory(args.repo_root)
            return {"ok": True, "state": "REINDEXED", "added": added, "vault": refresh_vault(args.repo_root), "next": ""}, 0
        return {"ok": True, "state": "REINDEXED" if args.execute else "DRY_RUN", "added": added, "next": "" if args.execute or not added else "rerun with --execute"}, 0
    if args.command in {"inspect-output", "accept-workflow", "build-resume", "prepare-resume", "build-terminal"}:
        frozen = (args.package, args.expected_package_identity, args.receipt)
        if args.command in {"build-resume", "prepare-resume"}:
            frozen += (args.prepared,)
        if args.run_id is not None:
            if args.profile is None or args.attempt_id is None or args.repo_root is None:
                raise ValueError("--run-id requires --profile, --attempt-id and --repo-root")
            if any(value is not None for value in frozen):
                raise ValueError("--run-id resolves the original package/receipt/preparation; do not override them")
            from .experiment_run import (RunReconciliationRequired, inspect_run_output,
                accept_run_workflow, build_run_resume, prepare_run_resume)
            original = (args.profile, args.repo_root, args.run_id, args.attempt_id)
            try:
                if args.command == "build-terminal":
                    from .experiment_terminal_staging import stage_incomplete_run
                    result = stage_incomplete_run(*original, retrieved_root=args.retrieved_root,
                        execution_state=args.execution_state, outcome=args.outcome,
                        decision_ref=args.decision_ref, output=args.output)
                    return result, 0 if result["status"] == "DESCRIPTOR_BUILT" else 1
                if args.command == "inspect-output":
                    result = inspect_run_output(*original, arm_id=args.arm,
                        artifact_root=args.artifact_root, expectations=_json(args.expectations))
                    return result, 1 if result["status"] == "BLOCKED" else 0
                if args.command == "accept-workflow":
                    options = dict(supplied=_json(args.outputs) if args.outputs is not None else None,
                        locations=_json(args.locations) if args.locations is not None else None,
                        execute=args.execute, execution_root=args.execution_root)
                    if args.continuation_receipt is not None:
                        options["continuation_receipt"] = args.continuation_receipt
                    if args.resume_prepared is not None or args.resume_authority is not None:
                        options.update(resume_prepared=args.resume_prepared, resume_authority=args.resume_authority)
                    if args.strict_inputs is not None:
                        options["strict_inputs"] = _json(args.strict_inputs)
                    elif args.strict:
                        options["strict_inputs"] = {}
                    if args.physical_runs is not None:
                        import json
                        from .experiment_launch import _unique
                        _safe_local(args.physical_runs.absolute())
                        options["physical_runs"] = json.loads(args.physical_runs.read_text(encoding="utf-8"),
                            object_pairs_hook=_unique,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
                    if args.physical_observation is not None:
                        options["physical_observation"] = args.physical_observation
                    if args.retrieved_root is not None:
                        options["retrieved_root"] = args.retrieved_root
                    if (args.diagnose or args.stage_terminal or args.outcome is not None or args.arm_outcome is not None
                            or args.decision_ref is not None or args.arm_decision_ref is not None):
                        options.update(diagnose=args.diagnose, stage_terminal=args.stage_terminal,
                            outcome=_bindings(args.arm_outcome) if args.arm_outcome is not None else args.outcome,
                            decision_ref=_bindings(args.arm_decision_ref) if args.arm_decision_ref is not None else args.decision_ref,
                            diagnostic_output=args.output, n_bootstrap=(args.bootstrap_samples if args.bootstrap_samples is not None
                                else 2000 if args.diagnose and (args.strict or args.strict_inputs is not None) else 0), seed=args.seed)
                    elif args.output is not None or args.bootstrap_samples is not None or args.seed != 42:
                        raise ValueError("Diagnostic options require --diagnose or --stage-terminal")
                    if args.arm_facts_ref is not None:
                        options["facts_ref"] = _bindings(args.arm_facts_ref)
                    if args.role_audit is not None:
                        args.role_audit = _local(str(args.repo_root / args.role_audit)); audit = _json(args.role_audit)  # absolute stays
                        options["role_audit"] = (args.role_audit if "context" in audit
                            or all(isinstance(value, dict) for value in audit.values()) else audit)
                    if args.dry_run:
                        if not args.strict or args.outcome or args.arm_outcome:
                            raise ValueError("--dry-run is a read-only --strict recheck without an outcome")
                        options.update(execute=False, stage_terminal=False)
                    made = lambda: set(args.repo_root.glob("experiments/*/runs/*/*/strict_qualification/*"))
                    before = made()
                    try:
                        result = accept_run_workflow(*original, **options)
                    except ValueError as exc:
                        text = next(iter(args.repo_root.glob(f"experiments/*/runs/{args.run_id}")), None)
                        text = text and (text.parents[1] / "protocol.md").is_file() and (text.parents[1] / "protocol.md").read_text(encoding="utf-8")
                        if "Strict comparison remains blocked" in str(exc) and text and re.search(r"(?i)acceptance path.*pre-?registered", text):
                            raise ValueError(str(exc) + ": the protocol pre-registered a non-strict path; drop --strict") from exc
                        raise
                    finally:
                        for path in (made() - before if args.dry_run else ()):
                            shutil.rmtree(path)
                    if any(r.get("pipeline_status") == "COMPLETE" for r in result.get("results", [])):
                        from .experiment_terminal_staging import fill_status_placeholder
                        result["status_md"] = fill_status_placeholder(args.repo_root, args.run_id)
                    return result, 0 if result["status"] in _SUCCESS else 1
                resume = build_run_resume if args.command == "build-resume" else prepare_run_resume
                result = resume(*original, output=args.output, **_resume_options(args))
                return result, _resume_code(args, result)
            except RunReconciliationRequired as exc:
                return {"status": "RECONCILIATION_REQUIRED", "reason": str(exc),
                        "executed": False, "network_accessed": False}, 1
        require(args.profile is None and args.attempt_id is None, "--profile and --attempt-id require --run-id")
        if args.command == "accept-workflow":
            if any((args.retrieved_root, args.diagnose, args.stage_terminal, args.outcome, args.arm_outcome,
                    args.decision_ref, args.arm_decision_ref, args.arm_facts_ref, args.role_audit, args.output, args.strict_inputs,
                    args.strict, args.continuation_receipt, args.physical_runs, args.physical_observation,
                    args.resume_prepared, args.resume_authority)):
                raise ValueError("Automatic acceptance requires --run-id")
            require(args.outputs is not None, "Explicit Spec acceptance requires --outputs")
            require(not args.execute or args.locations is not None, "Terminal execution requires --locations")
        if any(value is None for value in frozen):
            raise ValueError("--spec requires --package, --expected-package-identity, --receipt and, for recovery, --prepared")
    raw = _read(args.spec)
    spec = (ExperimentSpec.from_frozen_json if args.command == "terminal" else ExperimentSpec.from_json)(raw)
    require(raw == spec.to_json(), "Expected canonical ExperimentSpec JSON bytes (no newline)")
    if args.command == "validate-spec":
        return {"spec_identity": spec.identity, "spec": spec.to_dict()}, 0
    if args.command == "workflow-info":
        from .experiment_execution import workflow_capabilities
        return workflow_capabilities(spec), 0
    if args.command == "check-workflow":
        from .experiment_workflow import check_workflow_readiness
        result = check_workflow_readiness(spec, args.repo_root, _json(args.plan))
        return result, 0 if result["status"] == "WORKFLOW_INPUTS_READY" else 1
    if args.command == "source-dependencies":
        from .source_dependencies import registered_dependencies
        closure = registered_dependencies(spec, args.repo_root, args.extra_source,
                                          require_static=args.strict_dynamic)
        return {"spec_identity": spec.identity, **closure.to_dict(),
                "submitted": False, "execution_qualification": "NOT_EVALUATED"}, 0
    if args.command in {"build-resume", "prepare-resume"}:
        from .experiment_workflow_resume import build_workflow_resume, prepare_resumed_workflow
        options = dict(spec=spec, repo_root=args.repo_root, prepared=args.prepared,
                       package_dir=args.package, expected_package_identity=args.expected_package_identity,
                       receipt_path=args.receipt, output=args.output)
        resume = build_workflow_resume if args.command == "build-resume" else prepare_resumed_workflow
        result = resume(**options, **_resume_options(args))
        return result, _resume_code(args, result)
    if args.command == "prepare-family-training":
        from .experiment_workflow import prepare_family_training
        plan = _json(args.plan)
        if args.auto_dependencies:
            from .experiment_source_inventory import registered_source_files
            plan["source_files"] = registered_source_files(spec, plan.get("source_files", ()),
                repo_root=args.repo_root, auto_dependencies=True)
        result = prepare_family_training(spec, args.repo_root, plan, args.output)
        return result, 0 if result["status"] == "SOURCE_INPUTS_PREPARED" else 1
    if args.command == "build-terminal":
        require(args.locations is not None, "Explicit Spec terminal descriptor requires --locations")
        from .experiment_family_workflow import (RunContext, build_incomplete_terminal_descriptor,
                                                 incomplete_observations_from_execution)
        from .experiment_launch import publish_immutable_bytes
        contexts = {arm["arm_id"]: RunContext.from_launch(spec, args.receipt, args.package,
            expected_package_identity=args.expected_package_identity, arm_id=arm["arm_id"])
            for arm in spec.to_dict()["arms"]}
        observations = (_json(args.observations) if args.observations else
                        incomplete_observations_from_execution(spec, _json(args.execution_state)))
        descriptor = build_incomplete_terminal_descriptor(spec, contexts=contexts,
            observations=observations, locations=_json(args.locations))
        publish_immutable_bytes(args.output, descriptor.to_json().encode())
        return {"status": "DESCRIPTOR_BUILT", "descriptor": descriptor.to_dict(), "executed": False}, 0
    if args.command in {"prepare-workflow", "accept-workflow"}:
        from .experiment_workflow import prepare_workflow, accept_workflow
        if args.command == "prepare-workflow":
            result = prepare_workflow(spec, args.repo_root, _json(args.plan), args.output)
            return result, 0 if result["status"] == "PREPARED_FOR_PLATFORM" else 1
        result = accept_workflow(spec, args.repo_root, _json(args.outputs),
            receipt_path=args.receipt, package_dir=args.package,
            expected_package_identity=args.expected_package_identity,
            locations=_json(args.locations) if args.locations is not None else None, execute=args.execute,
            **({"execution_root": args.execution_root} if args.execution_root is not None else {}))
        return result, 0 if result["status"] in _SUCCESS else 1
    if args.command in {"check-acceptance", "inspect-output", "accept-terminal"}:
        from .experiment_family_workflow import (
            RunContext, check_acceptance_plan, inspect_output, close_verified_outputs,
            prepare_terminal_outputs,
        )
        if args.command == "check-acceptance":
            result = check_acceptance_plan(spec, args.repo_root, _json(args.plan))
            return result, 1 if result["status"] == "BLOCKED" else 0
        def context(arm_id):
            return RunContext.from_launch(spec, args.receipt, args.package,
                expected_package_identity=args.expected_package_identity, arm_id=arm_id)
        if args.command == "inspect-output":
            result = inspect_output(args.artifact_root, context=context(args.arm), expected=_json(args.expectations))
            return result, 1 if result["status"] == "BLOCKED" else 0
        outputs = prepare_terminal_outputs(spec, args.repo_root, _json(args.outputs),
            receipt_path=args.receipt, package_dir=args.package,
            expected_package_identity=args.expected_package_identity)
        descriptor_raw = _read(args.descriptor)
        descriptor = TerminalDescriptor.from_json(spec, descriptor_raw)
        require(descriptor_raw == descriptor.to_json(), "Expected canonical TerminalDescriptor JSON")
        result = close_verified_outputs(args.repo_root, spec, descriptor, outputs=outputs, execute=args.execute)
        return result, 0 if result["status"] in _SUCCESS else 1
    if args.command == "plan-prospective":
        return plan_prospective(spec, args.repo_root)
    if args.command == "prepare-release":
        return prepare_experiment_release(spec, args.repo_root, _read(args.workflow), args.output)
    if args.command == "check-preparation":
        return check_experiment_preparation(spec, args.repo_root, _read(args.workflow)), 0
    if args.command == "package":
        files = args.allowlist
        if args.auto_dependencies:
            from .experiment_source_inventory import registered_source_files
            files = registered_source_files(spec, repo_root=args.repo_root, auto_dependencies=True)
        return build_experiment_source_package(spec, args.repo_root, files, args.output), 0
    if args.command == "check-release":
        result = check_release_inputs(spec, args.package,
            expected_package_identity=args.expected_package_identity,
            recipe_files=_bindings(args.recipe_file), initial_states=_bindings(args.initial_state, True),
            required_modules=args.required_module, pickle_inputs=args.pickle_input,
            entry_script=args.entry_script, input_root=args.input_root,
            dataset_manifests=_bindings(args.dataset_manifest, True) if args.dataset_manifest else None)
        if args.output_report:
            _atomic(args.output_report, result)
        return result, 1 if result["errors"] else 0
    if args.command == "preflight":
        manifest = args.shard_root / "shard_manifest.json"
        _safe_local(manifest)
        result = run_experiment_preflight(
            spec, args.package, args.output,
            expected_package_identity=args.expected_package_identity,
            shard_manifest=manifest if manifest.exists() else None,
            shard_root=args.shard_root,
            expected_shard_manifest_sha256=args.expected_shard_manifest_sha256,
            mode=args.mode,
        )
        return result, 0 if result["status"] in {
            "LOADER_VERIFIED_ONLY", "MODEL_SMOKE_VERIFIED_ONLY",
        } else 1
    if args.command == "launch-receipt":
        if args.response is None:
            result = build_launch_receipt(
                spec, args.package, expected_package_identity=args.expected_package_identity,
            )
        else:
            result = reconcile_platform_response(
                spec, args.package, _read(args.response),
                expected_package_identity=args.expected_package_identity,
            )
        write_launch_receipt(
            canonical_json(result), args.output_dir, spec, args.package,
            expected_package_identity=args.expected_package_identity,
        )
        return result, 1 if result["submission_state"] == "REJECTED" else 0
    raw = _read(args.descriptor)
    descriptor = TerminalDescriptor.from_json(spec, raw)
    require(raw == descriptor.to_json(), "Expected canonical TerminalDescriptor JSON bytes (no newline)")
    if args.execute:
        results = execute_terminal_descriptor(args.repo_root, spec, descriptor)
        results = [{key: value for key, value in row.items() if key != "candidate_policy_deltas"} for row in results]
        return {"executed": True, "results": results}, 0 if all(
            result.get("pipeline_status") == "COMPLETE" for result in results
        ) else 1
    return {"executed": False, "arms": translate_terminal_descriptor(
        args.repo_root, spec, descriptor,
    )}, 0

def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        # Keep any library diagnostics off the machine-readable output channel.
        with redirect_stdout(sys.stderr):
            result, code = _dispatch(args)
        if args.command in {"prepare-workflow", "prepare-family-training", "prepare-release"} and not args.verbose:
            from .experiment_input import compact_operation_report
            result = compact_operation_report(result, prepared=args.output)
        if (args.command in {"diagnose", "accept-workflow"} and args.run_id is not None
                and not args.verbose and ((args.command == "diagnose" and args.output is not None)
                                         or "diagnosis" in result or "strict_validation" in result
                                         or "strict_comparison" in result)):
            result = _acceptance_summary(result)
        if args.command == "catalog" and args.compact:
            print("\n".join(result["lines"]))
            return code
        print(canonical_json(result))
        return code
    except Exception as exc:
        print(canonical_json({"status": "ERROR", "error": {
            "type": type(exc).__name__, "message": str(exc),
        }}))
        return 2

def _acceptance_summary(result):
    """Keep ordinary stdout bounded; detailed evidence remains at its report pointer."""
    summary = {key: result[key] for key in ("status", "run_id", "attempt_id", "spec_identity",
        "executed", "closure_complete", "scientific_acceptance", "scientific_outcome", "replay_readiness", "blockers",
        "strict_mode", "physical_allocation_costs", "status_md") if key in result}
    if "results" in result:
        summary["closure"] = [{key: row[key] for key in
            ("trajectory_id", "trajectory", "pipeline_status", "finalization_status", "error") if key in row}
            for row in result["results"]]
    if "strict_validation" in result:
        strict = result["strict_validation"]
        summary["strict_validation"] = {key: strict[key] for key in
            ("status", "closure_ready", "blockers", "replay_readiness", "ready_for_desktop") if key in strict}
        summary["strict_validation"]["arms"] = {
            arm: {**{key: row[key] for key in ("comparison", "replay", "blockers") if key in row},
                "native_qualification": {key: row.get("native_qualification", {})[key]
                    for key in ("status", "blockers", "missing") if key in row.get("native_qualification", {})}}
            for arm, row in strict.get("arms", {}).items()}
    summary["arms"] = {arm: {key: row[key] for key in ("status", "blockers") if key in row}
                       for arm, row in result.get("arms", {}).items()}
    diagnostic = result.get("diagnosis") or result
    if "comparisons" in diagnostic:
        summary["diagnosis"] = {"status": diagnostic["status"], "reports": diagnostic.get("written_files", {}),
            "comparisons": {arm: {"status": pair["status"], "blockers": pair.get("blockers", []),
                "mean_delta_eV": pair.get("primary_comparison", {}).get("mean_delta_eV"),
                "signals": pair.get("signals", {})} for arm, pair in diagnostic["comparisons"].items()}}
    if "terminal_staging" in result:
        staging = result["terminal_staging"]
        summary["terminal_staging"] = {key: staging[key] for key in ("status", "paths", "blockers") if key in staging}
    if "strict_comparison" in result:
        comparison = result["strict_comparison"]
        summary["strict_comparison"] = {key: comparison[key] for key in
            ("status", "blockers", "directory", "locations", "reference_bundle_ref", "qualification_mode")
            if key in comparison}
        if comparison.get("status") == "BLOCKED":
            summary["strict_comparison"]["arms"] = {arm: {key: row[key] for key in
                ("required_evidence", "blockers") if key in row}
                for arm, row in comparison.get("arms", {}).items()}
    return summary

def fold_job_state(arms: dict[str, dict | str]) -> str:
    """Fold per-arm states into one job state: UNKNOWN > RUNNING > PAUSED > TERMINAL."""
    states = [v.get("state") if isinstance(v, dict) else v for v in arms.values()]
    if not states or "UNKNOWN" in states:
        return "UNKNOWN"
    for target in ("RUNNING", "PAUSED"):
        if target in states:
            return target
    return "TERMINAL" if all(s in {"COMPLETE", "FAILED"} for s in states) else "UNKNOWN"

def _local_gpu_preflight(probe=None, device_count: int = 1) -> tuple[bool, dict]:
    import subprocess
    need = max(1, int(device_count))
    try:
        if probe is not None:
            raw = probe()
            readings = [raw] if (isinstance(raw, tuple) and len(raw) == 2 and not isinstance(raw[0], (tuple, list))) else list(raw)
        else:
            proc = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, encoding="utf-8", errors="strict", check=False, timeout=10)
            if proc.returncode != 0 or not proc.stdout.strip():
                return False, {"available": False, "error": f"nvidia_smi_rc_{proc.returncode}"}
            readings = [tuple(float(p.strip()) for p in ln.split(",")) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        require(not any((len(r) != 2 for r in readings)), "malformed_gpu_row")
        checked = [(float(u), float(m)) for u, m in readings[:need]]
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired, ValueError, TypeError) as exc:
        return False, {"available": False, "error": type(exc).__name__}
    if len(checked) < need:
        return False, {"available": True, "devices": len(readings), "required": need}
    ok = all(util < 50.0 and free_mib >= 4608.0 for util, free_mib in checked)
    return ok, {"available": True, "util_pct": checked[0][0], "free_mib": checked[0][1], "devices": len(readings)}

def _cmd_whoami(repo_root: Path, profile: Path) -> tuple[dict, int]:
    import ctypes, shutil
    from .local_storage import TIER1_LOW_DISK_WARN_GB
    free = {d: round(shutil.disk_usage(d + ":/").free / (1 << 30), 2) for d in ("C", "D", "G") if Path(d + ":/").exists()}
    g_fs = None
    if sys.platform == "win32" and Path("G:\\").exists():
        buf = ctypes.create_unicode_buffer(64)
        g_fs = buf.value if ctypes.windll.kernel32.GetVolumeInformationW("G:\\", None, 0, None, None, None, buf, 64) else None
    _, gpu = _local_gpu_preflight()
    adapters = sorted(n for n in _reg.all_platforms(repo_root) if _adapter_path(repo_root, n, False) is not None)
    low = free.get("D", TIER1_LOW_DISK_WARN_GB) < TIER1_LOW_DISK_WARN_GB
    return {"ok": not low, "state": "LOW_DISK" if low else "OK", "next": "reclaim_storage" if low else "",
            "profile": str(profile) if profile.is_file() else None, "free_gb": free, "g_fs": g_fs,
            "gpu": gpu, "g7_watermark_gb": 60.0, "low_disk_threshold_gb": TIER1_LOW_DISK_WARN_GB, "adapters": adapters}, (1 if low else 0)


def _exp_rel(experiment: str) -> str:
    from .common.spec import _repo_path
    exp_rel = experiment.replace("\\", "/").rstrip("/")
    _repo_path(exp_rel, "experiment", output=True)
    if len(exp_rel.split("/")) != 2: raise ValueError("experiment: expected exact relative path experiments/<q>")
    return exp_rel


def _hand_queued_spec(repo: Path, exp_rel: str) -> dict | None:
    """A scheduler-queued experiment has no experiment.json: decision.md plus RML records (rml*/trajectory.json, finalized or not; rml_closure/terminal.json). A pair experiment is also this layout: pair.json, no experiment.json."""
    exp = repo / exp_rel
    if (exp / "experiment.json").exists() or not (exp / "decision.md").is_file(): return None
    ids = []
    for path in (exp / "rml_closure/terminal.json", *sorted(exp.glob("rml*/rml_finalized/trajectory.json"), reverse=True), *sorted(exp.glob("rml*/trajectory.json"), reverse=True)):
        try: tid = json.loads(path.read_text(encoding="utf-8")).get("trajectory_id")
        except (OSError, ValueError, AttributeError): continue
        if isinstance(tid, str) and tid not in ids: ids.append(tid)
    return {"trajectory_id": ids[0], "trajectory_ids": ids, "arms": [], "hand_queued": True} if ids else None


def _adapter_path(repo_root: Path, name: str, required: bool = True) -> Path | None:
    found = next((a for r in (repo_root, Path(__file__).resolve().parents[2]) if (a := r / "platforms" / name / "adapter.py").is_file()), None)
    if found or not required: return found
    raise ValueError(f"No adapter found for platform {name!r}")


def _load_validated_spec(repo_root: Path, experiment: str) -> tuple[dict, str, Path]:
    from .common.spec import _identifier
    from .experiment_spec import ExperimentSpec
    if not repo_root.is_dir(): raise ValueError(f"invalid --repo-root: {repo_root} is not an existing directory")
    exp_rel = _exp_rel(experiment)
    exp_root = (repo_root / "experiments").resolve()
    exp_dir = repo_root / exp_rel
    _safe_local(exp_dir)
    if not exp_dir.resolve().is_relative_to(exp_root): raise ValueError("experiment: path escapes experiments/")
    spec_path = exp_dir / "experiment.json"
    if not spec_path.is_file() and (own := next((n for n, d in _reg.all_platforms(repo_root).items() if any((exp_dir / f).is_file() for f in d.get("layout_files", ()))), None)): return {"name": own}, exp_rel, _adapter_path(repo_root, own)
    if not spec_path.is_file():
        raise ValueError(f"{exp_rel} has no experiment.json: " + ("legacy-layout archived evidence, read-only (not submittable; start a modular experiment, see LIFECYCLE_MAP.md)" if exp_dir.is_dir() else "experiment directory not found"))
    _safe_local(spec_path)
    text = spec_path.read_text(encoding="utf-8")
    raw = json.loads(text)
    if isinstance(raw, dict) and "schema_version" not in raw and "contract" not in raw and isinstance(raw.get("format"), str) and isinstance(raw.get("profile"), dict) and isinstance(raw.get("arms"), list) and raw["arms"]:
        pname = raw["profile"].get("platform"); _identifier(pname, "profile.platform")
        for arm in raw["arms"]:
            require(isinstance(arm, dict), "arms: expected object entries")
            _identifier(arm.get("arm_id"), "arm.arm_id")
        plat_info = {"name": pname, "accelerator": str(raw["profile"].get("hardware", "")), "device_count": 1}
    else:
        spec = ExperimentSpec.from_json(text).to_dict()
        if "contract" in spec:
            for aid, cfg in spec["contract"]["arms"].items():
                for key in ("entry", "config"):
                    if not cfg[key].startswith(exp_rel + "/"):
                        raise ValueError(f"contract.arms.{aid}.{key}: must live under {exp_rel}/")
        plat_info = spec["platform"]
    return plat_info, exp_rel, _adapter_path(repo_root, plat_info["name"])


def _run_adapter(adapter: Path, verb: str, repo_root: Path, exp_rel: str, extra: list[str]) -> tuple[dict, int]:
    import os, subprocess
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(adapter), verb, "--experiment", exp_rel, "--repo-root", str(repo_root), *extra],
                          capture_output=True, env=env, check=False)
    try:
        stdout = proc.stdout.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Adapter {adapter.parent.name} emitted non-UTF-8 stdout") from exc
    lines = stdout.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise RuntimeError(f"Adapter {adapter.parent.name} emitted {len(lines)} stdout lines (rc={proc.returncode})")
    data = json.loads(lines[0])
    if (not isinstance(data, dict) or not isinstance(data.get("ok"), bool)
            or not isinstance(data.get("state"), str) or not isinstance(data.get("next"), str)
            or ((proc.returncode == 0) is not data["ok"])):
        raise RuntimeError(f"Adapter {adapter.parent.name} violated response contract")
    return data, proc.returncode


def _terminal_reason(repo_root: Path, exp_rel: str, adapter: Path) -> str | None:
    try: spec = json.loads((repo_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    except (ValueError, OSError): return None
    try: arms = _run_adapter(adapter, "status", repo_root, exp_rel, [])[0].get("arms")
    except (RuntimeError, ValueError, OSError): arms = None
    want = [a["arm_id"] for a in spec.get("arms", []) if isinstance(a, dict) and a.get("arm_id")]
    if isinstance(arms, dict) and arms and (not want or set(want) <= set(arms)) and all((arms[k].get("state") if isinstance(arms[k], dict) else arms[k]) == "COMPLETE" for k in (want or arms)): return "every arm is COMPLETE"
    return "RML already finalized this experiment" if any(_rml_is_finalized(repo_root, exp_rel, spec, v) for v in _VERDICT_OUTCOMES) else None


def _cmd_submit(args) -> tuple[dict, int]:
    import shutil
    from .local_storage import TIER1_LOW_DISK_WARN_GB
    if args.dry_run and args.execute: raise ValueError("--dry-run and --execute are exclusive")
    plat, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    if reason := _terminal_reason(args.repo_root, exp_rel, adapter): return {"ok": False, "state": "TERMINAL", "reason": reason, "next": "none: experiment is finished; use status or retrieve, or open a new experiments/<q> to rerun"}, 1
    local = args.execute and _reg.flag(plat["name"], "local_gpu", args.repo_root)  # only a local job writes to this machine's disk or card
    if local and Path("D:/").exists() and shutil.disk_usage("D:/").free / (1 << 30) < TIER1_LOW_DISK_WARN_GB:
        return {"ok": False, "state": "BLOCKED", "reason": "low_disk", "next": "reclaim_storage"}, 1
    if local and str(plat.get("accelerator", "")).lower() != "cpu":
        ok_gpu, gpu = _local_gpu_preflight(device_count=int(plat.get("device_count", 1)))
        if not ok_gpu and "util_pct" not in gpu:  # a busy card is not a refusal: the local scheduler queues the job until it is free
            return {"ok": False, "state": "BLOCKED", "reason": "too_few_gpus" if gpu.get("available") else "gpu_probe_failed", "gpu": gpu, "next": ""}, 1
    return _run_adapter(adapter, "submit", args.repo_root, exp_rel, (["--execute"] if args.execute else []) + (["--allow-idle-gpu"] if args.allow_idle_gpu else []) + (["--resume"] if args.resume else []) + (["--cpu-test"] if args.cpu_test else []))


def _cmd_status(args) -> tuple[dict, int]:
    _, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    extra = (["--remote"] if args.remote else []) + (["--retrieved-root", str(args.retrieved_root)] if args.retrieved_root else [])
    data, code = _run_adapter(adapter, "status", args.repo_root, exp_rel, extra)
    if isinstance(data.get("arms"), dict): data["state"] = fold_job_state(data["arms"])
    return data, code


def _rml_env(repo_root: Path, **extra: str) -> dict:
    import os
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **extra}
    if (repo_root / "src").is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_root / "src"), env.get("PYTHONPATH")]))
    return env


def _rml_baseline_lines(repo_root: Path) -> list[str]:
    import subprocess
    proc = subprocess.run([sys.executable, "-m", "molgap.research_memory", "--repo-root", str(repo_root), "lookup", "--compact"],
                          capture_output=True, env=_rml_env(repo_root), check=False)
    if proc.returncode != 0:
        return []
    return [ln for ln in proc.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()][:5]


def _refuse_protected(path: Path) -> Path:
    """Name check (lexical and resolved) before any read; also rejects links and traversal."""
    from .research_memory.roles import PROTECTED_ROLES
    path = Path(path).absolute()
    _safe_local(path)
    prefixes = (*PROTECTED_ROLES, "tail_holdout", "official_valid")
    if any(part.lower().startswith(prefixes) for candidate in (path, path.resolve()) for part in candidate.parts):
        raise ValueError(f"Refusing protected-role path: {path}")
    return path


def build_evidence_pack(repo_root: Path, exp_rel: str, retrieved_root: Path, spec: dict) -> dict:
    """Read-only summary of retrieved arms; every pointer stays inside retrieved_root and is name-checked first."""
    import os
    from .research_memory import saved_analysis
    from .research_memory.paths import file_digest
    checked, root = 0, _refuse_protected(retrieved_root).resolve()

    def guarded(path: Path) -> Path:
        nonlocal checked
        checked += 1
        path = _refuse_protected(path)
        require(path.resolve().is_relative_to(root), f"Refusing path outside the retrieved root: {path}")
        return path

    def record(path: Path):
        path = guarded(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    contract_arms = (spec.get("contract") or {}).get("arms") or {}
    spec_arms = [a for a in spec.get("arms", []) if isinstance(a, dict) and isinstance(a.get("arm_id"), str)]
    arms, predictions, missing = {}, {}, []
    for entry in spec_arms:
        aid = entry["arm_id"]
        row = arms[aid] = {"state": "UNKNOWN", "reason": None, "wall_seconds": None, "saved_pred_mae_meV": None,
                           "log_best_dev_mae": None, "curve": None, "final_weight": None}
        arm_dir = next((d for d in (guarded(root / aid), guarded(root / "experiment" / aid)) if d.is_dir()), None)
        if arm_dir is None:
            if len(spec_arms) != 1: missing.append(aid); continue
            arm_dir = root
        outputs = {"predictions": "development_predictions.pt", "metrics": "train_log.jsonl",
                   "final_weight": "selected_model.pt", **(contract_arms.get(aid, {}).get("outputs") or {})}
        events = []
        for name in ("completion.json", "output_manifest.json", "completion_manifest.json"):
            if (rec := record(arm_dir / name)) is not None:
                st_raw = str(rec.get("status") or ((rec.get("progress") or {}).get("status") if isinstance(rec.get("progress"), dict) else "") or "").upper()
                st = "COMPLETE" if st_raw in {"COMPLETE", "COMPLETED", "OK"} else ("FAILED" if st_raw in {"FAILED", "ERROR"} else None)
                wall = rec.get("wall_seconds")
                if wall is None and isinstance(rec.get("costs"), list):
                    wall = next((c.get("value") for c in rec["costs"] if isinstance(c, dict) and c.get("metric") == "wall_seconds"), None)
                if st: events.append(((arm_dir / name).stat().st_mtime, 2, st, None, wall))
        for name in ("pause_receipt.json", "PAUSED.json"):
            if (rec := record(arm_dir / name)) is not None:
                events.append(((arm_dir / name).stat().st_mtime, 1, "PAUSED", rec.get("reason"), None))
        if events:
            _, _, row["state"], row["reason"], row["wall_seconds"] = max(events, key=lambda item: (item[0], item[1]))
        log = guarded(arm_dir / outputs["metrics"])
        if log.is_file():
            row["curve"] = {"path": str(log), "digest": file_digest(log)}
            try:
                from .training_logging import _log_summary
                best = {k: v["min"] for k, v in _log_summary(log)["best"].items() if k.startswith(("dev_", "val_", "development_", "best_development_")) and "mae" in k.lower() and "train" not in k.lower()}
                if best: key = min(best, key=best.get); row["log_best_dev_mae"] = {"key": key, "value": best[key], "unit": "eV" if key.endswith("_eV") else "as_logged"}
            except (ValueError, KeyError, OSError): pass
        if row["log_best_dev_mae"] is None and aid not in contract_arms and (ct := record(arm_dir / "canonical_trace.json")) is not None:
            if row["curve"] is None: row["curve"] = {"path": str(arm_dir / "canonical_trace.json"), "digest": file_digest(arm_dir / "canonical_trace.json")}
            obs = ct.get("observations") if isinstance(ct.get("observations"), list) else []
            sem = ct.get("metric_semantics") if isinstance(ct.get("metric_semantics"), dict) else {}
            for k in ("ema_dev_metric", "live_dev_metric"):
                vals = [float(o[k]) for o in obs if isinstance(o, dict) and isinstance(o.get(k), (int, float))]
                if vals:
                    ent = sem.get(k) if isinstance(sem.get(k), dict) else {}
                    row["log_best_dev_mae"] = {"key": k, "value": min(vals), "unit": str(ent.get("unit") or "as_logged")}; break
        if (weight := guarded(arm_dir / outputs["final_weight"])).is_file():
            row["final_weight"] = {"path": str(weight), "digest": file_digest(weight)}
        if (pred := guarded(arm_dir / outputs["predictions"])).is_file(): predictions[aid] = pred
    ids = [a["arm_id"] for a in spec_arms]
    refs, cands = [a["arm_id"] for a in spec_arms if a.get("scientific_role") == "reference"], [a["arm_id"] for a in spec_arms if a.get("scientific_role") == "candidate"]
    if not refs or not cands: refs, cands = ids[:1], ids[1:2]
    pairs, pairs_out, note = [(c, refs[0]) for c in cands if c in predictions and refs[0] in predictions], None, None
    if missing: note = "arm directories missing under the retrieved root: " + ",".join(missing)
    elif len({os.path.normcase(str(p.resolve())) for p in predictions.values()}) != len(predictions): note = "arm prediction paths collide on this filesystem"
    elif len(predictions) < 2 or not pairs: note = "fewer than two arms with readable predictions or no reference/candidate pair"
    else:
        try:
            result = saved_analysis.run("summary", predictions, role_id="internal_development", pairs=pairs)["results"]
            pairs_out = result["pairs"]
            for aid, mae in result["singles_meV"].items(): arms[aid]["saved_pred_mae_meV"] = mae
        except Exception as exc: note = f"{type(exc).__name__}: {exc}"
    for aid, pred in [(a, p) for a, p in predictions.items() if arms[a]["saved_pred_mae_meV"] is None]:  # not scored above
        try:
            import torch
            raw_p = torch.load(pred, map_location="cpu", weights_only=True)
            diff = raw_p["prediction_eV"].reshape(-1).double() - raw_p["target_eV"].reshape(-1).double()
            if torch.isfinite(diff).all() and len(diff) == len(raw_p["source_idx"].reshape(-1)): arms[aid]["saved_pred_mae_meV"] = float(diff.abs().mean().item() * 1000.0)
        except Exception: pass
    return {"pack": 1, "experiment": exp_rel, "retrieved_root": str(root), "arms": arms,
            "pairs": pairs_out, "pairs_note": note,
            "rml_baselines": [{"line": ln, "comparable": "unchecked"} for ln in _rml_baseline_lines(Path(repo_root))],
            "protected_paths_checked": checked}


def _cmd_retrieve(args) -> tuple[dict, int]:
    import shutil
    from .local_storage import TIER1_LOW_DISK_WARN_GB
    from .experiment_launch import publish_immutable_bytes
    from .research_memory.paths import repo_local_path
    _, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    destination = _refuse_protected(args.destination)
    if args.execute:
        volume = destination.resolve()
        while not volume.exists():
            volume = volume.parent
        if shutil.disk_usage(volume).free / (1 << 30) < TIER1_LOW_DISK_WARN_GB:
            return {"ok": False, "state": "BLOCKED", "reason": "low_disk", "next": "reclaim_storage"}, 1
    data, code = _run_adapter(adapter, "retrieve", args.repo_root, exp_rel,
                              ["--destination", str(destination), *(["--execute"] if args.execute else [])])
    if not args.execute or not data["ok"] or data["state"] != "RETRIEVED":
        return data, code
    if not Path(str(data.get("root"))).resolve().is_relative_to(destination.resolve()):
        return {"ok": False, "state": "BLOCKED", "reason": "root_outside_destination", "next": ""}, 1
    if not (args.repo_root / exp_rel / "experiment.json").is_file():  # a spec-only experiment: the run's own completion file says whether it finished
        done = next(iter(Path(data["root"]).glob("*/completion.json")), None)
        status = str((json.loads(done.read_text(encoding="utf-8")) if done else {}).get("status", "")).upper()
        pack = {"experiment": exp_rel, "root": str(data["root"]), "arms": {a: {"state": "COMPLETE" if status in {"COMPLETE", "COMPLETED"} else "PAUSED", **row} for a, row in data["arms"].items()}}
    else:
        spec = json.loads((args.repo_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
        pack = build_evidence_pack(args.repo_root, exp_rel, Path(data["root"]), spec)
    pending = sorted(a for a, row in pack["arms"].items() if row["state"] not in {"COMPLETE", "FAILED"})
    # Only a terminal run may lock the canonical pack; a paused snapshot stays replaceable.
    name = "evidence_pack_paused.json" if pending else "evidence_pack.json"
    target = Path(data["root"]) / name  # beside the retrieved files, so the git tree stays clean
    if pending:
        _atomic(target, pack)
    else:
        publish_immutable_bytes(target, canonical_json(pack).encode("utf-8"))
    return {"ok": True, "state": "RETRIEVED", "root": data["root"], "arms": data["arms"],
            "evidence_pack": str(target),
            "next": (f"arms not terminal ({','.join(pending)}): resume or wait, then rerun retrieve --execute" if pending else
                     "review evidence_pack.json and give verdict KEEP or STOP")}, 0


def _git(repo: Path, *args: str, input: str | None = None):
    import subprocess
    # Replace refs would make ancestry, diffs and the pushed objects disagree.
    return subprocess.run(["git", "-C", str(repo), *args], input=input, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}, check=False)


def _gitx(repo: Path, *args: str) -> str:
    proc = _git(repo, *args)
    if proc.returncode: raise RuntimeError(f"git {' '.join(args[:3])} failed: {proc.stderr.strip()[-200:]}")
    return proc.stdout


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    code = _git(repo, "merge-base", "--is-ancestor", ancestor, descendant).returncode
    if code > 1: raise RuntimeError(f"git merge-base --is-ancestor {ancestor} {descendant} failed")
    return code == 0


def _git_path(repo: Path, name: str) -> Path:
    path = Path(_gitx(repo, "rev-parse", "--git-path", name).strip())
    return path if path.is_absolute() else repo / path


def _stop(state: str, next_: str, **extra) -> tuple[dict, int]:
    return {"ok": False, "state": state, "next": next_, **extra}, 1


def _is_safe(path: Path) -> bool:
    try: _safe_local(path); return True
    except ValueError: return False


def _confined_file(root: Path, rel: str) -> Path | None:
    p, path = Path(rel), root / Path(rel)
    if p.anchor or ".." in p.parts or not _is_safe(path): return None
    return path if path.is_file() and path.resolve().is_relative_to(root.resolve()) else None


def _disposable(path: Path) -> bool:
    import tempfile
    resolved, temp = path.resolve(), Path(tempfile.gettempdir()).resolve()
    low = [p.lower() for p in resolved.parts]
    if any((a, b) in {("source-packages", "runtime-cache"), (".cache", "codex-runtimes")} for a, b in zip(low, low[1:])): return True
    own = resolved.parts[len(temp.parts) if resolved.is_relative_to(temp) else 1:]
    return any(p.lower().startswith(_EPHEMERAL_PREFIXES) or p.lower().endswith(_EPHEMERAL_SUFFIXES) for p in own)


def _mentions_state(root: Path, keys) -> bool:
    try: text = (root / "CURRENT_STATE.md").read_text(encoding="utf-8", errors="replace")
    except OSError: return False
    return any(k and re.search(rf"(?<![A-Za-z0-9_-]){re.escape(k)}(?![A-Za-z0-9_-])", text) for k in keys)


def _is_exp_ref(ref, exp_rel: str) -> bool:
    p = Path(ref.replace("\\", "/")) if isinstance(ref, str) and ref else None
    return bool(p and not p.anchor and ".." not in p.parts and p.as_posix().startswith(exp_rel + "/"))


def _rml_is_finalized(repo_root: Path, exp_rel: str, spec: dict, verdict: str) -> bool:
    """Step 1 postcondition: an indexed finalized record names this experiment and agrees with the verdict."""
    index = repo_root / "research_memory/derived/trajectory_index.json"
    if not index.exists():
        return False
    try:
        rows = json.loads(index.read_text(encoding="utf-8"))["trajectories"]
        require(isinstance(rows, list) and all((isinstance(r, dict) for r in rows)), "trajectories")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("malformed research_memory/derived/trajectory_index.json") from exc
    tid, root, found = spec.get("trajectory_id"), repo_root.resolve(), []
    for row in rows:
        rec = str(row.get("record_path", "")).replace("\\", "/")
        p = Path(rec)
        if not rec or p.anchor or ".." in p.parts or "rml_finalized" not in p.parts or not _is_safe(repo_root / p): continue
        try: data = json.loads((repo_root / p).read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if not isinstance(data, dict) or not (repo_root / p).resolve().is_relative_to(root): continue
        rec_tid, decision = data.get("trajectory_id"), data.get("decision") if isinstance(data.get("decision"), dict) else {}
        if not isinstance(rec_tid, str) or not rec_tid or row.get("trajectory_id") not in (None, rec_tid) or (tid and tid != rec_tid): continue
        ref, outcome, row_out = decision.get("decision_ref") or data.get("decision_ref"), decision.get("outcome"), row.get("outcome")
        ref_ok = _is_exp_ref(ref, exp_rel) if ref is not None else bool(rec.startswith(exp_rel + "/") and tid and rec_tid == tid)
        if ref_ok and isinstance(outcome, str) and (row_out is None or row_out == outcome): found.append(outcome)
    specific = [o for o in found if o != "CLOSED"]
    return any(o in _VERDICT_OUTCOMES[verdict] for o in (specific or found))


def _verified_a2_allow_dirty_paths(repo_root: Path, baseline_receipt: Path) -> list[str]:
    """Receipt paths whose live file still matches the recorded digest; edited files are not excused."""
    from .research_memory.paths import file_digest
    try: data = json.loads(Path(baseline_receipt).read_text(encoding="utf-8"))
    except (OSError, ValueError): return []
    recorded, root, kept = (data.get("a2_dirty_paths") if isinstance(data, dict) else None), repo_root.resolve(), []
    for rel, meta in (recorded.items() if isinstance(recorded, dict) else ()):
        path = root / rel if isinstance(rel, str) and not Path(rel).anchor and ".." not in Path(rel).parts else None
        if (path and isinstance(meta, dict) and _is_safe(path) and path.is_file() and path.resolve().is_relative_to(root)
                and file_digest(path) == meta.get("sha256")):
            kept.append(path.resolve().relative_to(root).as_posix())
    return kept


def _raw_entries(text: str) -> list[tuple[str, str, str, str]]:
    tokens, rows = text.split("\0")[:-1], []
    require((not text or text.endswith("\x00")) and (not len(tokens) % 2), "truncated diff output")
    for meta, path in zip(tokens[::2], tokens[1::2]):
        n, fields = len(meta) - len(meta.lstrip(":")), meta.lstrip(":").split()
        require(n and len(fields) == 2 * n + 3 and path, f"unreadable diff record {meta!r}")
        rows.append((fields[-1], fields[n], fields[2 * n + 1], path))
    return rows


def validate_push_allowlist(repo_root: Path, exp_rel: str, target_branch: str, remote: str = "origin",
                            max_bytes: int | None = None, *, base_ref: str | None = None, head_ref: str = "HEAD",
                            endpoint_end: str | None = None) -> list[str]:
    """Violations in the endpoint diff and in every outgoing commit; anything unreadable fails closed."""
    base = base_ref or f"{remote}/{target_branch}"
    span, raw = f"{base}..{head_ref}", ("-z", "--raw", "--no-renames", "--no-abbrev")

    def run(*args):
        proc = _git(repo_root, *args)
        if proc.returncode:
            raise ValueError(f"cannot diff {span}: {proc.stderr.strip()}")
        return proc.stdout
    try:
        entries = _raw_entries(run("diff", *raw, base, endpoint_end or head_ref))
        for flag, extra in (("--no-merges", ("--root",)), ("--merges", ("-c",))):
            for oid in run("rev-list", flag, span).split():
                entries += _raw_entries(run("diff-tree", "-r", *extra, "--no-commit-id", *raw, oid))
    except ValueError as exc:
        return [str(exc) if str(exc).startswith("cannot diff") else f"cannot diff {span}: {exc}"]
    violations, objects = [], {}
    for status, mode, oid, path in entries:
        if path not in ("CURRENT_STATE.md", _INDEX) and not path.startswith((f"{exp_rel}/", "research_memory/")):
            violations.append(f"outside allowlist: {path}")
        if path.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES):
            violations.append(f"forbidden suffix: {path}")
        if mode == "160000":
            violations.append(f"submodule: {path}")
        elif not status.startswith("D") and oid.strip("0"):
            objects.setdefault(oid, path)
    if objects:
        proc = _git(repo_root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)", input="".join(f"{o}\n" for o in objects))
        lines = proc.stdout.splitlines()
        if proc.returncode or len(lines) != len(objects):
            return [f"cannot diff {span}: object inspection failed"]
        for (oid, path), line in zip(objects.items(), lines):
            kind = line.split()
            limit = (32 * 1024 * 1024 if path == "research_memory/derived/replay_pool.json" else 2 * 1024 * 1024) if max_bytes is None else max_bytes
            if len(kind) != 3 or kind[0] != oid or kind[1] != "blob" or not kind[2].isdigit():
                violations.append(f"unreadable object: {path}")
            elif int(kind[2]) > limit:
                violations.append(f"over {limit} bytes: {path}")
    return list(dict.fromkeys(violations))


def _rml_inputs_blocker(args, exp_rel: str, spec: dict, verdict: str) -> str | None:
    name, loaded = exp_rel.split("/")[1], []
    for path in (args.trajectory, args.terminal):
        try: data = json.loads(path.read_text(encoding="utf-8")) if path and _is_safe(path) else None
        except (OSError, ValueError): data = None
        if not isinstance(data, dict): return "RML is not finalized: pass --trajectory and --terminal (existing JSON object files) for terminal-pipeline"
        loaded.append(data)
    traj, term = loaded
    sub = lambda d: d["decision"] if isinstance(d.get("decision"), dict) else {}
    refs = lambda d: [r for r in (d.get("decision_ref"), sub(d).get("decision_ref")) if r is not None]
    outcomes = lambda d: [o for o in (d.get("outcome"), d.get("v5_outcome"), sub(d).get("outcome")) if o is not None]
    tid = traj.get("trajectory_id")
    if not isinstance(tid, str) or not tid or term.get("trajectory_id") != tid or (spec.get("trajectory_id") and spec["trajectory_id"] != tid):
        return "--trajectory and --terminal must carry the same non-empty trajectory_id (the spec's, when it has one)"
    if not (any(_is_exp_ref(r, exp_rel) for r in refs(traj)) or traj.get("experiment_id") == name) or any(
            not _is_exp_ref(r, exp_rel) for d in loaded for r in refs(d)) or term.get("experiment_id", name) != name:
        return f"the terminal inputs do not belong to {exp_rel}"
    allowed = _VERDICT_OUTCOMES[verdict]
    if any(not isinstance(o, str) for d in loaded for o in outcomes(d)) or not any(o in allowed for o in outcomes(term)) or any(
            o != "ACTIVE" and o not in allowed for o in outcomes(traj)):
        return f"the terminal inputs declare an outcome that does not fit verdict {verdict}"
    return None


def _arms_and_weights(args, exp_rel: str, adapter: Path, spec: dict, root: Path):
    from .common.spec import DEFAULT_CONTRACT_OUTPUTS, FINAL_WEIGHT_EXTS, FINAL_WEIGHT_TOKENS
    if spec.get("hand_queued"):  # no arms or adapter: the scheduler kept the weights; a retrieved pair run says per arm whether the kernel paused
        paused = [a for a, v in _pair_status(args.retrieved_root).items() if isinstance(v, dict) and v.get("paused") and not v.get("complete")]
        return _stop("BLOCKED", "a pair arm is paused: resume it (pair.py push), retrieve again, then rerun close", arms=paused) if paused else None
    raw = spec.get("arms")
    ids = [a.get("arm_id") if isinstance(a, dict) else None for a in raw] if isinstance(raw, list) else []
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        return _stop("BLOCKED", "experiment.json arms must be a non-empty list of unique arm_id strings")
    status, code = _run_adapter(adapter, "status", root, exp_rel, ["--retrieved-root", str(args.retrieved_root)] if args.retrieved_root else [])
    if code != 0 or status.get("ok") is not True: return _stop("BLOCKED", "adapter status failed; resolve status before close", detail=status)
    reported = dict(status.get("arms") if isinstance(status.get("arms"), dict) else {})
    missing_m = lambda i: isinstance(reported.get(i), dict) and reported[i].get("state") == "UNKNOWN" and reported[i].get("marker") is None
    if args.retrieved_root and any(missing_m(i) for i in ids):
        fb, fb_code = _run_adapter(adapter, "status", root, exp_rel, [])
        if fb_code == 0 and fb.get("ok") is True and isinstance(fb.get("arms"), dict):
            for i in ids:
                if missing_m(i) and i in fb["arms"]: reported[i] = fb["arms"][i]
    states = {a: (s.get("state") if isinstance(s, dict) else s) for a, s in ((i, reported.get(i, "UNKNOWN")) for i in ids)}
    if fold_job_state(states) != "TERMINAL": return _stop("BLOCKED", "every arm must be COMPLETE or FAILED: resume or wait, then rerun close", arms=states)
    contract, unprotected, unexplained = (spec.get("contract") or {}).get("arms") or {}, [], []
    for aid in ids:
        base = args.retrieved_root or (root / exp_rel)
        out = next((d for d in (base / aid, base / "experiment" / aid) if _is_safe(d) and d.is_dir()), base if (args.retrieved_root and len(ids) == 1) else base / aid)
        declared = {**DEFAULT_CONTRACT_OUTPUTS, **(contract.get(aid, {}).get("outputs") or {})}
        folders = [out, *sorted(d for d in out.iterdir() if d.is_dir() and _is_safe(d))] if _is_safe(out) and out.is_dir() else []  # a staged arm keeps its files one folder down
        weight = next(filter(None, (_confined_file(f, declared["final_weight"]) for f in folders)), None)
        named = any(any(t in n for t in FINAL_WEIGHT_TOKENS) and n.endswith(FINAL_WEIGHT_EXTS) and "prediction" not in n and "oof" not in n
                    for f in folders for n in (p.name.lower() for p in f.iterdir() if p.is_file() and not p.is_symlink()))
        record = spec.get("cpu_test") is True and any(_confined_file(f, "completion.json") for f in folders)  # a route test's 8 weights are not worth keeping: its completion.json digest is the record
        if not folders or not record and (_disposable(weight.parent if weight else out) or not (weight if aid in contract else named)): unprotected.append(aid)
        if states[aid] == "FAILED" and not any(_confined_file(f, n) for f in folders for n in ("completion.json", declared["metrics"])): unexplained.append(aid)
    if unprotected: return _stop("BLOCKED", "retrieve the final weight (selected_model/best_model/ema) outside cleanup scopes before close: cleanup could delete the run's only weights; none was found for the arms listed (a cpu_test arm needs only its completion.json)", arms=unprotected)
    if unexplained: return _stop("BLOCKED", "FAILED arms need retrieved failure evidence (completion.json or the metrics log)", arms=unexplained)
    return None


def _close_preconditions(args, exp_rel: str, adapter: Path, spec: dict, spec_root: Path):
    blocked = _arms_and_weights(args, exp_rel, adapter, spec, spec_root)
    if blocked and "retrieve the final weight" in blocked[0]["next"] and _rml_is_finalized(args.repo_root, exp_rel, spec, args.verdict):
        blocked[0]["next"] = f"RML already finalized this experiment (not an open run); weights are absent here. Do not retrieve again; check the rest with close_experiment_gate.py --experiment {exp_rel} --verdict {args.verdict} --no-reclaim"
    if blocked: return blocked
    name = exp_rel.split("/")[1]
    if args.verdict == "KEEP" and not is_cpu_test(spec_root / exp_rel) and not _mentions_state(spec_root if (spec_root / "CURRENT_STATE.md").is_file() else args.repo_root, (name, spec.get("trajectory_id"))):  # a route test is not project state
        return _stop("BLOCKED", f"CURRENT_STATE.md must mention {name} or its trajectory id")
    blocker = None if _rml_is_finalized(args.repo_root, exp_rel, spec, args.verdict) else _rml_inputs_blocker(args, exp_rel, spec, args.verdict)
    return _stop("BLOCKED", blocker) if blocker else None


def _branch_worktree(repo: Path, branch: str | None) -> str | None:
    for block in _gitx(repo, "worktree", "list", "--porcelain", "-z").split("\0\0"):
        lines = [l for l in block.split("\0") if l]
        if branch and lines and f"branch refs/heads/{branch}" in lines:
            if Path(lines[0][len("worktree "):]).resolve() == repo.resolve(): raise RuntimeError("--branch is checked out in --repo-root itself")
            return lines[0][len("worktree "):]
    return None


def _status_entries(repo: Path, *paths: str) -> list[tuple[str, str]]:
    tokens, i, out = _gitx(repo, "status", "--porcelain", "-z", "--untracked-files=all", *(("--", *paths) if paths else ())).split("\0"), 0, []
    while i < len(tokens) and tokens[i]:
        xy, path = tokens[i][:2], tokens[i][3:]
        out.append((xy, path))
        if "R" in xy or "C" in xy: out.append((xy, tokens[i + 1]))
        i += 2 if "R" in xy or "C" in xy else 1
    return out


def _repo_guards_blocker(repo: Path, exp_rel: str, branch: str | None, allow_derived: bool):
    allowed = (f"{exp_rel}/", "research_memory/derived/") if allow_derived else (f"{exp_rel}/",)
    unrelated = [p for p in _gitx(repo, "diff", "--cached", "-z", "--name-only", "--no-renames").split("\0") if p and p not in ("CURRENT_STATE.md", _INDEX) and not p.startswith(allowed)]
    if unrelated: return _stop("BLOCKED", "unstage unrelated files before running close", staged=unrelated)
    rml_dirty = [p for _, p in _status_entries(repo, "research_memory") if not (allow_derived and p.startswith("research_memory/derived/"))]
    if rml_dirty: return _stop("BLOCKED", "clear unrelated uncommitted research_memory changes before running close", files=rml_dirty)
    wt = _branch_worktree(repo, branch)
    leftovers = [l for l in _gitx(Path(wt), "status", "--ignored", "--porcelain", "-z").split("\0") if l] if wt else []
    return _stop("BLOCKED", "inspect and clear files in worktree before retrying close", worktree=wt, files=leftovers) if leftovers else None


def _close_git_state(repo: Path, exp_rel: str, target: str, branch: str | None) -> dict:
    commit = _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()
    state = {"dirty": [p for _, p in _status_entries(repo, exp_rel, "research_memory/derived", "CURRENT_STATE.md", _INDEX)],
             "unmerged": bool(commit and not _is_ancestor(repo, commit, target)) or bool(branch and not _is_ancestor(repo, branch, target)),
             "worktree": _branch_worktree(repo, branch)}
    return {**state, "done": not any(state.values())}


def _quote(value) -> str:
    import shlex
    text = str(value)
    return shlex.quote(text) if sys.platform != "win32" else text if re.fullmatch(r"[A-Za-z0-9_@%+=:,./\\-]+", text) else "'" + text.replace("'", "''") + "'"


# W6: one command lists every experiment folder in experiments/README.md, so nobody edits the index by hand.
HEADING = "## Additional experiment records"
ENTRY_FILES = ("decision.md", "README.md", "protocol.md")


def _missing_index_entries(repo: Path) -> dict[str, str]:
    """Experiment folder -> entry file, for each folder the index does not name; folders with no entry file are skipped."""
    if not (repo / _INDEX).is_file(): return {}
    index = (repo / _INDEX).read_text(encoding="utf-8")
    found = {}
    for folder in sorted((repo / "experiments").iterdir()):
        entry = next((n for n in ENTRY_FILES if (folder / n).is_file()), None)
        if folder.is_dir() and not folder.name.startswith("_") and entry and not re.search(rf"(?<![\w/.-]){re.escape(folder.name)}/", index):
            found[folder.name] = entry
    return found


def _reindex(repo: Path, write: bool) -> list[str]:
    """Add the missing folders to the sorted bullet list under HEADING; return what was (or would be) added."""
    missing = _missing_index_entries(repo)
    if missing and write:
        path = repo / "experiments/README.md"
        lines = path.read_text(encoding="utf-8").split("\n")
        start = next(i for i, line in enumerate(lines) if line.strip() == HEADING) + 1
        while lines[start].strip() == "":
            start += 1
        end = start
        while end < len(lines) and lines[end].startswith("- ["):
            end += 1
        added = [f"- [{name}]({name}/{entry})" for name, entry in missing.items()]
        lines[start:end] = sorted({*lines[start:end], *added}, key=lambda line: line.split("](")[0])
        path.write_text("\n".join(lines), encoding="utf-8", newline="")
    return sorted(missing)


_INDEX = "experiments/README.md"  # the close commit may touch this one file beside the experiment, RML and state


def _decision_drift(repo: Path, exp_rel: str) -> list[str]:
    """W5: inputs a published record hashed (decision.md, protocol, closure) that changed since, or a missing preregistered record. LF/CRLF-safe."""
    from .research_memory.paths import verify_bound_artifact
    drift = []
    for fin in sorted((repo / exp_rel).glob("**/rml_finalized/finalization.json")):
        try: rec = json.loads(fin.read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        for rel, digest in sorted((rec.get("input_artifact_hashes") or {}).items()):
            try: verify_bound_artifact(repo, rel, digest)
            except ValueError: drift.append(rel)
        if rec.get("prospective_ref") and not (repo / rec["prospective_ref"]).is_file(): drift.append(rec["prospective_ref"])
    return sorted(set(drift))


def _path_references(repo: Path, victim: Path | None, exp_rel: str) -> list[str]:
    """U10: scripts and configs in every checkout (also untracked) that spell the absolute path of the worktree about to be removed."""
    if victim is None: return []
    spell = str(victim.resolve())
    needles = {spell, spell.replace("\\", "/"), spell.replace("\\", "\\\\")}
    skip = (f":(exclude){exp_rel}", ":(exclude)research_memory", ":(exclude,glob)**/evidence/**", ":(exclude,glob)**/rml*/**")
    found = []
    for line in _gitx(repo, "worktree", "list", "--porcelain").splitlines():
        if not line.startswith("worktree ") or Path(line[9:]).resolve() == victim.resolve(): continue
        out = _git(Path(line[9:]), "grep", "-l", "-I", "-F", "-i", "--untracked", *[x for n in sorted(needles) for x in ("-e", n)], "--", *skip)
        found += [f"{line[9:]}: {name}" for name in out.stdout.splitlines()]
    return found


def _worktree_in_use(victim: Path) -> list[str]:
    """Queued or running local jobs, and live processes, that start from the worktree about to be removed."""
    spell = str(victim.resolve()).replace("\\", "/").lower()
    def names(parts): return any(spell + "/" in str(p).replace("\\", "/").lower() + "/" for p in parts)
    found = []
    for file in Path(os.environ.get("MOLGAP_SCHED_DIR", "D:/molgap-artifacts/sched")).glob("jobs/*.json"):
        try: job = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if job.get("state") in ("QUEUED", "RUNNING") and names([job.get("cwd"), *(job.get("cmd") or [])]): found.append(f"job {file.stem}")
    try: import psutil
    except ImportError: return found
    mine = {os.getpid(), *(p.pid for p in psutil.Process().parents())}  # close itself may be launched with paths inside it
    return found + [f"process {p.pid}" for p in psutil.process_iter(["cmdline"]) if p.pid not in mine and names(p.info["cmdline"] or [])]


def _pair_status(run: Path | None) -> dict:
    try: return json.loads((run / "status.json").read_text(encoding="utf-8")).get("status") or {}
    except (OSError, ValueError, AttributeError, TypeError): return {}


def _pair_run_folder(base: Path | None) -> Path | None:
    """U4: `pair.py retrieve --destination D` keeps <run>/status.json (per-arm verdicts) beside <run>/<arm>/; accept D or the run folder."""
    def verdict(path):
        try: return isinstance(json.loads(path.read_text(encoding="utf-8")).get("status"), dict)
        except (OSError, ValueError, AttributeError): return False
    hits = [p.parent for p in sorted(base.glob("*/status.json")) if verdict(p)] if base and base.is_dir() and not verdict(base / "status.json") else []
    return hits[0] if len(hits) == 1 else base


def _cmd_close(args) -> tuple[dict, int]:
    locks: list[Path] = []
    args.retrieved_root = _pair_run_folder(args.retrieved_root)
    try:
        if args.execute:
            lock = _git_path(args.repo_root, "molgap_close.lock")
            try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); locks.append(lock)
            except FileExistsError: return _stop("BLOCKED", "another close is already running (or left molgap_close.lock inside the git dir)")
        return _close_run(args, locks)
    except (RuntimeError, ValueError) as exc:
        return _stop("BLOCKED", "git, adapter, spec or RML inspection failed; fix the repository state and rerun close", detail=str(exc))
    finally:
        for lock in reversed(locks): lock.unlink(missing_ok=True)


def _in_git_op(repo: Path) -> bool:
    names = ("MERGE_HEAD", "REBASE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG", "rebase-merge", "rebase-apply", "sequencer")
    paths = _gitx(repo, "rev-parse", *[x for n in names for x in ("--git-path", n)]).splitlines()  # one process, not eight
    return any((repo / p).exists() for p in paths) or bool(_gitx(repo, "ls-files", "-u").strip())


def _close_run(args, locks: list[Path] | None = None) -> tuple[dict, int]:
    import subprocess
    repo, verdict, locks = args.repo_root, args.verdict, ([] if locks is None else locks)
    home = getattr(args, "target_branch", "molgap-desktop")
    target = home if verdict == "KEEP" else "archive"
    if (verdict == "INCONCLUSIVE" and args.route != "archive") or (verdict == "KEEP" and args.route):
        return _stop("BLOCKED", "INCONCLUSIVE closes only with an explicit --route archive; KEEP takes no --route")
    if _in_git_op(repo):
        return _stop("BLOCKED", "finish or abort the in-progress git operation before running close")
    slim_arch = target == "archive" and _git(repo, "cat-file", "-e", "archive:ARCHIVE_INDEX.md").returncode == 0 and _git(repo, "cat-file", "-e", "archive:research_memory/derived/trajectory_index.json").returncode != 0
    work_branch = home if slim_arch else target
    if _gitx(repo, "branch", "--show-current").strip() != work_branch:
        return _stop("BLOCKED", f"git switch {work_branch} in --repo-root, then rerun close")
    arch_wt = None
    if slim_arch and (args.push or not args.execute):  # registering alone does not touch archive
        aw = _branch_worktree(repo, "archive")
        if not aw or not Path(aw).is_dir(): return _stop("BLOCKED", "checkout archive in a separate worktree before closing STOP/INCONCLUSIVE")
        arch_wt = Path(aw)
        if args.execute:
            alock = _git_path(arch_wt, "molgap_close.lock")
            try: os.close(os.open(alock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); locks.append(alock)
            except FileExistsError: return _stop("BLOCKED", "another close is already running in the archive worktree")
        if _in_git_op(arch_wt) or _status_entries(arch_wt): return _stop("BLOCKED", "clean the archive worktree before running close", worktree=aw)
    exp_rel, spec_root, branch = _exp_rel(args.experiment), repo, args.branch
    if branch:
        if branch == target or branch == work_branch or _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").returncode:
            return _stop("BLOCKED", f"--branch must be an existing branch other than {target}")
        if all(_git(repo, "cat-file", "-e", f"{branch}:{exp_rel}/{n}").returncode for n in ("experiment.json", "decision.md")):
            return _stop("BLOCKED", f"branch {branch} does not hold {exp_rel}/experiment.json")
        if not _is_ancestor(repo, branch, target):
            if not _gitx(repo, "diff", "--name-only", f"{target}...{branch}", "--", exp_rel).strip():
                return _stop("BLOCKED", f"branch {branch} changes nothing under {exp_rel}")
            wt = _branch_worktree(repo, branch)
            if wt: spec_root = Path(wt)
            elif not (repo / exp_rel / "experiment.json").is_file() or _git(repo, "diff", "--quiet", target, branch, "--", f"{exp_rel}/experiment.json").returncode:
                return _stop("BLOCKED", f"checkout {branch} in a worktree (or update {target}) so close can validate the branch spec")
    if slim_arch and not (repo / exp_rel / "experiment.json").is_file() and not _hand_queued_spec(repo, exp_rel):
        return _stop("BLOCKED", f"import {exp_rel} into {home} first (import-closure --apply) before closing STOP/INCONCLUSIVE")
    spec = _hand_queued_spec(spec_root, exp_rel)
    if spec: adapter = None
    else:
        _, exp_rel, adapter = _load_validated_spec(spec_root, args.experiment)
        spec = json.loads((spec_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    blocked = _close_preconditions(args, exp_rel, adapter, spec, spec_root)
    rml_done = False if blocked else _rml_is_finalized(repo, exp_rel, spec, verdict)
    allow_derived = rml_done and any("rml_finalized" in Path(p).parts for _, p in _status_entries(repo, exp_rel))
    blocked = blocked or _repo_guards_blocker(repo, exp_rel, branch, allow_derived)
    if blocked: return blocked
    refs, drift = _path_references(repo, Path(wt) if (wt := _branch_worktree(repo, branch)) else None, exp_rel), _decision_drift(repo, exp_rel) if rml_done else []
    if refs: return _stop("BLOCKED", "another checkout still names this worktree by absolute path (U10); repoint those files before close removes it", referenced_by=refs)
    if drift: return _stop("BLOCKED", "decision or input files changed after RML published their hashes (W5); restore them, or republish with rml terminal-pipeline, then rerun close", changed=drift)
    head, allow, marker_path = _gitx(repo, "rev-parse", "--verify", "HEAD").strip(), _verified_a2_allow_dirty_paths(repo, args.baseline_receipt), _git_path(repo, "molgap_close_gate.json")
    opts = (("--experiment", exp_rel), ("--verdict", verdict), ("--route", args.route), ("--branch", branch), ("--retrieved-root", args.retrieved_root),
            ("--trajectory", args.trajectory), ("--terminal", args.terminal), ("--remote", None if args.remote == "origin" else args.remote), ("--target-branch", None if home == "molgap-desktop" else home),
            ("--baseline-receipt", None if args.baseline_receipt == _DEFAULT_RECEIPT else args.baseline_receipt), ("--repo-root", None if repo == Path.cwd() else repo))
    argv = ["close", *[str(x) for flag, value in opts if value for x in (flag, value)], "--execute", *(["--push"] if args.push else [])]
    again = {"next": " ".join(_quote(x) for x in argv), "next_argv": argv}
    try: store = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError): store = {}
    store = store if isinstance(store, dict) else {}
    git_state, marker = _close_git_state(repo, exp_rel, target, branch), store.get(exp_rel) if isinstance(store.get(exp_rel), dict) else {}
    clean = all(xy[0] in " ?" and p in set(allow) for xy, p in _status_entries(repo))
    cached = rml_done and git_state["done"] and clean and marker.get("commit") == head and marker.get("verdict") == verdict and marker.get("reclaim_ok") is True
    def push_violations(head, ahead, arch_ahead) -> list[str]:
        violations = [] if ahead == "0" else validate_push_allowlist(repo, exp_rel, work_branch, args.remote, head_ref=head)
        if arch_wt:
            if arch_ahead != "0": violations += validate_push_allowlist(repo, exp_rel, "archive", args.remote, head_ref="archive")
            for ref in [r for r in (branch, _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()) if r and not _is_ancestor(repo, r, "archive")]:
                violations += [f"forbidden suffix: {p}" for p in _gitx(repo, "ls-tree", "-r", "--name-only", "-z", ref, "--", exp_rel).split("\0") if p and p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES)]
            violations += [f"forbidden suffix: {p}" for p in git_state["dirty"] if p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES)]
        elif branch and not _is_ancestor(repo, branch, target):
            preview = _git(repo, "merge-tree", "--write-tree", head, branch)
            violations += (validate_push_allowlist(repo, exp_rel, target, args.remote, base_ref=head, head_ref=branch, endpoint_end=preview.stdout.splitlines()[0].strip())
                           if preview.returncode == 0 and preview.stdout.splitlines() else
                           [f"merge conflict with {branch}" if preview.returncode == 1 else f"cannot preview merge {head}..{branch}"])
            touched = {p for p in _gitx(repo, "diff", "--name-only", "-z", f"{head}...{branch}").split("\0") if p}
            violations += [f"uncommitted path overlaps {branch}: {p}" for p in git_state["dirty"] if p in touched]
        return list(dict.fromkeys(violations))

    if not args.execute:
        ahead = _git(repo, "rev-list", "--count", f"{args.remote}/{work_branch}..{head}").stdout.strip()
        arch_ahead = _git(repo, "rev-list", "--count", f"{args.remote}/archive..archive").stdout.strip() if arch_wt else "0"
        waiting = [n for n, done in (("rml_terminal", rml_done), ("git", git_state["done"]), ("gate", cached), ("push", rml_done and git_state["done"] and ahead == "0" and arch_ahead == "0")) if not done]
        violations = push_violations(head, ahead, arch_ahead)
        shown = violations if len(violations) <= 50 else [*violations[:50], f"... (+{len(violations) - 50} more)"]
        steps = {"retrieved": True, "published": rml_done, "frozen": rml_done, "refreshed": exp_rel.split("/")[1] not in _missing_index_entries(repo), "merged": git_state["done"], "cleaned": cached}  # fixed order, each from real state
        return {"ok": not violations, "state": "DRY_RUN", "verdict": verdict, "target_branch": target, "pending": waiting, "steps": steps, "violations": shown, **again}, 1 if violations else 0
    skipped, ran = [], []
    if rml_done: skipped.append("rml_terminal")
    else:
        env = _rml_env(repo, **({"MOLGAP_CLOSURE_CLEAN_TIER1": "0"} if verdict == "INCONCLUSIVE" else {}))
        proc = subprocess.run([sys.executable, "-m", "molgap.research_memory", "--repo-root", str(repo), "terminal-pipeline", "--trajectory", str(args.trajectory), "--terminal", str(args.terminal)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False)
        if proc.returncode or not _rml_is_finalized(repo, exp_rel, spec, verdict):
            return _stop("RML_FAILED", "fix the terminal-pipeline error, then rerun close", detail=(proc.stdout + proc.stderr)[-400:])
        ran.append("rml_terminal")
        drift = _decision_drift(repo, exp_rel)
        if drift: return _stop("BLOCKED", "decision or input files differ from the hashes RML just published (W5); fix them and rerun close", changed=drift)
    vault, unindexed = None, (repo / exp_rel).is_dir() and exp_rel.split("/")[1] in _missing_index_entries(repo)
    if "rml_terminal" in ran or unindexed:  # step 4: index and vault, from the primary checkout (U12), before the merge
        from .research_memory.pipeline import refresh_vault
        _reindex(repo, True) if unindexed else None
        vault = refresh_vault(repo)  # never raises; its status is reported
        ran.append("refresh"); git_state = _close_git_state(repo, exp_rel, target, branch)
    if git_state["done"]: skipped.append("git")
    else:
        blocked = _repo_guards_blocker(repo, exp_rel, branch, allow_derived or ("rml_terminal" in ran))
        if blocked: return blocked
        wt = git_state["worktree"]
        if git_state["dirty"]:
            scope = (exp_rel, "research_memory/derived", "CURRENT_STATE.md", _INDEX)
            paths = [p for p in scope if (repo / p).exists() or any(d == p or d.startswith(p + "/") for d in git_state["dirty"])]
            for step in (("add", "--", *paths), ("commit", "-m", f"Close {exp_rel} ({verdict})", "--", *paths)):
                done = _git(repo, *step)
                if done.returncode: return _stop("BLOCKED", "commit the closure files by hand, then rerun close", detail=(done.stdout + done.stderr)[-400:])
    if not args.push:  # registered: merge/archive and push wait for the separate, explicit --push
        more = [*argv, "--push"]
        return {"ok": True, "state": "REGISTERED", "verdict": verdict, "target_branch": target, "steps_skipped": skipped, "steps_run": ran, "vault": vault,
                "next": " ".join(_quote(x) for x in more), "next_argv": more, "next_needs_user_yes": "--push merges or archives and pushes"}, 0
    if not git_state["done"]:
        wt = git_state["worktree"]
        now, git_state = _gitx(repo, "rev-parse", "--verify", "HEAD").strip(), _close_git_state(repo, exp_rel, target, branch)  # after the commit above
        early = push_violations(now, _git(repo, "rev-list", "--count", f"{args.remote}/{work_branch}..{now}").stdout.strip(),
                                _git(repo, "rev-list", "--count", f"{args.remote}/archive..archive").stdout.strip() if arch_wt else "0")
        early = [v for v in early if not v.startswith(("merge conflict with", "cannot preview merge"))]  # the merge below reports those itself
        if early: return _stop("PUSH_BLOCKED", "nothing was merged or removed; out-of-allowlist changes require explicit PUSH_OK", violations=early[:50])
        if wt and (busy := _worktree_in_use(Path(wt))):
            return _stop("BLOCKED", "a queued or running job still uses this worktree; let it finish before close removes it", used_by=busy)
        if slim_arch:
            for ref in [r for r in (branch, _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()) if r]:
                if _is_ancestor(repo, ref, "archive"): continue
                if _in_git_op(arch_wt) or _status_entries(arch_wt): return _stop("BLOCKED", "archive worktree changed unexpectedly; clean it before retrying close")
                if any(p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES) for p in _gitx(arch_wt, "ls-tree", "-r", "--name-only", "-z", ref, "--", exp_rel).split("\0") if p):
                    return _stop("BLOCKED", f"forbidden weight/array suffix under {exp_rel} on {ref}")
                if _git(arch_wt, "merge", "--no-commit", "-s", "ours", ref).returncode or not _git_path(arch_wt, "MERGE_HEAD").exists():
                    if _git_path(arch_wt, "MERGE_HEAD").exists(): _git(arch_wt, "merge", "--abort")
                    return _stop("BLOCKED", f"archive merge failed for {ref}; inspect archive worktree")
                if _git(arch_wt, "cat-file", "-e", f"{ref}:{exp_rel}").returncode == 0 and _git(arch_wt, "checkout", ref, "--", exp_rel).returncode:
                    _git(arch_wt, "merge", "--abort"); return _stop("BLOCKED", f"archive checkout failed for {exp_rel}")
                if _git(arch_wt, "commit", "--no-edit", "-m", f"archive: record {exp_rel} ({verdict})").returncode:
                    _git(arch_wt, "merge", "--abort"); return _stop("BLOCKED", "archive commit failed; inspect archive worktree")
        elif branch and not _is_ancestor(repo, branch, target) and _git(repo, "merge", "--no-edit", branch).returncode:
            if not _git_path(repo, "MERGE_HEAD").exists(): return _stop("BLOCKED", "git merge failed without starting a merge; inspect the repository")
            _git(repo, "merge", "--abort")
            return _stop("MERGE_CONFLICT", "resolve merge conflict manually")
        if wt:
            removed = _git(repo, "worktree", "remove", wt)
            if removed.returncode: return _stop("BLOCKED", "git worktree remove failed; inspect the worktree", detail=removed.stderr.strip())
        if not _close_git_state(repo, exp_rel, target, branch)["done"]:
            return _stop("BLOCKED", "git state is still not closed after the commit and merge step; inspect it and rerun close")
        ran.append("git"); head = _gitx(repo, "rev-parse", "--verify", "HEAD").strip()
    spec = _hand_queued_spec(repo, exp_rel)
    if spec: adapter = None
    else:
        _, _, adapter = _load_validated_spec(repo, args.experiment)
        spec = json.loads((repo / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    if verdict == "KEEP" and not is_cpu_test(repo / exp_rel) and not _mentions_state(repo, (exp_rel.split("/")[1], spec.get("trajectory_id"))):
        return _stop("BLOCKED", f"CURRENT_STATE.md on {target} must mention {exp_rel.split('/')[1]} or its trajectory id")
    blocked = _arms_and_weights(args, exp_rel, adapter, spec, repo)
    if blocked: return blocked
    reclaim, low = None, {}
    if cached:
        skipped.append("gate"); low = {"low_disk_warning": True} if marker.get("low_disk_warning") else {}
    else:
        gate_py = repo / "platforms/local/close_experiment_gate.py"
        if not gate_py.is_file() and (repo / ".git").exists(): gate_py = Path(__file__).resolve().parents[2] / "platforms/local/close_experiment_gate.py"
        gate = subprocess.run([sys.executable, str(gate_py), "--experiment", exp_rel, "--verdict", verdict,
                               "--require-merged" if verdict == "KEEP" else "--require-archived", *(["--branch", branch] if branch else []), "--target-branch", home,
                               *(["--no-reclaim"] if verdict == "INCONCLUSIVE" else []), *(["--allow-dirty-paths", *allow] if allow else []),
                               "--repo-root", str(repo), "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try: data = json.loads(gate.stdout)
        except ValueError: data = None
        passed, reclaim = isinstance(data, dict) and data.get("ok") is True, data.get("reclaim") if isinstance(data, dict) else None
        low = {"low_disk_warning": True} if isinstance(reclaim, dict) and reclaim.get("low_disk_warning") else {}
        reclaim_ok = isinstance(reclaim, dict) and str(reclaim.get("status", "")).upper() in _RECLAIM_OK
        expected = (repo / "platforms/local/reclaim_storage.py").is_file() and os.environ.get("MOLGAP_CLOSURE_RECLAIM") != "0"
        if passed and ((reclaim is not None) if verdict == "INCONCLUSIVE" else (not reclaim_ok if reclaim is not None else expected)):
            return _stop("CLOSED_RECLAIM_FAILED", "platforms/local/reclaim_storage.py --auto-closed --include-host-caches --execute", reclaim=reclaim, steps_run=[*ran, "gate"], steps_skipped=skipped, **low)
        if gate.returncode or not passed:
            return _stop("GATE_FAILED", "fix failing closure gates and rerun close", reclaim=reclaim, gates=data.get("gates") if isinstance(data, dict) else gate.stderr[-400:], **low)
        if reclaim_ok or (verdict == "INCONCLUSIVE" and reclaim is None):
            store[exp_rel] = {"commit": head, "verdict": verdict, "reclaim_ok": True, "low_disk_warning": bool(low)}
            marker_path.write_text(json.dumps(store), encoding="utf-8")
        ran.append("gate")
    push_urls = _git(repo, "remote", "get-url", "--push", "--all", args.remote)
    urls = [u.strip() for u in push_urls.stdout.splitlines() if u.strip()]
    if push_urls.returncode or len(urls) != 1 or _git(repo, "ls-remote", "--get-url", urls[0]).stdout.strip() != urls[0]:
        return _stop("PUSH_BLOCKED", f"{args.remote} must resolve to one unrewritten push URL", steps_skipped=skipped, steps_run=ran, **low)
    pending = lambda: _stop("PUSH_PENDING", again["next"], next_argv=argv, steps_skipped=skipped, steps_run=ran, **low)
    plan, targets = [], [(work_branch, head), *(([( "archive", _gitx(arch_wt, "rev-parse", "--verify", "HEAD").strip())] if arch_wt else []))]
    for br, tip in targets:
        listed = _git(repo, "ls-remote", "--heads", urls[0], f"refs/heads/{br}")
        if listed.returncode: return pending()
        rsha = listed.stdout.split()[0] if listed.stdout.strip() else ""
        if not rsha: return _stop("PUSH_BLOCKED", f"remote branch {br} does not exist on {args.remote}", steps_skipped=skipped, steps_run=ran, **low)
        if rsha != tip:
            if _git(repo, "cat-file", "-e", f"{rsha}^{{commit}}").returncode or not _is_ancestor(repo, rsha, tip): return pending()
            violations = validate_push_allowlist(repo, exp_rel, br, args.remote, base_ref=rsha, head_ref=tip)
            if violations: return _stop("PUSH_BLOCKED", "out-of-allowlist changes require explicit PUSH_OK", violations=(violations if len(violations) <= 50 else [*violations[:50], f"... (+{len(violations) - 50} more)"]), **low)
            plan.append((br, tip, rsha))
    if not plan: skipped.append("push")
    else:
        leases = [f"--force-with-lease=refs/heads/{br}:{rsha}" for br, _, rsha in plan]
        specs = [f"{tip}:refs/heads/{br}" for br, tip, _ in plan]
        atomic = ["--atomic"] if len(plan) > 1 else []
        if _git(repo, "-c", "push.followTags=false", "push", "--no-follow-tags", *atomic, *leases, args.remote, *specs).returncode:
            return pending()
        ran.append("push")
    return {"ok": True, "state": "CLOSED", "verdict": verdict, "target_branch": target, "steps_skipped": skipped, "steps_run": ran, "reclaim": reclaim, "vault": vault, "next": "", **low}, 0


if __name__ == "__main__":
    raise SystemExit(main())
