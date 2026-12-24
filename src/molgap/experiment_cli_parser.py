"""Argument parser and argument-file readers of the local experiment CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .common.io import _safe_local
from .common.spec import require
from .experiment_launch import canonical_json
from .experiment_preflight import LOADER_MODE, MODEL_MODE
from .research_memory.schemas import TRAJECTORY_OUTCOMES


_OUTCOMES = tuple(sorted(TRAJECTORY_OUTCOMES))


_DEFAULT_RECEIPT = Path("D:/molgap-artifacts/retirement/baseline_receipt.json")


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
