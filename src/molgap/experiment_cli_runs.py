"""Commands that act on one frozen run by its ID."""
from __future__ import annotations

import json
import re
import shutil

from .common.io import _safe_local
from .common.spec import require
from .experiment_cli_parser import _bindings, _json, _local


_SUCCESS = {"COMPLETE", "MECHANICALLY_VERIFIED"}  # any other status exits 1


_RUN_COMMANDS = frozenset({"diagnose", "locate-run", "draft-role-audit", "draft-closure",
                           "inspect-output", "accept-workflow", "build-resume", "prepare-resume", "build-terminal"})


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


def _dispatch_run(args) -> tuple[dict, int] | None:
    """Commands addressed by a frozen run; None leaves an explicit-Spec invocation to the caller."""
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
    return None
