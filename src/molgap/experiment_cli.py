"""Thin local ExperimentSpec CLI; no submission or scientific authority."""
from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
import sys

from .common.io import _safe_local
from .common.spec import require
from .experiment_launch import build_launch_receipt, canonical_json, reconcile_platform_response, write_launch_receipt
from .experiment_package import build_experiment_source_package
from .experiment_preflight import run_experiment_preflight, check_release_inputs, _atomic
from .experiment_prospective import plan_prospective
from .experiment_spec import ExperimentSpec
from .experiment_workflow import check_experiment_preparation, prepare_experiment_release
from .experiment_terminal import TerminalDescriptor, execute_terminal_descriptor, translate_terminal_descriptor
from .experiment_cli_parser import _bindings, _json, _parser, _read
from .experiment_cli_platform import _cmd_retrieve, _cmd_status, _cmd_submit, _cmd_whoami
from .experiment_cli_close import _cmd_close, _cmd_import_closure, _cmd_reindex
from .experiment_cli_runs import _RUN_COMMANDS, _SUCCESS, _dispatch_run, _resume_code, _resume_options


def _dispatch(args) -> tuple[dict, int]:
    if args.command == "import-closure":
        return _cmd_import_closure(args)
    if args.command == "catalog":
        from dataclasses import asdict
        from .experiment_spec import TRAINING_ADAPTERS, shared_training_adapters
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
        return _cmd_reindex(args)
    if args.command in _RUN_COMMANDS and (handled := _dispatch_run(args)) is not None:
        return handled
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
        from .experiment_family_workflow import RunContext
        from .experiment_terminal import build_incomplete_terminal_descriptor, incomplete_observations_from_execution
        from .common.io import publish_immutable_bytes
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
        from .experiment_family_workflow import RunContext, check_acceptance_plan, inspect_output
        from .experiment_terminal import close_verified_outputs, prepare_terminal_outputs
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


if __name__ == "__main__":
    raise SystemExit(main())
