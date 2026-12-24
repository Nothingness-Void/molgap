"""Turn independently verified family outputs into the strict V5 comparison forms.

Reads retained artifacts and publishes new metadata; it never trains or finalizes.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from . import comparison_readiness as _comparison_owner
from .common.io import _safe_local, publish_immutable_bytes
from .common.spec import require
from .comparison_readiness import (
    CAUSAL_REQUIRED_ROLE_KINDS, ROLE_EVENT_KINDS, reference_bundle_digest, target_transform_asset_digest,
    validate_comparison_prelaunch, validate_comparison_readiness, validate_reference_bundle,
    validate_target_transform_asset)
from .experiment_family_workflow import (
    _artifact_path, _check_context, _json, _json_bytes, same_run_comparison_scope, terminal_attempt_id,
    validate_initialization_peer)
from .experiment_spec import _digest
from .common import paths as _common_paths
from .common.paths import artifact_locator, repo_local_path
from .research_memory.paths import verify_bound_artifact
from .research_memory.trace import file_digest
from .common.atomic import json_bytes
from .screen_policy import canonical_fingerprint


def _verify_canonical_output(root, spec, context, package, observed, output_dir):
    """Bind accepted evidence to this observed run without relying on artifact names."""
    expected = {"schema": "molgap-same-run-observation-v1", "spec_identity": spec.identity,
        "logical_run_id": context.logical_run_id, "platform_name": context.platform,
        "platform_run_reference": context.run_reference,
        "attempt_id": terminal_attempt_id(spec, context.arm_id, context.platform_version),
        "source_commit": context.source_commit, "source_package_sha256": context.source_archive_sha256}
    if (package.get("same_run_observation") is not None
            or spec.to_dict()["prospective"].get("same_run_replay") is not None):
        require(package.get("same_run_observation") == expected, "Canonical qualification differs from the observed run context")
    else:
        contexts = [item for item in package["evidence"]["artifacts"] if item["name"] == "trace_context"]
        require(len(contexts) == 1, "Canonical qualification requires one bound trace context")
        item = contexts[0]
        verify_bound_artifact(root, item["locator"], item["sha256"])
        _check_context(_json(_common_paths.bound_artifact_path(root, item["locator"]))["context"], context)
    artifacts = {(_common_paths.bound_artifact_path(root, item["locator"]).resolve(), item["sha256"])
                 for item in package["evidence"]["artifacts"]}
    for item in observed["artifacts"].values():
        path = (_common_paths.bound_artifact_path(root, item["locator"]) if "locator" in item
                else _artifact_path(Path(output_dir), item["path"]))
        require((path.resolve(), item["sha256"]) in artifacts, "Canonical qualification differs from the observed output artifacts")


def _frozen_same_run_scopes(resolved):
    """Use the archived human input; the mutable checkout is not scope authority."""
    declaration = resolved["spec"].to_dict()
    pair = declaration["prospective"]["same_run_replay"]
    reference = pair["reference_arm_id"]
    binding = resolved["target_identities"][reference]
    require(binding.package_dir is not None, "Same-run strict scope requires the frozen source package")
    manifest = _json(binding.package_dir / "package_manifest.json")
    source = manifest.get("configuration_source")
    if source is None:
        # Original hand-authored packages had only architecture comparison.
        return {arm["arm_id"]: {"experiment_purpose": "architecture_comparison",
            "intervention_group_id": "architecture-config", "mechanism_id": None,
            "declared_intervention_fields": ["architecture_config_identity"]}
            for arm in declaration["arms"] if arm["arm_id"] != reference}
    require(source.get("compiler") == "molgap-scientific-experiment-v1", "Unknown frozen scientific comparison compiler")
    require(source.get("path") in manifest["relative_allowlist"], "Scientific comparison source is absent from the frozen package")
    configuration = binding._pinned_json(source["path"], source["sha256"], label="scientific scope")
    require(configuration.get("format") == source["compiler"], "Frozen scientific comparison format differs")
    return {arm["arm_id"]: same_run_comparison_scope(configuration, arm["arm_id"], reference)
            for arm in declaration["arms"] if arm["arm_id"] != reference}


def _block(arm_id, exc, blockers, requirements):
    blockers.append(arm_id + ": " + str(exc))
    requirements[arm_id] = {"required_evidence": ["target_transform_asset"], "blockers": [str(exc)]}


def resolve_strict_target_transforms(repo_root, resolved, strict_inputs=None):
    """Resolve retained target proof without reading training graphs or models."""
    from .family_training_runner import read_recipe
    root = Path(repo_root).resolve()
    declaration = resolved["spec"].to_dict()
    requirements, blockers = {}, []
    if strict_inputs is None:
        strict_inputs = {}
    require(type(strict_inputs) is dict and (not set(strict_inputs) - set(resolved["outputs"])), "Strict inputs must name only frozen run arms")
    # Resolve every transform before publishing any qualification metadata.
    for arm_id, item in sorted(resolved["outputs"].items()):
        try:
            arm = next(arm for arm in declaration["arms"] if arm["arm_id"] == arm_id)
            _, recipe = read_recipe(Path(item["output_dir"]) / "training_contract.json", _frozen_read=True)
            role_by_name = {role["role"]: role for role in arm["data"]["roles"]}
            target_binding = resolved["target_identities"][arm_id]
            target_plan = target_binding._pinned_json(target_binding.plan_path, target_binding.plan_sha256)
            entry = next(entry for entry in target_plan["arms"] if entry["arm_id"] == arm_id)
            pin = (entry["target_manifest"] if target_plan["format"] == "molgap-family-same-run-acceptance-plan-v1"
                   else entry["reference_artifacts"]["target_manifest"])
            targets = target_binding._pinned_json(pin["path"], pin["sha256"])
            supplied = strict_inputs.get(arm_id, {})
            require(type(supplied) is dict, "Strict arm inputs must be an object")
            asset = supplied.get("target_transform_asset")
            expected_transform = {"format": "molgap-target-transform-asset-v1",
                "asset_id": arm["training"]["transform"]["sha256"], "target_identity": arm["data"]["target"],
                "mean": recipe.target_mean_eV, "std": recipe.target_std_eV, "ddof": 1,
                "variance_convention": "sample", "source_row_manifest_sha256": role_by_name["train"]["membership_sha256"]}
            if asset is not None:
                require(type(asset) is dict and set(asset) == {"path", "sha256"}, "Target transform evidence requires path and sha256")
                _digest(asset["sha256"], "target transform evidence digest")
                path = _common_paths.bound_artifact_path(root, asset["path"])
                _safe_local(path)
                raw = path.read_bytes()
                require(hashlib.sha256(raw).hexdigest() == asset["sha256"], "Target transform evidence file hash mismatch")
                transform = validate_target_transform_asset(_json_bytes(raw))
                require(not any(transform.get(key) != value for key, value in expected_transform.items()), "Target transform evidence differs from frozen normalization/train identity")
            else:
                require("training_float32_target_sha256" in targets, "Frozen training_float32_target_sha256 is missing; supply a hash-bound "
                        "target_transform_asset from retained ordered training-label evidence")
                _digest(targets.get("training_float32_target_sha256"), "training_float32_target_sha256")
                transform = {**expected_transform, "target_sha256": targets["training_float32_target_sha256"]}
                transform["asset_sha256"] = target_transform_asset_digest(transform)
                validate_target_transform_asset(transform)
            require(math.isfinite(transform["mean"]) and math.isfinite(transform["std"]) and transform["std"] > 0, "Target transform normalization must be finite with positive std")
            if "training_float32_target_sha256" in targets:
                _digest(targets["training_float32_target_sha256"], "training_float32_target_sha256")
                require(transform["target_sha256"] == targets["training_float32_target_sha256"], "Target transform evidence differs from frozen training targets")
            requirements[arm_id] = {"transform": transform, "targets": targets}
            if asset is not None:
                requirements[arm_id]["supplemental_binding"] = {
                    "ref": artifact_locator(root, path), "sha256": asset["sha256"]}
        except (ValueError, TypeError, KeyError, OSError, StopIteration) as exc:
            _block(arm_id, exc, blockers, requirements)
    return {"status": "BLOCKED" if blockers else "VERIFIED", "blockers": blockers,
            "arms": requirements}


def _readiness_side(identity, bindings, role_plan, roles, trace_fields, terminal_complete):
    """One observed-evidence side of a strict comparison, for candidates and retained references."""
    return {"comparison_identity": identity, "artifacts": {k: "complete" for k in bindings if k != "source_config"},
            "prediction_status": "complete", "row_alignment_status": "aligned", "runtime_certificate_status": "accepted",
            "role_status": "complete", "role_applicability_plan": role_plan,
            "observed_role_event_kinds": sorted({event["access_kind"] for event in roles}),
            "trace_status": "complete", "trace_field_availability": trace_fields,
            "stochasticity_status": "unavailable", "terminal_complete": terminal_complete, "artifact_bindings": bindings}


def qualify_same_run_terminal_packages(repo_root, resolved, locations, native_reports, *, reports, strict_inputs=None,
                                       _target_transforms=None, _paired_cache=None):
    """Translate verified family artifacts into the existing V5 comparison forms.

    Publishes new metadata and terminal inputs. Original terminal packages and
    scientific decisions are retained byte-for-byte; finalization is separate.
    """
    import copy
    import numpy as np
    from .experiment_attribution import _load_arm_artifacts, _compare_paired_errors, _retained_reference
    from .research_memory.roles import validate_observed_role_truth
    from .family_training_runner import read_recipe, comparison_objective_identity
    from .family_training_recipe import optimizer_identity
    from .research_memory.published import (
        current_finalized_directory, load_terminal_input, verified_receipt, prospective_bytes, _qualification_amendment)
    from .research_memory.finalize import _bindings
    root = Path(repo_root).resolve()
    declaration = resolved["spec"].to_dict()
    pair = declaration["prospective"].get("same_run_replay")
    plan_entries = {e["arm_id"]: e for e in resolved.get("acceptance_plan", {}).get("arms", [])}
    require(pair is not None or resolved.get("acceptance_plan", {}).get("format") == "molgap-family-acceptance-plan-v1", "Automatic strict comparison requires same-run or retained-reference acceptance bindings")
    reference_id = pair["reference_arm_id"] if pair is not None else None
    require(not any(native_reports[arm]["status"] != "VERIFIED" for arm in locations), "Every same-run arm requires independently reverified native proof")
    packages, finalized = {}, {}
    for arm_id, loc in locations.items():
        current = current_finalized_directory(root, loc["trajectory"])
        terminal_path = repo_local_path(root, loc["terminal"])
        incoming = _json(terminal_path) if terminal_path.is_file() else None
        if current.is_dir():
            receipt = verified_receipt(current)
            accepted = load_terminal_input(current)
            if incoming is not None:
                if incoming.get("format") == "molgap-rml-terminal-input-v2":
                    incoming = load_terminal_input(terminal_path.parent)
                # Preserve qualification bindings absent from an older staged
                # input, while the existing owner rejects altered science.
                candidate = copy.deepcopy(incoming)
                candidate["artifact_hashes"] = {**accepted["artifact_hashes"], **candidate["artifact_hashes"]}
                candidate["evidence"]["artifacts"] = accepted["evidence"]["artifacts"] + [
                    item for item in candidate["evidence"]["artifacts"]
                    if item not in accepted["evidence"]["artifacts"]]
                trace = _common_paths.bound_artifact_path(root, candidate["trace_manifest"]["trace_artifact_ref"])
                _qualification_amendment(root, current, prospective_bytes(current, receipt),
                    candidate, trace.read_bytes())
                accepted.update({key: value for key, value in candidate.items() if key not in accepted})
                accepted["artifact_hashes"] = candidate["artifact_hashes"]
                accepted["evidence"]["artifacts"] = candidate["evidence"]["artifacts"]
            packages[arm_id], finalized[arm_id] = accepted, current
        elif incoming is not None:
            packages[arm_id] = incoming
        else:
            raise ValueError("Strict qualification requires staged or canonical terminal evidence")
    if len(finalized) == len(locations) and all(package["trace_manifest"]["backtest_eligibility"]["eligible"] or "comparison_readiness_ref" in package
            for package in packages.values()):
        comparisons, reused = {}, {}
        for arm_id, package in packages.items():
            ctx = resolved["contexts"][arm_id]
            _verify_canonical_output(root, resolved["spec"], ctx, package,
                reports[arm_id]["observed"], resolved["outputs"][arm_id]["output_dir"])
            _bindings(root, package["artifact_hashes"])
            if arm_id != reference_id:
                pointer = package.get("comparison_readiness_ref")
                require(pointer in package["artifact_hashes"], "Canonical qualification has no bound strict comparison")
                comparison = _json(repo_local_path(root, pointer))
                validate_comparison_readiness(comparison,
                    evidence_verifier=lambda ref, sha: verify_bound_artifact(root, ref, sha))
                expected_ref = (packages[reference_id]["evidence"]["evidence_id"] if reference_id is not None
                                else _json(_common_paths.bound_artifact_path(root, plan_entries[arm_id]["reference_bundle"]["path"]))["reference_id"])
                require(comparison["candidate_id"] == package["evidence"]["evidence_id"] and comparison["reference_id"] == expected_ref, "Canonical strict comparison differs from the accepted pair")
                comparisons[arm_id] = comparison
            reused[arm_id] = {**locations[arm_id],
                "terminal": (finalized[arm_id] / "terminal_input.json").relative_to(root).as_posix(),
                "trace": package["trace_manifest"]["trace_artifact_ref"]}
        return {"locations": reused, "comparisons": comparisons, "canonical_reused": True,
            "reference_bundle_ref": None, "directory": None,
            "qualification_adapter_sha256": file_digest(Path(__file__))}
    target_report = (_target_transforms if _target_transforms is not None else
                     resolve_strict_target_transforms(root, resolved, strict_inputs))
    if target_report["status"] != "VERIFIED":
        return {**target_report, "executed": False}
    retained_refs = {}
    if pair is not None:
        scopes = _frozen_same_run_scopes(resolved)
    else:
        scopes = {}
        for arm_id, entry in plan_entries.items():
            pre = validate_comparison_prelaunch(_json(_common_paths.bound_artifact_path(root, entry["comparison_prelaunch"]["path"])))
            ref_b = validate_reference_bundle(_json(_common_paths.bound_artifact_path(root, entry["reference_bundle"]["path"])))
            retained_refs[arm_id] = (entry, pre, ref_b)
            scopes[arm_id] = {k: pre[k] for k in ("experiment_purpose", "intervention_group_id", "mechanism_id", "declared_intervention_fields")}
    retained_recipes = {arm_id: read_recipe(Path(item["output_dir"]) / "training_contract.json", _frozen_read=True)
                        for arm_id, item in resolved["outputs"].items()}
    by_arm = {arm["arm_id"]: arm for arm in declaration["arms"]}
    if pair is not None:
        for arm_id, scope in scopes.items():
            if scope["experiment_purpose"] == "initialization_comparison":
                validate_initialization_peer(by_arm[arm_id], by_arm[reference_id],
                    retained_recipes[arm_id][0], retained_recipes[reference_id][0])
    transforms = {arm: row["transform"] for arm, row in target_report["arms"].items()}
    target_manifests = {arm: row["targets"] for arm, row in target_report["arms"].items()}
    appended = {arm: row["supplemental_binding"] for arm, row in target_report["arms"].items()
                if "supplemental_binding" in row}
    binding_blockers, binding_requirements = [], {}
    for arm_id, asset in appended.items():
        try:
            verify_bound_artifact(root, asset["ref"], asset["sha256"])
            accepted_hash = packages[arm_id]["artifact_hashes"].get(asset["ref"])
            require(accepted_hash is None or accepted_hash == asset["sha256"], "Target transform evidence cannot replace an accepted binding")
        except (ValueError, OSError) as exc:
            _block(arm_id, exc, binding_blockers, binding_requirements)
    if binding_blockers:
        return {"status": "BLOCKED", "arms": binding_requirements, "blockers": binding_blockers, "executed": False}
    adapter_sha256 = file_digest(Path(__file__))
    identity = canonical_fingerprint({"packages": packages, "native": native_reports,
        "target_transforms": transforms, "target_transform_evidence": appended,
        "qualification_adapter_sha256": adapter_sha256})
    anchor_arm = reference_id if reference_id is not None else sorted(locations)[0]
    directory = repo_local_path(root, Path(locations[anchor_arm]["trajectory"]).parent.parent
        / "strict_qualification" / identity[:20])

    def publish(arm, name, value):
        path = directory / arm / name
        publish_immutable_bytes(path, json_bytes(value))
        return path.relative_to(root).as_posix()

    def binding(pointer):
        path = _common_paths.bound_artifact_path(root, pointer)
        return {"ref": pointer, "sha256": file_digest(path)}

    loaded, sides, bundles = {}, {}, {}
    for arm_id, item in sorted(resolved["outputs"].items()):
        arm = next(arm for arm in declaration["arms"] if arm["arm_id"] == arm_id)
        package, ctx = packages[arm_id], resolved["contexts"][arm_id]
        for pointer, sha in package["artifact_hashes"].items():
            verify_bound_artifact(root, pointer, sha)
        validate_observed_role_truth([package["role_use"]], package["roles"])
        require(any(event["measurement"]["device_hours"]["status"] == "measured"
                   for event in package["costs"]), "Strict family comparison requires observed native device cost")
        data = _load_arm_artifacts(Path(item["output_dir"]), context=ctx, expected=item["expected"],
            target_identity=resolved.get("target_identities", {}).get(arm_id), _inspection=reports[arm_id])
        loaded[arm_id] = data
        contract, recipe = retained_recipes[arm_id]
        role_by_name = {role["role"]: role for role in arm["data"]["roles"]}
        targets, transform = target_manifests[arm_id], transforms[arm_id]
        transform_path = repo_local_path(root, Path(locations[arm_id]["trajectory"]).parent.parent
            / "comparison_assets" / transform["asset_sha256"] / "target_transform.json")
        publish_immutable_bytes(transform_path, json_bytes(transform))
        transform_ref = transform_path.relative_to(root).as_posix()
        policy = contract["execution_policy"]
        provenance = _json(Path(item["output_dir"]) / "runtime_provenance.json")
        comparison_identity = {
            "benchmark_identity": arm["data"]["dataset"]["name"], "dataset_identity": arm["data"]["dataset"]["sha256"],
            "data_role_identity": canonical_fingerprint({"roles": arm["data"]["roles"]}),
            "row_membership_identity": canonical_fingerprint({k: v["membership_sha256"] for k, v in role_by_name.items()}),
            "row_order_identity": canonical_fingerprint({k: v["row_order_sha256"] for k, v in role_by_name.items()}),
            "feature_identity": arm["data"]["feature_sha256"], "target_identity": arm["data"]["target"], "seed": recipe.seed,
            "precision": policy["precision"], "tf32_enabled": policy["tf32"], "deterministic_algorithms": True,
            "physical_batch_per_device": recipe.batch_size, "gradient_accumulation_steps": 1,
            "tail_batch_policy": "drop_last" if recipe.drop_last else "keep_last",
            "optimizer_identity": optimizer_identity(contract),
            "optimizer_mode": policy["optimizer"], "optimizer_fused": policy["optimizer"] == "fused-adamw",
            "schedule_identity": canonical_fingerprint(contract["schedule"]), "loss_identity": comparison_objective_identity(arm, recipe),
            "target_transform_identity": arm["training"]["transform"]["sha256"], "target_transform_asset_sha256": transform["asset_sha256"],
            "sample_presentations": data["manifest"]["progress"]["sample_presentations"],
            "optimizer_steps": data["manifest"]["progress"]["optimizer_steps"], "checkpoint_selection_identity": recipe.selection,
            "evaluation_role_identity": contract["development_role_identity"], "selection_role_identity": contract["development_role_identity"],
            "architecture_config_identity": canonical_fingerprint({k: arm[k] for k in ("base", "addons")}),
            "runtime_certificate_scope": provenance["runtime_fingerprint"], "weight_semantics": data["selection_weights"],
            "ema_enabled": recipe.ema_decay is not None, "ema_decay": recipe.ema_decay,
            "ema_update_frequency": 1 if recipe.ema_decay is not None else None,
            "evaluation_weight_source": data["selection_weights"]}
        need_init = (any(scope["experiment_purpose"] == "initialization_comparison" for scope in scopes.values())
                     or (arm_id in retained_refs and "initialization_identity" in retained_refs[arm_id][2]["comparison_identity"]))
        if need_init:
            require(recipe.initialization_sha256 == arm["initialization"]["state_sha256"], "Observed recipe initialization differs from frozen Spec")
            comparison_identity["initialization_identity"] = canonical_fingerprint(arm["initialization"])
        certificates = [entry["local_path"] for entry in native_reports[arm_id]["dependencies"]
                        if entry["path"] == "runtime_certificate.json"]
        require(len(certificates) == 1, "Native qualification requires one exact retained certificate")
        bindings = {"checkpoint": binding(artifact_locator(root, Path(item["output_dir"]) / "selected_model.pt")),
            "runtime_certificate": binding(artifact_locator(root, Path(certificates[0]))),
            "prediction_manifest": binding(publish(arm_id, "prediction_manifest.json", {"prediction_sha256": data["hashes"]["development_predictions_sha256"],
                "source_idx_sha256": item["expected"]["source_idx_sha256"], "target_sha256": item["expected"]["target_sha256"],
                "ordering_semantics": "frozen source_idx order", "evaluation_role_identity": contract["development_role_identity"],
                "row_count": len(data["source_idx"]), "unique_source_idx": int(np.unique(data["source_idx"]).size)})),
            "row_manifest": binding(publish(arm_id, "row_manifest.json", {"roles": arm["data"]["roles"]})),
            "target_manifest": binding(publish(arm_id, "target_manifest.json", targets)),
            "trace_manifest": binding(publish(arm_id, "bound_trace_manifest.json", package["trace_manifest"])),
            "role_history": binding(publish(arm_id, "role_history.json", {"roles": package["roles"], "role_use": package["role_use"]})),
            "cost_records": binding(publish(arm_id, "cost_records.json", {"costs": package["costs"]})),
            "target_transform_asset": binding(transform_ref), "acceptance": binding(package["acceptance_ref"]),
            "decision": binding(package["decision"]["decision_ref"]),
            "source_config": binding(artifact_locator(root, Path(item["output_dir"]) / "training_contract.json"))}
        bundle = {"format": "molgap-reference-bundle-v1", "reference_bundle_id": "ref-" + package["evidence"]["evidence_id"] + "-" + identity[:20],
            "reference_id": package["evidence"]["evidence_id"], "contract_ref": bindings["source_config"]["ref"],
            "architecture_config_identity": comparison_identity["architecture_config_identity"], "source_commit_or_archive": ctx.source_archive_sha256,
            "checkpoint_identity": bindings["checkpoint"]["sha256"], "prediction_manifest": _json(root / bindings["prediction_manifest"]["ref"]),
            "comparison_identity": comparison_identity, "stochasticity": {"row_bootstrap_uncertainty": {"status": "not_requested"},
                "training_stochasticity": {"status": "unavailable", "estimation_method": "unavailable", "source": "unavailable",
                    "same_contract_repeat_ids": [], "n_repeats": 0, "stochasticity_floor_eV": None}}}
        for name in ("runtime_certificate", "row_manifest", "target_manifest", "trace_manifest", "role_history", "target_transform_asset", "cost_records", "acceptance", "decision"):
            bundle[name + "_ref"] = bindings[name]["ref"]
        validate_reference_bundle(bundle)
        bundles[arm_id] = bundle
        sides[arm_id] = _readiness_side(comparison_identity, bindings,
            {kind: "applicable" if kind in CAUSAL_REQUIRED_ROLE_KINDS else "not_applicable" for kind in ROLE_EVENT_KINDS},
            package["roles"], package["trace_manifest"]["trace_fields"], data["manifest"]["progress"]["status"] == "complete")
    bundle_ref = None
    if reference_id is not None:
        reference_bundle = bundles[reference_id]
        bundle_ref = publish(reference_id, "reference_bundle.json", reference_bundle)
        sides[reference_id].update(reference_bundle_id=reference_bundle["reference_bundle_id"], reference_bundle_sha256=reference_bundle_digest(reference_bundle))
    comparisons, qualified = {}, {}
    for arm_id, package in packages.items():
        package = copy.deepcopy(package)
        if arm_id in appended:
            asset = appended[arm_id]
            verify_bound_artifact(root, asset["ref"], asset["sha256"])
            require(asset["ref"] not in package["artifact_hashes"] or package["artifact_hashes"][asset["ref"]] == asset["sha256"], "Target transform evidence cannot replace an accepted binding")
            package["artifact_hashes"][asset["ref"]] = asset["sha256"]
            artifact = {"name": "target_transform_evidence", "locator": asset["ref"], "sha256": asset["sha256"],
                "availability": "machine_local_verified" if asset["ref"].startswith("external://") else "durable_local_verified"}
            if artifact not in package["evidence"]["artifacts"]:
                package["evidence"]["artifacts"].append(artifact)
        if arm_id != reference_id:
            if reference_id is not None:
                left, ref_eid, ref_side, arm_bundle_ref = loaded[reference_id], packages[reference_id]["evidence"]["evidence_id"], sides[reference_id], bundle_ref
                ref_key = reference_id
            else:
                entry, pre, ref_b = retained_refs[arm_id]
                item = resolved["outputs"][arm_id]
                left = _retained_reference(entry, repo_root=root, candidate=loaded[arm_id],
                    inputs={**item, "context": resolved["contexts"][arm_id], "target_identity": resolved.get("target_identities", {}).get(arm_id)})
                require("canonical_trace_sha256" in left["hashes"] and left["trace"].get("observations"), "Strict retained reference requires its verified canonical trace")
                ref_eid, arm_bundle_ref, ref_key = ref_b["reference_id"], entry["reference_bundle"]["path"], ref_b["reference_id"]
                ref_bindings = {k: {"ref": v["path"], "sha256": v["sha256"]} for k, v in entry["reference_artifacts"].items() if k != "predictions"}
                ref_bindings["source_config"] = binding(ref_b["contract_ref"])
                for p in ref_bindings.values(): verify_bound_artifact(root, p["ref"], p["sha256"])
                ref_roles = _json(_common_paths.bound_artifact_path(root, entry["reference_artifacts"]["role_history"]["path"]))
                ref_tm = _json(_common_paths.bound_artifact_path(root, entry["reference_artifacts"]["trace_manifest"]["path"]))
                ref_side = {**_readiness_side(ref_b["comparison_identity"], ref_bindings, pre["role_applicability_plan"],
                                              ref_roles["roles"], ref_tm["trace_fields"], True),
                            "reference_bundle_id": ref_b["reference_bundle_id"], "reference_bundle_sha256": reference_bundle_digest(ref_b)}
            right = loaded[arm_id]
            require(np.array_equal(left["source_idx"], right["source_idx"]) and np.array_equal(left["target_eV"], right["target_eV"]), "Strict comparison predictions/targets are not aligned")
            cached = (_paired_cache or {}).get(arm_id, {})
            paired = cached.get("paired", {})
            if not (cached.get("reference_id") == ref_key
                    and cached.get("hashes") == (left["hashes"], right["hashes"])
                    and paired.get("n_bootstrap") == 2000 and paired.get("seed") == 42
                    and paired.get("threshold_eV") == 0.003
                    and paired.get("noninferiority_margin_eV") == 0.0005
                    and str(paired.get("ci_method", "")).startswith("block_widest")):
                paired = _compare_paired_errors(np.abs(left["prediction_eV"] - left["target_eV"]),
                    np.abs(right["prediction_eV"] - right["target_eV"]), n_bootstrap=2000, seed=42, rows=left["source_idx"])
            paired_ref = publish(arm_id, "paired_analysis.json", paired)
            sides[arm_id]["artifacts"]["paired_analysis"] = "complete"
            sides[arm_id]["artifact_bindings"]["paired_analysis"] = binding(paired_ref)
            comparison = _comparison_owner.assess_comparison_readiness(candidate_id=package["evidence"]["evidence_id"], candidate=sides[arm_id],
                reference_id=ref_eid, reference=ref_side, **scopes[arm_id])
            validate_comparison_readiness(comparison, evidence_verifier=lambda pointer, sha: verify_bound_artifact(root, pointer, sha))
            comparisons[arm_id] = comparison
            comparison_ref = publish(arm_id, "comparison_readiness.json", comparison)
            if not comparison["strict_ready"] and (package["requested_outcome"] != "INCONCLUSIVE"
                    or set(comparison["blocker_codes"]) != {"SCIENTIFIC_CONTRACT_MISMATCH"}
                    or set(comparison["mismatched_fields"]) - set(comparison["declared_intervention_fields"]) != {"runtime_certificate_scope"}):
                raise ValueError("Strict comparison remains blocked: " + repr(comparison["blocker_codes"]))
            package["comparison_readiness_ref"] = comparison_ref
            package["artifact_hashes"][comparison_ref] = file_digest(root / comparison_ref)
        else:
            arm_bundle_ref = bundle_ref
        package["artifact_hashes"][arm_bundle_ref] = file_digest(_common_paths.bound_artifact_path(root, arm_bundle_ref))
        if package["trace_manifest"].get("reference_id") is not None:
            eligible = arm_id == reference_id or comparisons[arm_id]["strict_ready"]
            package["trace_manifest"]["backtest_eligibility"] = {"eligible": eligible,
                "exclusion_reasons": [] if eligible else comparisons[arm_id]["blocker_codes"]}
        if arm_id in finalized:
            previous = (finalized[arm_id] / "finalization.json").relative_to(root).as_posix()
            package["supersedes_finalization_ref"] = previous
            package["artifact_hashes"][previous] = file_digest(root / previous)
        terminal_ref = publish(arm_id, "qualified_terminal.json", package)
        qualified[arm_id] = {**locations[arm_id], "terminal": terminal_ref,
            "trace": package["trace_manifest"]["trace_artifact_ref"]}
    return {"locations": qualified, "comparisons": comparisons, "reference_bundle_ref": bundle_ref,
        "directory": str(directory), "qualification_adapter_sha256": adapter_sha256}
