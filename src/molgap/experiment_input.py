"""Human scientific configuration compiled through existing declaration owners.

This resolver never synthesizes hypotheses, authorizations or accepted references.
It freezes normal JSON through existing canonical parsers; old --spec is intact.
"""
from pathlib import Path
from time import perf_counter
import json
import re
from uuid import uuid4

from .common.io import _safe_local, publish_immutable_bytes
from .common.paths import MachinePaths, validate_relative_path
from .common.wire import canonical_fingerprint
from .family_training_recipe import optimizer_identity
from .common.spec import _object, _identifier, _unique_object
from .experiment_launch_config import ALLOCATION_OPTION_FIELDS
from .experiment_spec import ExperimentSpec
from .research_memory.paths import repo_local_path


def _read(path):
    path = Path(path).absolute()
    _safe_local(path)
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def resolve_experiment_input(path, repo_root):
    """Resolve references, not host defaults; no RML publication or network IO."""
    root = Path(repo_root).absolute()
    _safe_local(root)
    value = _read(path)
    if type(value) is dict and value.get("format") == "molgap-scientific-experiment-v1":
        value = _with_mechanical_defaults(value, root)
        existing = _existing_scientific_input(value, root)
        return existing if existing is not None else _compile_scientific_input(path, root, value)
    _object(value,"format spec_ref workflow_ref machine_profile authority_ref monitor_paths attempt_id","experiment input")
    if value["format"] != "molgap-experiment-input-v1":
        raise ValueError("Unknown editable experiment input")
    _identifier(value["attempt_id"],"attempt_id")
    for name in ("spec_ref","workflow_ref","authority_ref"):
        validate_relative_path(value[name])
    spec = ExperimentSpec(_read(repo_local_path(root,value["spec_ref"])))
    plan = _read(repo_local_path(root,value["workflow_ref"]))
    if type(plan) is not dict or plan.get("spec_identity") != spec.identity:
        raise ValueError("Editable input workflow differs from its scientific declaration")
    if (type(value["monitor_paths"]) is not list or not value["monitor_paths"] or
            any(type(p) is not str for p in value["monitor_paths"]) or
            len(value["monitor_paths"]) != len(set(value["monitor_paths"]))):
        raise ValueError("Existing owner monitor pointers must be explicit and unique")
    for pointer in value["monitor_paths"]:
        validate_relative_path(pointer)
    paths = MachinePaths.from_file(value["machine_profile"]).outside_checkout(root)
    authority = repo_local_path(root,value["authority_ref"])
    _safe_local(authority)
    if not authority.is_file():
        raise ValueError("Existing authority reference is missing; no authorization is inferred")
    # New preparations use one tracked distribution boundary. Preserve explicit
    # scientific/authority records from the old declaration, never old per-model
    # Python lists. The old --prepared and --spec paths keep their old formats.
    if "source_files" in plan:
        if "source_profile" in plan or "source_records" in plan:
            raise ValueError("Ambiguous legacy and runtime source fields")
        if type(plan["source_files"]) is not list or any(type(p) is not str for p in plan["source_files"]):
            raise ValueError("Invalid legacy source list")
        records = [p for p in plan.pop("source_files") if not p.endswith(".py")]
        plan.update(source_profile="runtime-v1",source_records=records)
    if (plan.get("source_profile") != "runtime-v1" or type(plan.get("source_records")) is not list
            or any(type(p) is not str for p in plan["source_records"])):
        raise ValueError("New editable workflow requires the fixed runtime source profile")
    plan["source_records"] = sorted(set([*plan["source_records"],value["authority_ref"]]))
    return value,spec,plan,paths


_KAGGLE_T4X2 = {"name": "kaggle", "accelerator": "NvidiaTeslaT4", "device_count": 2, "cpu_cores": 4,
                "memory_gib": 29, "atomic_checkpoints": True, "retrievable_chunks": True}
_FIXED_KAGGLE_MOUNTS = {
    "pcqm_fixed_100k_v1/manifest.json": "pcqm4mv2-ogb-fixed-100k-v1",
    "pcqm_fixed_500k_v1/manifest.json": "pcqm4mv2-ogb-fixed-500k-scnet-v1",
}


def _with_mechanical_defaults(value, root):
    """Fill only pointers fixed by the experiment directory; explicit values win.

    Scientific fields (question, arms, addons, authority, budget) are never defaulted.
    "submit" (where a platform adapter submits) is not part of the frozen input, so adding it never changes a frozen run's identity.
    """
    result = {k: v for k, v in value.items() if k != "submit"}
    if type(result.get("experiment_id")) is not str:
        return result
    _identifier(result["experiment_id"], "experiment_id")
    folder = "experiments/" + result["experiment_id"] + "/"
    result.setdefault("monitor_paths", [folder + "STATUS.md"])
    for key, name in (("role_ref", "protocol.md"), ("decision_ref", "decision.md")):
        if key not in result and repo_local_path(root, folder + name).is_file():
            result[key] = folder + name
    return result


def _derived_kaggle(value, authority, manifests):
    """Kaggle mount names from account and experiment ID; the fixed dataset is only referenced."""
    account = authority.get("account")
    if type(account) is not str:
        raise ValueError("A derived Kaggle platform requires authority.account")
    if len(manifests) != 1 or not manifests <= _FIXED_KAGGLE_MOUNTS.keys():
        raise ValueError("A derived Kaggle platform requires the fixed 100K or 500K mount; supply platform explicitly")
    data_slug = _FIXED_KAGGLE_MOUNTS[next(iter(manifests))]
    stem = value["experiment_id"].removeprefix("pcqm_").replace("_", "-")
    words = ["MolGap", *(w.upper() if any(c.isdigit() for c in w) else w.capitalize() for w in stem.split("-")), "S42"]
    source = account + "/" + stem + "-src"
    kaggle = {"account": account, "kernel": account + "/molgap-" + stem + "-s42", "title": " ".join(words),
              "datasets": [source, account + "/" + data_slug], "source_dataset": source,
              "accelerator": "NvidiaTeslaT4"}
    kaggle.update({k: authority[k] for k in ALLOCATION_OPTION_FIELDS if k in authority})
    return kaggle


def _derived_policy(question, protocol_digest):
    """Candidate research-action policy in the shape of the registered ones; no approval."""
    return {"schema": "molgap-policy-v1", "policy_id": question.policy_id, "version": "1",
        "policy_type": "research_action", "status": "candidate",
        "required_observable_fields": ["user_requested_scope_reviewed"], "observation_point": None,
        "comparability_selector": {"scientific_contract": question.policy_id},
        "action_rule": {"action": question.action, "field": "user_requested_scope_reviewed",
                        "operator": "eq", "threshold": 1},
        "borderline_action": "NO_TRAIN", "early_stop_rule": None, "promotion_rule": None,
        "cost_model": {"kind": "measured_only", "assumptions": []},
        "approval": {"approved_by": None, "approved_at": None, "authority_ref": None},
        "created_from_source_digest": protocol_digest}


def _existing_scientific_input(value, root):
    """Identify a frozen run before touching any development-time input."""
    for key in ("experiment_id", "logical_run_id", "attempt_id"):
        _identifier(value.get(key), key)
    paths = MachinePaths.from_file(value["machine_profile"]).outside_checkout(root)
    frozen = paths.run_directory(value["logical_run_id"], value["attempt_id"]) / "inputs"
    _safe_local(frozen)
    if not frozen.exists() or not any(frozen.iterdir()):
        return None
    # An incomplete original freeze cannot be safely replaced by today's HEAD.
    binding = _read(frozen / "input_binding.json")
    if binding.get("format") != value["format"] or binding.get("input_identity") != canonical_fingerprint(value):
        raise ValueError("Frozen scientific input changed; create an explicit new run instead of overwriting")
    try:
        spec = ExperimentSpec(_read(frozen / "experiment_spec.json"))
        plan = _read(frozen / "workflow_plan.json")
    except FileNotFoundError as error:
        raise ValueError("Original frozen inputs are incomplete; reconcile the original freeze") from error
    _check_frozen_binding(binding, value, spec, plan)
    return value, spec, plan, paths


def _check_frozen_binding(binding, value, spec, plan):
    declaration = spec.to_dict()
    if (binding.get("format") != value["format"] or binding.get("input_identity") != canonical_fingerprint(value)
            or binding.get("spec_identity") != spec.identity
            or binding.get("workflow_identity") != canonical_fingerprint(plan)
            or binding.get("authority_ref") != _authority_reference(value, plan)
            or binding.get("monitor_paths") != value["monitor_paths"]
            or plan.get("spec_identity") != spec.identity
            or (value["format"] == "molgap-scientific-experiment-v1" and (
                declaration["experiment_id"] != value["experiment_id"]
                or declaration["logical_run_id"] != value["logical_run_id"]))):
        raise ValueError("Original frozen run binding changed; refusing overwrite")
    if "source_commit" in binding:
        _commit(binding["source_commit"])


def _authority_reference(value, plan):
    """Resolve inline authority from frozen generated pins, never today's HEAD."""
    if "authority_ref" in value:
        return value["authority_ref"]
    from .experiment_launch import canonical_json
    import hashlib
    digest = hashlib.sha256(canonical_json(value["authority"]).encode()).hexdigest()
    matches = [name for name, pin in plan.get("generated_records", {}).items()
               if name.endswith("/authority.json") and pin == digest]
    if len(matches) != 1:
        raise ValueError("Frozen inline authority binding is missing or ambiguous")
    validate_relative_path(matches[0])
    return matches[0]


def _commit(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is None:
        raise ValueError("Missing or invalid original source commit")
    return value


def _bound_source_commit(run, spec, root):
    """Read new pins, or recover legacy pins from original retained artifacts."""
    binding = _read(run / "inputs/input_binding.json")
    if "source_commit" in binding:
        return _commit(binding["source_commit"])
    package = run / "prepared/package"
    _safe_local(package)
    if package.exists():
        from .experiment_package import verify_experiment_source_package
        manifest = verify_experiment_source_package(package)
        if manifest["spec_identity"] != spec.identity:
            raise ValueError("Original source package differs from frozen Spec")
        return _commit(manifest["source_commit"])
    from .research_memory.trace import file_digest
    commits = set()
    for entry in spec.to_dict()["prospective"]["arms"]:
        path = repo_local_path(root, entry["plan_spec_ref"])
        if file_digest(path) != entry["plan_spec_sha256"]:
            raise ValueError("Original prospective input bytes changed")
        commits.add(_commit(_read(path)["trajectory"]["state_at_start"]["source_commit"]))
    if len(commits) != 1:
        raise ValueError("Original prospective inputs do not bind one source commit")
    return commits.pop()


def _compile_scientific_input(path, root, value):
    """Compile declarations, not permission, reference acceptance or trainer code.

    The existing recipe fixes data, sampler, budget, selection and runtime. Only
    catalog addons and typed optimizer/EMA parameters are editable in this version.
    Derived JSON is explicitly separate from committed executable source.
    """
    from copy import deepcopy
    from dataclasses import replace
    import hashlib
    import math
    from .common.declarations import ExecutionQuestion, ExecutionProfile, build_execution_proposal
    from .comparison_readiness import assess_comparison_prelaunch, validate_reference_bundle, validate_target_transform_asset
    from .experiment_execution import build_addon_declaration, build_family_recipe, training_adapter
    from .experiment_launch import canonical_json
    from .experiment_source_inventory import runtime_source_files
    from .experiment_spec import FAMILIES, SCHEMA_VERSION_V2, TERMINAL_PROTOCOL
    from .family_training_runner import INTERFACES, read_recipe, family_arm_bindings, comparison_objective_identity
    from .v4_bundle import _assert_clean_paths, _payload, committed_payloads
    from .research_memory.trace import file_digest

    optional = {"shared", "same_run", "retry_of"} & set(value)
    declaration_fields = []
    derive_kaggle = not {"platform", "platform_ref"} & set(value)
    for name in ("authority", "platform"):
        selected = {name, name + "_ref"} & set(value)
        if name == "platform" and derive_kaggle:
            continue
        if len(selected) != 1 or (name in selected and type(value[name]) is not dict):
            raise ValueError("Supply exactly one explicit " + name + " or " + name + "_ref")
        declaration_fields.extend(selected)
    _object(value, "format experiment_id logical_run_id attempt_id machine_profile monitor_paths "
            "timestamp question profile role_ref decision_ref arms seeds " +
            " ".join([*optional, *declaration_fields]), "scientific input")
    from .common.declarations import run_version
    run_version(value["attempt_id"])
    for key in ("experiment_id", "logical_run_id", "attempt_id"):
        _identifier(value[key], key)
    if value["seeds"] != [42] or any(type(s) is not int for s in value["seeds"]):
        raise ValueError("Scientific input supports one paired seed 42; no seed expansion")
    if (type(value["monitor_paths"]) is not list or not value["monitor_paths"] or
            len(value["monitor_paths"]) != len(set(value["monitor_paths"]))):
        raise ValueError("Existing owner monitor pointers must be explicit and unique")
    for pointer in value["monitor_paths"]:
        validate_relative_path(pointer)
    paths = MachinePaths.from_file(value["machine_profile"]).outside_checkout(root)
    records = set()
    def local(name, *, packaged=True):
        validate_relative_path(name)
        result = repo_local_path(root, name)
        _safe_local(result)
        if not result.is_file():
            raise FileNotFoundError(name)
        if packaged:
            records.add(name)
        return result
    def pin(name, *, packaged=True):
        return {"path": name, "sha256": file_digest(local(name, packaged=packaged))}
    def retained(pointer):
        _object(pointer, "path sha256", "retained reference")
        if pin(pointer["path"]) != pointer:
            raise ValueError("Retained reference bytes changed")
        return _read(local(pointer["path"]))

    config_path = Path(path).absolute()
    _safe_local(config_path)
    config_name = config_path.relative_to(root).as_posix()
    local(config_name)
    input_sha = hashlib.sha256(_payload(config_path)).hexdigest()
    from .experiment_package import _git
    initial_commit = _commit(_git(root, "rev-parse", "HEAD").decode().strip())
    prefix = f"experiments/{value['experiment_id']}/generated/" + canonical_fingerprint({
        "input": input_sha, "commit": initial_commit})
    authority_ref = value.get("authority_ref", prefix + "/authority.json")
    authority = _read(local(authority_ref)) if "authority_ref" in value else deepcopy(value["authority"])
    for key in ("role_ref", "decision_ref"):
        if not local(value[key]).read_bytes().strip():
            raise ValueError("Scientific input requires retained role and decision content")
    platform = ({"platform": dict(_KAGGLE_T4X2), "kaggle": None} if derive_kaggle else
                _read(local(value["platform_ref"])) if "platform_ref" in value else deepcopy(value["platform"]))
    _object(platform, "platform kaggle", "platform input")
    question = ExecutionQuestion(**value["question"])
    from .research_memory.policy import load_policy_registry
    policies = [item for item in load_policy_registry(root) if item["policy_id"] == question.policy_id]
    derived_policy = None
    if not policies and question.policy_id == value["experiment_id"].replace("_", "-"):
        from .research_memory.policy import validate_policy
        derived_policy = validate_policy(_derived_policy(question, file_digest(local(value["role_ref"]))))
        policies = [derived_policy]
    if len(policies) != 1:
        raise ValueError("Scientific policy ID must identify one registered version")
    policy_version = policies[0]["version"]
    profile = ExecutionProfile(**value["profile"])
    if platform["platform"]["name"] != "kaggle" or profile.platform != "kaggle":
        raise ValueError("Scientific preparation requires the existing Kaggle workflow adapter")
    if type(value["arms"]) is not list or not 1 <= len(value["arms"]) <= 2:
        raise ValueError("One T4x2 slot supports one or two independent arms")
    arm_override_fields = {"arm_id", "model", "recipe_ref", "data_ref", "initial_state_ref", "preset_ref",
                           "training", "reference_ref", "purpose"}
    for item in value["arms"]:
        if type(item) is not dict or "arm_id" not in item or set(item) - arm_override_fields:
            raise ValueError("Scientific arm entries must be objects with a supported arm_id override")
        _identifier(item["arm_id"], "arm_id")
    shared = value.get("shared", {})
    if type(shared) is not dict or set(shared) - {
            "model", "recipe_ref", "data_ref", "initial_state_ref", "training", "reference_ref", "purpose", "preset_ref"}:
        raise ValueError("Unsupported shared scientific arm fields")
    items = [{**deepcopy(shared), **item} for item in value["arms"]]
    arm_ids = [a["arm_id"] for a in items]
    if len(set(arm_ids)) != len(arm_ids):
        raise ValueError("Duplicate scientific arm")
    budget = authority.get("allocated_t4_hours_ceiling")
    if (authority.get("user_authorized") is not True or type(budget) not in (int, float)
            or not math.isfinite(budget) or budget <= 0 or authority.get("arms") != arm_ids
            or authority.get("seeds") != [42]):
        raise ValueError("Existing authority does not cover exactly these arms, seed and positive ceiling")
    presets = {}
    for index, item in enumerate(items):
        if "preset_ref" in item:
            from .experiment_presets import expand_baseline_preset
            items[index], presets[item["arm_id"]] = expand_baseline_preset(item, read_local=local)
    pair = value.get("same_run")
    if pair is not None:
        pair = deepcopy(pair)
        if type(pair) is not dict:
            raise ValueError("Same-run declaration must be an object")
        if "target_manifest_ref" not in pair:
            targets = [presets[arm]["target_manifest"] for arm in arm_ids if arm in presets]
            if len(targets) != len(items) or any(target != targets[0] for target in targets):
                raise ValueError("Same-run target requires one explicit pin shared by every arm preset")
            pair["target_manifest_ref"] = targets[0]["path"]
        _object(pair, "reference_arm_id target_manifest_ref", "same_run")
        if len(items) != 2 or pair["reference_arm_id"] not in arm_ids:
            raise ValueError("Same-run comparison requires one reference and one candidate")
        if authority.get("same_run_reference_arm_id") != pair["reference_arm_id"]:
            raise ValueError("Authority must explicitly release the same-run reference arm")
        target_pin = pin(pair["target_manifest_ref"])
        if any(preset["target_manifest"] != target_pin for preset in presets.values()):
            raise ValueError("Same-run target differs from its frozen baseline preset")
    retry = value.get("retry_of")
    if value["attempt_id"] != "v1":
        _object(retry, "logical_run_id attempt_id spec_identity decision_ref", "retry_of")
        run_version(retry["attempt_id"])
        if (authority.get("retry_of") != retry or value["attempt_id"] not in authority.get("attempt_ids", [])
                or int(value["attempt_id"][1:]) <= int(retry["attempt_id"][1:])):
            raise ValueError("Retry requires explicit attempt and predecessor authority")
        predecessor = paths.run_directory(retry["logical_run_id"], retry["attempt_id"])
        previous_spec = ExperimentSpec(_read(predecessor / "inputs/experiment_spec.json"))
        if previous_spec.identity != retry["spec_identity"]:
            raise ValueError("Retry predecessor differs from the frozen Spec")
        disposition = _read(local(retry["decision_ref"]))
        if (disposition.get("retry_authorized") is not True or disposition.get("retry_of") != {
                k: retry[k] for k in ("logical_run_id", "attempt_id", "spec_identity")}
                or disposition.get("remote_state") not in {"COMPLETE", "ERROR", "CANCELLED", "NOT_SUBMITTED"}
                or not disposition.get("evidence_ref")):
            raise ValueError("Retry requires a reconciled terminal disposition with evidence")
        local(disposition["evidence_ref"])
        journal_path = predecessor / "operations/submission_state.json"
        journal = _read(journal_path) if journal_path.exists() else None
        if disposition["remote_state"] == "NOT_SUBMITTED":
            if journal is not None and journal.get("phase") != "NEW":
                raise ValueError("Retry predecessor has unreconciled platform effects")
            prepared = predecessor / "prepared"
            if prepared.exists():
                report_path = prepared / "workflow_report.json"
                if not report_path.is_file():
                    raise ValueError("Retry predecessor workflow publication state is unknown")
                report = _read(report_path)
                if (report.get("format") != "molgap-workflow-preparation-v1"
                        or report.get("spec_identity") != previous_spec.identity
                        or report.get("status") not in {"ERROR_BEFORE_PUBLICATION", "BLOCKED"}
                        or report.get("submitted") is not False
                        or report.get("prospective_published") is not False
                        or report.get("publication_intent") is not False):
                    raise ValueError("Retry predecessor workflow publication state is unknown or published")
        else:
            if journal is None or journal.get("phase") != "BOUND":
                raise ValueError("Retry predecessor has unreconciled platform effects")
            observed = _read(predecessor / "operations/scheduler_observation.json")
            response = journal.get("kernel_response", {})
            if (str(observed.get("status", "")).upper() != disposition["remote_state"]
                    or observed.get("kernel") != response.get("kernel")
                    or observed.get("version") != response.get("version_number")):
                raise ValueError("Retry predecessor terminal observation differs from its exact job")
    elif retry is not None:
        raise ValueError("A retry must use a new attempt version")
    compiled, data_specs, dataset_manifests, selected_manifests = [], set(), {}, set()
    for item in items:
        preset = presets.get(item["arm_id"])
        _object(item, "arm_id model recipe_ref data_ref initial_state_ref training purpose" +
                ("" if pair is not None else " reference_ref"), "scientific arm")
        _identifier(item["arm_id"], "arm_id")
        _object(item["model"], "family version addons", "model")
        family = (item["model"]["family"], item["model"]["version"])
        if family not in {("neural_atom_k1", "3"), ("gptrans_t", "2")}:
            raise ValueError("Scientific compiler supports reviewed shared K1/3 and GPTrans/2 only")
        record, baseline = read_recipe(local(item["recipe_ref"]))
        if preset is not None and baseline.initialization_sha256 != preset["initialization_state_sha256"]:
            raise ValueError("Preset initialization differs from its frozen recipe")
        from .family_training_data import resolve_training_manifest
        dataset_manifests[item["arm_id"]] = str(resolve_training_manifest(paths.data_root, baseline.dataset))
        selected_manifests.add(baseline.dataset.manifest)
        if INTERFACES.get(baseline.family) != family or baseline.seed != 42 or not baseline.dataset.development:
            raise ValueError("Frozen screen recipe does not match model, seed or development contract")
        _object(item["data_ref"], "spec_ref arm_id", "data_ref")
        data_specs.add(item["data_ref"]["spec_ref"])
        source_spec = ExperimentSpec(_read(local(item["data_ref"]["spec_ref"])))
        source = source_spec.to_dict()
        previous = next((a for a in source["arms"] if a["arm_id"] == item["data_ref"]["arm_id"]), None)
        recipe_bytes = _payload(local(item["recipe_ref"]))
        if (previous is None or previous["family"] != {"name": family[0], "version": family[1]}
                or previous["training"]["recipe"]["sha256"] != hashlib.sha256(recipe_bytes).hexdigest()
                or previous["data"]["dataset"]["sha256"] != baseline.dataset.manifest_sha256
                or previous["initialization"] != {"kind": "frozen_state", "seed": 42,
                                                   "state_sha256": baseline.initialization_sha256}
                or training_adapter(previous).mode(previous) != baseline.mode
                or (baseline.mode == "composed" and list(baseline.addons) != previous["addons"])):
            raise ValueError("Frozen data declaration, initialization and reference recipe differ")
        roles = {r["role"]: r for r in previous["data"]["roles"]}
        if set(roles) != {"train", "development"} or any(
                record[r + "_role_identity"] != roles[r]["usage_sha256"] for r in roles):
            raise ValueError("Frozen data role usage differs from reference recipe")
        editable_training = {"learning_rate", "weight_decay", "no_decay_modules", "ema_decay", "auxiliary_ema_decays", "optimizer"}
        if type(item["training"]) is not dict or set(item["training"]) - editable_training:
            raise ValueError("Unsupported training parameter override")
        training_overrides = dict(item["training"])
        for seq_key in ("no_decay_modules", "auxiliary_ema_decays"):
            if seq_key in training_overrides:
                if type(training_overrides[seq_key]) is not list:
                    raise ValueError(seq_key + " must be a list")
                training_overrides[seq_key] = tuple(training_overrides[seq_key])
        if type(item["model"]["addons"]) is not list:
            raise ValueError("Model addons must be an ordered declaration list")
        addons = []
        for addon in item["model"]["addons"]:
            if type(addon) is str:
                addon = {"name": addon}
            if type(addon) is not dict or "name" not in addon or set(addon) - {"name", "version", "config"}:
                raise ValueError("Addon requires a catalog name and optional version/config")
            addons.append(build_addon_declaration(family, addon["name"], repo_root=root,
                version=addon.get("version", "1"), config=addon.get("config")))
        arm = deepcopy(previous)
        is_reference = pair is not None and item["arm_id"] == pair["reference_arm_id"]
        arm.update(arm_id=item["arm_id"], scientific_role="reference" if is_reference else "candidate", addons=addons,
                   addon_semantics="ordered" if addons else "baseline")
        mode = training_adapter(arm).mode(arm)
        recipe = replace(baseline, mode=mode, addons=tuple(addons) if mode == "composed" else (), **training_overrides)
        bindings = family_arm_bindings(recipe)
        arm["base"] = bindings["base"]
        arm["training"].update({k: bindings[k] for k in ("sampler", "transform", "objective")})
        names = tuple(a["name"] for a in addons)
        selected = names if len(names) > 1 else (names[0] if names else None)
        requirements = record["acceptance_requirements"]
        if preset is not None and preset["target"]["development_target_sha256"] != requirements["target_sha256"]:
            raise ValueError("Preset target manifest differs from its frozen recipe")
        kwargs = dict(configuration=recipe, source_idx_sha256=requirements["source_idx_sha256"],
            target_sha256=requirements["target_sha256"], train_role_identity=record["train_role_identity"],
            development_role_identity=record["development_role_identity"], logging=record.get("logging"))
        if mode == "composed":
            from .family_training_runner import build_screen_recipe
            new_record = build_screen_recipe(mode, family=family, **kwargs)
        else:
            new_record = build_family_recipe(family, addon=selected, **kwargs)
        if "profiling" in record:
            new_record["profiling"] = deepcopy(record["profiling"])
        if "resume_keep_count" in record:
            new_record["resume_keep_count"] = record["resume_keep_count"]
        if "initial_development_check" in record:
            if arm["base"] != previous["base"] or addons != previous["addons"]:
                raise ValueError("Initial predictor guard cannot be inherited by a changed architecture")
            new_record["initial_development_check"] = deepcopy(record["initial_development_check"])
        initial = Path(item["initial_state_ref"])
        initial = initial if initial.is_absolute() else local(item["initial_state_ref"], packaged=False)
        _safe_local(initial.absolute())
        if pair is not None:
            if preset is not None and target_pin != preset["target_manifest"]:
                raise ValueError("Same-run target differs from its frozen baseline preset")
            if is_reference and (item["training"] or addons != previous["addons"]):
                raise ValueError("Same-run reference must retain its frozen recipe and addons")
            target = _read(local(pair["target_manifest_ref"]))
            if target.get("development_target_sha256") != requirements["target_sha256"]:
                raise ValueError("Same-run target manifest differs from the frozen recipe")
            compiled.append((item, arm, new_record, None, None, None, None, [],
                             str(initial.absolute()), source["evidence"]))
            continue
        from .research_memory.paths import bound_artifact_path
        def ext_pin(loc, *, packaged=True):
            if type(loc) is str and loc.startswith("external://"):
                resolved_ext = bound_artifact_path(root, loc)
                _safe_local(resolved_ext)
                if not resolved_ext.is_file(): raise FileNotFoundError(loc)
                return {"path": loc, "sha256": file_digest(resolved_ext)}
            return pin(loc, packaged=packaged)
        if type(item["reference_ref"]) is dict and "bundle_ref" in item["reference_ref"]:
            _object(item["reference_ref"], "bundle_ref comparison_plan", "reference_ref")
            b_rel = item["reference_ref"]["bundle_ref"]
            bundle = validate_reference_bundle(_read(local(b_rel)))
            s_dir = str(Path(b_rel).parent.as_posix())
            qt = _read(local(s_dir + "/qualified_terminal.json"))
            from .research_memory.paths import verify_bound_artifact
            if qt["evidence"]["evidence_id"] != bundle["reference_id"] or b_rel not in qt["artifact_hashes"]:
                raise ValueError("Reference bundle is not bound to its qualified terminal evidence")
            verify_bound_artifact(root, b_rel, qt["artifact_hashes"][b_rel])
            by_name = {a["name"]: a for a in qt["evidence"]["artifacts"]}
            sel_loc, pred_loc = by_name["selected_model"]["locator"], by_name["predictions"]["locator"]
            ref_arts = {"checkpoint": ext_pin(sel_loc, packaged=False), "predictions": ext_pin(pred_loc, packaged=False),
                "prediction_manifest": pin(s_dir + "/prediction_manifest.json")}
            for k, f in (("runtime_certificate", "runtime_certificate_ref"), ("row_manifest", "row_manifest_ref"),
                    ("target_manifest", "target_manifest_ref"), ("trace_manifest", "trace_manifest_ref"),
                    ("role_history", "role_history_ref"), ("target_transform_asset", "target_transform_asset_ref"),
                    ("cost_records", "cost_records_ref"), ("acceptance", "acceptance_ref"), ("decision", "decision_ref")):
                ref_arts[k] = ext_pin(bundle[f])
            if ref_arts["checkpoint"]["sha256"] != bundle["checkpoint_identity"]:
                raise ValueError("Retained checkpoint hash differs from reference bundle")
            for name, expected in (("selected_model", bundle["checkpoint_identity"]),
                    ("predictions", bundle["prediction_manifest"]["prediction_sha256"])):
                artifact = by_name[name]
                if artifact["sha256"] != expected or qt["artifact_hashes"].get(artifact["locator"]) != expected:
                    raise ValueError("Retained artifact differs from qualified terminal evidence")
                verify_bound_artifact(root, artifact["locator"], expected)
            context = item["reference_ref"]["comparison_plan"]
            _object(context, "role_applicability_plan trace_plan runtime_qualification_plan", "comparison_plan")
            if bundle["reference_id"] not in question.reference_ids:
                raise ValueError("Scientific question must explicitly name the retained reference ID")
            reference = {"reference_bundle": pin(b_rel), "reference_artifacts": ref_arts}
            contract_sha = qt["artifact_hashes"].get(bundle["contract_ref"])
            if contract_sha is None:
                raise ValueError("Reference contract has no qualified terminal byte binding")
            verify_bound_artifact(root, bundle["contract_ref"], contract_sha)
            if contract_sha != hashlib.sha256(recipe_bytes).hexdigest():
                raise ValueError("Retained reference bundle contract differs from the frozen baseline recipe")
            if preset is not None and _read(bound_artifact_path(root, ref_arts["target_manifest"]["path"])) != preset["target"]:
                raise ValueError("Retained target differs from its frozen baseline preset")
        else:
            _object(item["reference_ref"], "plan_ref arm_id", "reference_ref")
            reference_plan = _read(local(item["reference_ref"]["plan_ref"]))
            if type(reference_plan) is not dict or reference_plan.get("spec_identity") != source_spec.identity:
                raise ValueError("Retained reference context is not bound to the selected baseline data declaration")
            reference = next((e for e in reference_plan["arms"] if e["arm_id"] == item["reference_ref"]["arm_id"]), None)
            if reference is None:
                raise ValueError("Existing retained reference arm is missing; no baseline is trained")
            if preset is not None and reference["reference_artifacts"]["target_manifest"] != preset["target_manifest"]:
                raise ValueError("Retained target differs from its frozen baseline preset")
            if reference["contract"] != pin(item["recipe_ref"]):
                raise ValueError("Retained reference is not bound to the frozen baseline recipe")
            bundle = validate_reference_bundle(retained(reference["reference_bundle"]))
            context = retained(reference["comparison_prelaunch"])
            for pointer in reference["reference_artifacts"].values():
                if ext_pin(pointer["path"], packaged=False) != pointer:
                    raise ValueError("Retained reference artifact bytes changed")
            if bundle["contract_ref"] != item["recipe_ref"]:
                raise ValueError("Retained comparison identity is incompatible with the shared reference recipe")
        identity = deepcopy(bundle["comparison_identity"])
        transform = validate_target_transform_asset(_read(bound_artifact_path(root, reference["reference_artifacts"]["target_transform_asset"]["path"])))
        if (transform["mean"] != baseline.target_mean_eV or transform["std"] != baseline.target_std_eV
                or transform["ddof"] != 1 or transform["variance_convention"] != "sample"
                or transform["asset_id"] != identity["target_transform_identity"]
                or transform["asset_sha256"] != identity["target_transform_asset_sha256"]):
            raise ValueError("Retained target transform differs from the frozen reference normalization")
        required_identity = {"seed": 42, "precision": "fp32", "physical_batch_per_device": 128,
            "gradient_accumulation_steps": 1, "optimizer_steps": requirements["optimizer_steps"],
            "sample_presentations": requirements["sample_presentations"], "ema_enabled": baseline.ema_decay is not None,
            "evaluation_weight_source": baseline.selection_weights}
        if "bundle_ref" in item["reference_ref"]:
            required_identity.update(
                benchmark_identity=previous["data"]["dataset"]["name"],
                dataset_identity=previous["data"]["dataset"]["sha256"],
                data_role_identity=canonical_fingerprint({"roles": previous["data"]["roles"]}),
                row_membership_identity=canonical_fingerprint({k: v["membership_sha256"] for k, v in roles.items()}),
                row_order_identity=canonical_fingerprint({k: v["row_order_sha256"] for k, v in roles.items()}),
                feature_identity=previous["data"]["feature_sha256"], target_identity=previous["data"]["target"],
                architecture_config_identity=canonical_fingerprint({k: previous[k] for k in ("base", "addons")}),
                schedule_identity=canonical_fingerprint(record["schedule"]),
                loss_identity=comparison_objective_identity(previous, baseline),
                optimizer_identity=optimizer_identity(record),
                optimizer_mode=record["execution_policy"]["optimizer"],
                optimizer_fused=record["execution_policy"]["optimizer"] == "fused-adamw",
                tf32_enabled=record["execution_policy"]["tf32"], deterministic_algorithms=True,
                tail_batch_policy="drop_last" if baseline.drop_last else "keep_last",
                checkpoint_selection_identity=baseline.selection,
                selection_role_identity=record["development_role_identity"],
                evaluation_role_identity=record["development_role_identity"],
                ema_decay=baseline.ema_decay, ema_update_frequency=1 if baseline.ema_decay is not None else None,
                weight_semantics=baseline.selection_weights)
            if "initialization_identity" in identity:
                required_identity["initialization_identity"] = canonical_fingerprint(previous["initialization"])
            predictions = bundle["prediction_manifest"]
            if any(predictions[key] != requirements[key] for key in ("source_idx_sha256", "target_sha256")) or predictions["row_count"] != requirements["development_rows"]:
                raise ValueError("Retained predictions differ from the frozen development contract")
        if any(identity[k] != v for k, v in required_identity.items()):
            raise ValueError("Retained comparison identity is incompatible with the shared reference recipe")
        if any(arm["training"][k] != previous["training"][k] for k in ("sampler", "transform")):
            raise ValueError("Scientific compilation cannot silently change frozen sampler or normalization")
        changed = []
        if (recipe.learning_rate, recipe.weight_decay, recipe.no_decay_modules, recipe.optimizer) != (
                baseline.learning_rate, baseline.weight_decay, baseline.no_decay_modules, baseline.optimizer):
            identity["optimizer_identity"] = optimizer_identity(new_record)
            changed.append("optimizer_identity")
        if recipe.optimizer != baseline.optimizer:
            identity["optimizer_mode"] = recipe.execution_policy["optimizer"]
            changed.append("optimizer_mode")
        if recipe.ema_decay != baseline.ema_decay:
            identity.update(ema_enabled=recipe.ema_decay is not None, ema_decay=recipe.ema_decay,
                ema_update_frequency=1 if recipe.ema_decay is not None else None,
                weight_semantics=recipe.selection_weights, evaluation_weight_source=recipe.selection_weights)
            changed.extend(k for k in ("ema_enabled", "ema_decay", "ema_update_frequency", "weight_semantics", "evaluation_weight_source")
                           if identity[k] != bundle["comparison_identity"][k])
        if arm["base"] != previous["base"] or addons != previous["addons"]:
            identity["architecture_config_identity"] = canonical_fingerprint({"base": arm["base"], "addons": addons})
            changed.append("architecture_config_identity")
        # Reference/composed use the identical default normalized-Gap update.
        # The recipe owner's mode-tagged digest is still preserved in the Spec;
        # that label alone is not a changed scientific loss. Never alias an
        # unverified historical digest or a mode with a different objective.
        if comparison_objective_identity(arm, recipe) != comparison_objective_identity(previous, baseline):
            identity["loss_identity"] = arm["training"]["objective"]["sha256"]
            changed.append("loss_identity")
        if not changed:
            raise ValueError("Scientific candidate has no change from the retained reference")
        compiled.append((item, arm, new_record, reference, bundle, context, identity, changed, str(initial.absolute()), source["evidence"]))

    if derive_kaggle:
        platform["kaggle"] = _derived_kaggle(value, authority, selected_manifests)
    if pair is not None:
        from .experiment_family_workflow import same_run_comparison_scope, validate_initialization_peer
        reference = next(row for row in compiled if row[1]["arm_id"] == pair["reference_arm_id"])
        for row in compiled:
            if row is reference:
                continue
            changed = []
            if any(row[2].get(key) != reference[2].get(key) for key in ("learning_rate", "weight_decay", "no_decay_modules", "optimizer")):
                changed.append("optimizer_identity")
            if row[2]["execution_policy"]["optimizer"] != reference[2]["execution_policy"]["optimizer"]:
                changed.append("optimizer_mode")
            if row[2].get("ema_decay") != reference[2].get("ema_decay"):
                changed.append("ema_decay")
            if any(row[1][key] != reference[1][key] for key in ("base", "addons")):
                changed.append("architecture_config_identity")
            if row[1]["initialization"] != reference[1]["initialization"]:
                changed.append("initialization_identity")
            if comparison_objective_identity(row[1], row[2]) != comparison_objective_identity(reference[1], reference[2]):
                changed.append("loss_identity")
            scope = same_run_comparison_scope(value, row[1]["arm_id"], pair["reference_arm_id"],
                                              declared_fields=changed)
            if scope["experiment_purpose"] == "initialization_comparison":
                if len(compiled) != 2:
                    raise ValueError("Initialization comparison requires one exact same-run pair")
                validate_initialization_peer(row[1], reference[1], row[2], reference[2])

    # Commit only human/source inputs. Never require committing machine envelopes.
    # The selected data/roles are copied into this package's canonical Spec.
    # A baseline experiment_spec.json is a committed compilation input, not a
    # second package sidecar; preserve the existing reserved-name boundary.
    selected_sources = sorted(set(runtime_source_files(root, sorted(records - data_specs))) | data_specs)
    commit = _assert_clean_paths(root, selected_sources)
    if commit != initial_commit:
        raise ValueError("Scientific source HEAD changed during compilation")
    committed = committed_payloads(root, commit, selected_sources)
    if any(_payload(root / n) != committed[n] for n in selected_sources):
        raise ValueError("Scientific source differs from committed bytes")
    generated, arms, prospective, acceptance, jobs = {}, [], [], [], []
    def derive(name, payload):
        raw = canonical_json(payload).encode()
        generated[name] = raw
        return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}
    if "authority" in value:
        derive(authority_ref, authority)
    for device, (item, arm, recipe, reference, bundle, context, identity, changed, initial, evidence) in enumerate(compiled):
        arm_id = arm["arm_id"]
        recipe_pin = derive(prefix + "/" + arm_id + "/recipe.json", recipe)
        arm["training"]["recipe"] = {"name": FAMILIES[(arm["family"]["name"], arm["family"]["version"])].recipe,
                                     "version": "1", "sha256": recipe_pin["sha256"]}
        prelaunch = None if pair is not None else assess_comparison_prelaunch(candidate_id=arm_id,
            candidate_plan={"comparison_identity": identity, "source_config_status": "frozen", "source_commit_or_archive": commit},
            reference_id=bundle["reference_id"], reference_bundle=bundle, experiment_purpose=item["purpose"],
            intervention_group_id=question.changed_mechanism, declared_intervention_fields=changed,
            **{k: context[k] for k in ("role_applicability_plan", "trace_plan", "runtime_qualification_plan")})
        if prelaunch is not None and not prelaunch["prelaunch_ready"]:
            raise ValueError("Scientific change is not a comparable declared intervention")
        comparison_pin = (derive(prefix + "/" + arm_id + "/comparison_prelaunch.json", prelaunch)
                          if prelaunch is not None else None)
        attempt_suffix = "" if value["attempt_id"] == "v1" else "-" + value["attempt_id"]
        tid = "T-" + value["logical_run_id"] + attempt_suffix + "-" + arm_id
        proposal = build_execution_proposal(question=question, arm=arm, trajectory_id=tid, source_commit=commit,
            run=value["logical_run_id"], version=value["attempt_id"], contract_ref=recipe_pin["path"],
            contract_refs=[recipe_pin["path"], item["data_ref"]["spec_ref"], config_name],
            authority_ref=authority_ref, role_ref=value["role_ref"], decision_ref=value["decision_ref"],
            timestamp=value["timestamp"], profile=profile, action_type="training")
        proposal["decision_state"]["policy_version"] = policy_version
        if pair is not None:
            attempt = value["logical_run_id"] + "-" + value["attempt_id"]
            proposal["trajectory"]["actions"][0]["attempt_ids"] = [attempt]
            for cost in proposal["costs"]:
                cost["attempt_id"] = attempt
        proposal_pin = derive(prefix + "/" + arm_id + "/plan_input.json", proposal)
        prospective.append({"arm_id": arm_id, "trajectory_id": tid, "plan_spec_ref": proposal_pin["path"],
            "plan_spec_sha256": proposal_pin["sha256"],
            "output": f"experiments/{value['experiment_id']}/runs/{value['logical_run_id']}{attempt_suffix}/prospective/{arm_id}"})
        arms.append(arm)
        acceptance.append({"arm_id": arm_id, "adapter": training_adapter(arm).artifact_adapter,
            "expected": recipe["acceptance_requirements"], "contract": recipe_pin,
            **({"target_manifest": target_pin} if pair is not None else {
                "comparison_prelaunch": comparison_pin, "reference_bundle": reference["reference_bundle"],
                "reference_artifacts": reference["reference_artifacts"]})})
        jobs.append({"arm_id": arm_id, "device": device, "recipe": recipe_pin["path"], "initial_state": initial})
    if any(c[-1] != compiled[0][-1] for c in compiled):
        raise ValueError("Scientific arms must share the existing V5 evidence policy")
    spec = ExperimentSpec({"schema_version": SCHEMA_VERSION_V2, "experiment_id": value["experiment_id"],
        "logical_run_id": value["logical_run_id"], "arms": arms, "platform": platform["platform"],
        "prospective": {"arms": prospective, **({"same_run_replay": {
            "reference_arm_id": pair["reference_arm_id"],
            "candidate_arm_ids": [a for a in arm_ids if a != pair["reference_arm_id"]]}} if pair is not None else {})},
        "evidence": evidence, "terminal_protocol": TERMINAL_PROTOCOL})
    acceptance_pin = derive(prefix + "/acceptance_plan.json", {"format": (
        "molgap-family-same-run-acceptance-plan-v1" if pair is not None else "molgap-family-acceptance-plan-v1"),
        "spec_identity": spec.identity, "arms": acceptance,
        **({"comparison_source": {"path": config_name, "sha256": input_sha}}
           if pair is not None and any(item[0]["purpose"] != "architecture_comparison" for item in compiled)
           else {})})
    plan = {"format": "molgap-experiment-workflow-v1", "spec_identity": spec.identity, "arms": jobs,
        "acceptance_plan": acceptance_pin["path"], "kaggle": platform["kaggle"], "source_profile": "runtime-v1",
        "dataset_manifests": dataset_manifests,
        "source_records": sorted(records - data_specs), "generated_records": {n: hashlib.sha256(b).hexdigest() for n, b in generated.items()},
        "configuration_source": {"path": config_name, "sha256": input_sha, "compiler": value["format"]}}
    # Validate every schema before making immutable, regenerable metadata visible.
    from .kaggle_workflow import validate_plan
    validate_plan(spec, plan["kaggle"])
    if (_assert_clean_paths(root, selected_sources) != commit or
            any(_payload(root / n) != committed[n] for n in selected_sources)):
        raise ValueError("Scientific source HEAD changed during compilation")
    for name, raw in generated.items():
        publish_immutable_bytes(repo_local_path(root, name), raw)
    if derived_policy is not None:
        publish_immutable_bytes(repo_local_path(root, "research_memory/policies/" + question.policy_id + ".1.json"),
                                (json.dumps(derived_policy, indent=2) + "\n").encode())
    return value, spec, plan, paths


def freeze_experiment_input(path, repo_root):
    """Idempotent local freeze; one run/attempt directory outside the worktree."""
    value,spec,plan,paths = resolve_experiment_input(path,repo_root)
    return _freeze(value,spec,plan,paths,repo_root=repo_root)


def locate_run(profile, repo_root, run_id, attempt_id, *, _verification=None):
    """Read the original frozen run by ID; never create a run or infer artifacts."""
    from .experiment_launch import read_launch_receipt
    from .experiment_package import _PackageVerification, verify_experiment_source_package
    from .research_memory.trace import file_digest
    paths=MachinePaths.from_file(profile).outside_checkout(repo_root)
    run=paths.run_directory(run_id,attempt_id)
    inputs=run/"inputs"
    binding=_read(inputs/"input_binding.json")
    spec=ExperimentSpec.from_frozen_json((inputs/"experiment_spec.json").read_text(encoding="utf-8"))
    plan=_read(inputs/"workflow_plan.json")
    if type(binding) is not dict or type(plan) is not dict:
        raise ValueError("Original frozen run records must be objects")
    from .common.spec import _digest
    if binding.get("format") not in {"molgap-experiment-input-v1", "molgap-scientific-experiment-v1"}:
        raise ValueError("Unknown original frozen input binding")
    _digest(binding.get("input_identity"), "original input identity")
    validate_relative_path(binding.get("authority_ref"))
    monitors=binding.get("monitor_paths")
    if (type(monitors) is not list or not monitors or any(type(p) is not str for p in monitors)
            or len(monitors) != len(set(monitors))):
        raise ValueError("Original frozen monitor bindings changed")
    for pointer in monitors:
        validate_relative_path(pointer)
    if (spec.to_dict()["logical_run_id"] != run_id or spec.identity != binding.get("spec_identity")
            or plan.get("spec_identity") != spec.identity
            or canonical_fingerprint(plan) != binding.get("workflow_identity")):
        raise ValueError("Original frozen run binding changed")
    package=run/"prepared/package"
    verification=_verification or _PackageVerification()
    manifest=(verify_experiment_source_package(package, _verification=verification)
              if package.exists() else None)
    if manifest and manifest["spec_identity"] != spec.identity:
        raise ValueError("Run package differs from original frozen input")
    if "source_commit" in binding:
        source_commit=_commit(binding["source_commit"])
        if manifest and manifest["source_commit"] != source_commit:
            raise ValueError("Run package differs from original bound source")
    receipt_path=run/"operations/launch_receipt.json"
    _safe_local(receipt_path)
    if receipt_path.exists() and manifest is None:
        raise ValueError("A receipt without its original package cannot be resolved")
    receipt=(read_launch_receipt(receipt_path,spec,package,
        expected_package_identity=manifest["package_identity"], _verification=verification)
        if receipt_path.exists() else None)
    files={}
    for name in ("inputs/input_binding.json","inputs/experiment_spec.json","inputs/workflow_plan.json",
                 "prepared/workflow_report.json","prepared/release_report.json",
                 "operations/submission_state.json","operations/launch_receipt.json"):
        path=run/name
        _safe_local(path)
        files[name]={"path":str(path),"sha256":file_digest(path)} if path.is_file() else None
    return {"status":"RUN_LOCATED_ONLY","run_directory":str(run),"spec_identity":spec.identity,
            "package_identity":manifest["package_identity"] if manifest else None,
            "receipt":receipt,"files":files,"network_accessed":False,
            "scientific_acceptance":"NOT_EVALUATED"}


def _freeze(value,spec,plan,paths,*,repo_root=None):
    from .experiment_launch import canonical_json
    run = paths.run_directory(spec.to_dict()["logical_run_id"],value["attempt_id"])
    binding = {"format":value["format"],"input_identity":canonical_fingerprint(value),
               "spec_identity":spec.identity,"workflow_identity":canonical_fingerprint(plan),
               "authority_ref":_authority_reference(value,plan),"monitor_paths":value["monitor_paths"]}
    frozen = run / "inputs"
    _safe_local(frozen / "input_binding.json")
    if (frozen / "input_binding.json").exists():
        original = _read(frozen / "input_binding.json")
        if original.get("source_commit") is not None:
            binding["source_commit"] = original["source_commit"]
        _check_frozen_binding(original, value, spec, plan)
    elif value["format"] == "molgap-scientific-experiment-v1":
        from .experiment_package import _git
        commit = _commit(_git(Path(repo_root), "rev-parse", "HEAD").decode().strip())
        prefix = f"experiments/{value['experiment_id']}/generated/" + canonical_fingerprint({
            "input": plan["configuration_source"]["sha256"], "commit": commit}) + "/"
        if not plan["generated_records"] or any(not n.startswith(prefix) for n in plan["generated_records"]):
            raise ValueError("Source HEAD changed between compilation and first freeze")
        binding["source_commit"] = commit
    # Binding first: a partial freeze can be retried with identical bytes only.
    publish_immutable_bytes(frozen/"input_binding.json",canonical_json(binding).encode())
    publish_immutable_bytes(frozen/"experiment_spec.json",spec.to_json().encode())
    publish_immutable_bytes(frozen/"workflow_plan.json",canonical_json(plan).encode())
    return {"status":"INPUTS_FROZEN","run_directory":str(run),"spec_identity":spec.identity,
            "submitted":False,"scientific_acceptance":"NOT_EVALUATED"}


def prepare_experiment_input(path, repo_root, *, _content_verification=None, _verification=None):
    """Recover regenerable pre-publication staging; never retry ambiguous effects."""
    from .experiment_package import verify_experiment_source_package
    from .experiment_workflow import prepare_workflow
    started=perf_counter()
    value,spec,plan,paths=resolve_experiment_input(path,repo_root)
    first=paths.run_directory(spec.to_dict()["logical_run_id"],value["attempt_id"])/"inputs/input_binding.json"
    _safe_local(first)
    if not first.exists():
        # A blocked first attempt must not freeze its run id with an input that
        # can never prepare; the corrected input then reuses the same run id.
        from .experiment_workflow import check_workflow_readiness
        readiness=check_workflow_readiness(spec,Path(repo_root).absolute(),plan)
        if readiness["status"]=="BLOCKED":
            return {**readiness,"inputs_frozen":False,"submitted":False,
                    "local_call_seconds":perf_counter()-started}
    frozen=_freeze(value,spec,plan,paths,repo_root=repo_root)
    run=Path(frozen["run_directory"]);prepared=run/"prepared"
    retained=None
    if prepared.exists():
        _safe_local(prepared)
        report=_read(prepared/"workflow_report.json") if (prepared/"workflow_report.json").is_file() else {}
        if report.get("status") != "PREPARED_FOR_PLATFORM":
            _safe_local(run/"operations")
            safe_local_retry=(report.get("format")=="molgap-workflow-preparation-v1"
                and report.get("spec_identity")==spec.identity
                and report.get("submitted") is False and report.get("prospective_published") is False
                and report.get("publication_intent") is not True
                and report.get("status") in {"ERROR_BEFORE_PUBLICATION","BLOCKED"}
                and not (run/"operations").exists())
            if not safe_local_retry:
                return {"status":"RECONCILIATION_REQUIRED","prepared":str(prepared),"submitted":False,
                        "reason":"Published/unknown preparation or platform effects require reconciliation"}
            retained=run/"local_preparation_failures"/("prepared-"+uuid4().hex)
            _safe_local(retained)
            if prepared.resolve().parent != run.resolve() or not retained.resolve().is_relative_to(run.resolve()):
                raise ValueError("Local preparation retention escaped its bound run")
        else:
            manifest=verify_experiment_source_package(prepared/"package", _verification=_verification)
            if manifest["spec_identity"] != spec.identity or manifest["package_identity"] != report.get("package_identity"):
                raise ValueError("Existing prepared package/input binding changed")
            binding=_read(run/"inputs/input_binding.json")
            if "source_commit" in binding and binding["source_commit"] != manifest["source_commit"]:
                raise ValueError("Existing prepared package differs from the original bound source")
            result={"status":"PREPARED_FOR_PLATFORM","reused_preparation":True,
                    "package_identity":manifest["package_identity"],
                    "source_commit":manifest.get("source_commit")}
    if not prepared.exists() or retained is not None:
        if value["format"] == "molgap-scientific-experiment-v1":
            from .experiment_package import _git
            try:
                original_commit=_bound_source_commit(run,spec,Path(repo_root).absolute())
            except (ValueError, KeyError, OSError):
                return {"status":"RECONCILIATION_REQUIRED","prepared":str(prepared),"submitted":False,
                    "reason":"Original source binding is unavailable; reconcile the original run without recompiling"}
            current_commit=_git(Path(repo_root),"rev-parse","HEAD").decode().strip()
            if current_commit != original_commit:
                return {"status":"RECONCILIATION_REQUIRED","prepared":str(prepared),"submitted":False,
                    "source_commit":original_commit,
                    "reason":"Unpublished preparation requires the original bound source checkout; current HEAD is not substituted"}
        if retained is not None:
            retained.parent.mkdir(parents=True,exist_ok=True)
            prepared.rename(retained)  # Preserve every byte; only regenerable staging is replaced.
        extra = {"_content_verification": _content_verification} if _content_verification is not None else {}
        if _verification is not None:
            extra["_verification"] = _verification
        result=prepare_workflow(spec,Path(repo_root).absolute(),plan,prepared,
                                source_cache=paths.artifact_root/"source-packages/runtime-cache",
                                **extra)
    result = {**result,"prepared":str(prepared),"operations":str(run/"operations"),
              "authority_ref":_authority_reference(value,plan),"monitor_paths":value["monitor_paths"],
              "local_call_seconds":perf_counter()-started,"submitted":False}
    if result["status"] == "PREPARED_FOR_PLATFORM":
        from .local_storage import retire_failed_preparations
        if (run / "local_preparation_failures").exists():
            try:
                result["retired_failed_preparations"] = retire_failed_preparations(
                    run, spec.identity, result["package_identity"])
            except (OSError, ValueError):
                result["retirement_status"] = "PENDING_INSPECTION"
        _observe_preparation(run, spec, result)
    return result


def _observe_preparation(run, spec, result):
    """Retain measured local work, without rewriting frozen bytes or the journal."""
    from datetime import datetime, timezone
    from .experiment_launch import canonical_json
    observation = {"format":"molgap-local-preparation-observation-v1",
        "observed_at":datetime.now(timezone.utc).isoformat(),
        "status":result["status"], "spec_identity":spec.identity,
        "package_identity":result.get("package_identity"),
        "source_commit":result.get("source_commit"),
        "reused_preparation":result.get("reused_preparation",False),
        "local_call_seconds":result["local_call_seconds"]}
    # Reusing immutable preparation adds no new evidence; retain the original
    # measurement instead of one permanent file per status/check invocation.
    if result.get("reused_preparation"):
        return
    path = run / "local_observations" / ("preparation-" + uuid4().hex + ".json")
    try:
        publish_immutable_bytes(path, canonical_json(observation).encode())
    except (OSError, ValueError):
        # An auxiliary observation failure is not loss of the durable package.
        result.update(local_observation_status="MISSING",
                      local_observation_reason="Local timing observation could not be retained")
    else:
        result.update(local_observation_status="RETAINED", local_observation=str(path))


def local_preparation_error(error,stage):
    """Finite local diagnostics; echo message text only when raised by molgap code, never SDK/request text."""
    known={
        "Missing frozen initialization file":("arms.initial_state","Frozen initialization file is missing"),
        "--execute requires explicit credentials before preparation":("credentials","Explicit credentials are required for --execute"),
        "Editable input already owns the immutable run/authority/monitor bindings":("experiment","Do not override frozen run/authority/monitor bindings"),
        "Existing authority reference is missing; no authorization is inferred":("authority_ref","Existing authority file is missing"),
        "Editable input workflow differs from its scientific declaration":("workflow_ref","Workflow identity differs from the scientific declaration"),
        "Unsupported training parameter; only learning_rate and weight_decay are editable":("arms.training","Only learning_rate and weight_decay are supported in this compiler"),
        "Scientific input supports one paired seed 42; no seed expansion":("seeds","This compiler supports exactly seed 42"),
        "Existing authority does not cover exactly these arms, seed and positive ceiling":("authority_ref","Existing authority must cover the declared arms, seed and positive cost ceiling"),
        "Frozen data declaration, initialization and reference recipe differ":("arms.data_ref","Frozen data, initialization and reference recipe must match"),
        "Scientific candidate has no change from the retained reference":("arms","No scientific change from the retained reference was declared"),
        "Scientific change is not a comparable declared intervention":("arms.purpose","Declared purpose does not isolate the scientific change"),
        "Scientific compiler supports reviewed shared K1/3 and GPTrans/2 only":("arms.model","This compiler supports shared K1/3 and GPTrans/2; no new family is qualified"),
        "Retained reference context is not bound to the selected baseline data declaration":("arms.data_ref","Select the baseline declaration bound by the retained reference context"),
        "Frozen scientific input changed; create an explicit new run instead of overwriting":("logical_run_id","Scientific input changed; create an explicit new run rather than overwrite this run"),
        "Original frozen inputs are incomplete; reconcile the original freeze":("run.inputs","Original freeze is incomplete; reconcile it without recompiling under a new HEAD"),
    }
    tb=error.__traceback__
    while tb is not None and tb.tb_next is not None: tb=tb.tb_next
    local=tb is not None and Path(tb.tb_frame.f_code.co_filename).resolve().is_relative_to(Path(__file__).resolve().parent)
    field,reason=known.get(str(error),("configuration","Local validation failed: "+str(error)[:300] if local else "Local validation failed outside molgap code; inspect error_type and the retained report"))
    if isinstance(error,FileNotFoundError):
        field,reason="referenced_file","A required local file is missing: "+str(error.filename or error)[:300]
    elif isinstance(error,PermissionError):
        field,reason="local_storage","Local file access was denied; inspect the failing operation before retrying"
    result = {"status":"BLOCKED","error_type":type(error).__name__,"stage":stage,"field":field,"reason":reason,
            "error_code":stage.upper() + "_" + type(error).__name__.upper(),
            "next_action":"Inspect the indicated field and retained report; do not resubmit unknown work"}
    if isinstance(error, OSError):
        result.update(errno=error.errno, winerror=getattr(error,"winerror",None))
    report_error=getattr(error,"workflow_report_error",None)
    if report_error is not None:
        result["report_persistence_error"]={"error_type":type(report_error).__name__,
            "errno":report_error.errno,"winerror":getattr(report_error,"winerror",None)}
    return result


def compact_operation_report(result, *, prepared=None, operations=None):
    """Human-facing summary; full library reports remain at their existing owners."""
    keys = ("status", "stage", "phase", "platform_error", "field", "error_type", "error_code", "errno", "winerror", "reason", "submitted",
            "run_directory", "spec_identity", "package_identity", "source_commit",
            "kernel", "kernel_id", "version", "scheduler_status", "reused_preparation",
            "prepared", "operations", "release_report", "release_recheck", "local_call_seconds")
    summary = {key: result[key] for key in keys if key in result}
    if result.get("stage") == "workflow_readiness" and result.get("blockers"):
        # Admission can fail before a report directory exists. Keep the actual
        # local cause in stdout rather than requiring another preparation run.
        summary["blockers"] = [{key: str(item[key])[:500]
            for key in ("check", "error_type", "message") if key in item}
            for item in result["blockers"][:8]]
    prepared = result.get("prepared", prepared)
    operations = result.get("operations", operations)
    if prepared is not None and result.get("stage") not in {"workflow_readiness", "acceptance_plan"}:
        summary["report"] = str(Path(prepared) / "workflow_report.json") if (Path(prepared) / "workflow_report.json").is_file() else None
    if operations is not None:
        summary["journal"] = str(Path(operations) / "submission_state.json")
    status = result.get("status", "")
    summary["next_action"] = result.get("next_action") or ("Resolve the listed admission blockers before preparing"
        if summary.get("blockers") else {
        "PREPARED_FOR_PLATFORM": "Submit only under the existing explicit authority",
        "READY_FOR_PLATFORM_OPERATIONS": "Use --execute only under the existing explicit authority",
        "SUBMISSION_BOUND": "Reconcile this exact job; do not submit a duplicate",
    }.get(status, "Inspect the retained report and resolve this stage before continuing"))
    return summary
