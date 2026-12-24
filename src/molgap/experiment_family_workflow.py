"""Shared producer/inspector hooks; existing Spec and RML remain authoritative.

No training, model construction, platform request or scientific decision occurs
here. A verified output is a mechanical result, never a replay-ready claim.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path

from .common.spec import require, require_dict
from .common.io import _safe_local, publish_immutable_bytes
from .comparison_readiness import (
    REQUIRED_REFERENCE_ARTIFACTS, _validate_intervention_scope, reference_bundle_digest,
    validate_comparison_prelaunch, validate_reference_bundle)
from .experiment_family_artifacts import artifact_adapter, session_inspector
from .experiment_launch import read_launch_receipt, build_launch_receipt
from .experiment_spec import ExperimentSpec, _canonical, _digest, _identifier, _text, _unique_object
from .common import paths as _common_paths
from .common.paths import repo_local_path
from .research_memory.trace import RMLTraceRecorder, file_digest, validate_canonical_trace
from .common.atomic import json_bytes
from .screen_policy import canonical_fingerprint


OUTPUT_FORMAT = "molgap-family-output-v1"
ROLES = frozenset("predictions selected_model resume trace contract".split())
# Optional sixth role: files the frozen worker opened from the dataset (see run_screen_arm).
DATA_OPEN_FILE = "data_open_provenance.json"
DATA_OPEN_FORMAT = "molgap-data-open-record-v1"
EXPECTED = frozenset("epochs optimizer_steps sample_presentations development_rows source_idx_sha256 target_sha256 precision".split())
EXPECTED_FAMILY = (EXPECTED - {"epochs"}) | {"completed_passes", "next_batch"}


def _json(path: Path) -> dict:
    return _json_bytes(path.read_bytes())


def same_run_comparison_scope(configuration, arm_id, reference_id, *, declared_fields=None):
    """Read the intervention group declared before training, never infer it from results."""
    shared = configuration.get("shared", {})
    arms = configuration.get("arms")
    require(type(shared) is dict and type(arms) is list and not any(type(item) is not dict for item in arms), "Same-run comparison requires frozen scientific arm declarations")
    selected = [item for item in arms if item.get("arm_id") == arm_id]
    references = [item for item in arms if item.get("arm_id") == reference_id]
    require(len(selected) == 1 and len(references) == 1, "Same-run comparison requires exact frozen arm identities")
    candidate, reference = ({**shared, **selected[0]}, {**shared, **references[0]})
    purpose = candidate.get("purpose", "architecture_comparison")
    require(purpose == reference.get("purpose", "architecture_comparison"), "Same-run arms declare different comparison purposes")
    # Frozen single-Addon screens used this name before the common taxonomy.
    if purpose == "single_module_ablation":
        purpose = "mechanism_comparison"
    allowed = {"architecture_comparison": ["architecture_config_identity"],
               "mechanism_comparison": ["architecture_config_identity"],
               "optimizer_comparison": ["optimizer_identity", "optimizer_mode", "optimizer_fused"],
               "ema_comparison": ["ema_enabled", "ema_decay", "ema_update_frequency", "weight_semantics", "evaluation_weight_source"],
               "initialization_comparison": ["initialization_identity"], "diagnostic": []}
    require(purpose in allowed, "Unsupported same-run scientific comparison purpose: " + str(purpose))
    question = configuration.get("question", {})
    group = question.get("changed_mechanism") if type(question) is dict else None
    if group is None:
        group = "architecture-config" if purpose == "architecture_comparison" else None
    default_fields = allowed[purpose]
    if purpose == "optimizer_comparison":
        default_fields = ["optimizer_identity"]
        if candidate.get("training", {}).get("optimizer", "adamw") != reference.get("training", {}).get("optimizer", "adamw"):
            default_fields.append("optimizer_mode")
    scope = {"experiment_purpose": purpose, "intervention_group_id": group,
             "mechanism_id": group if purpose == "mechanism_comparison" else None,
             "declared_intervention_fields": default_fields if declared_fields is None else declared_fields}
    _validate_intervention_scope(**scope, require_nonempty=True)
    require(not (set(scope["declared_intervention_fields"]) - set(allowed[purpose])), "Same-run declaration exceeds supported scientific changes")
    return scope


def validate_initialization_peer(arm, reference, contract, reference_contract):
    """A declared warm-start comparison changes only its frozen initial state."""
    for key in ("family", "base", "addons", "addon_semantics", "data"):
        require(arm[key] == reference[key], "Initialization peers differ outside initial state: " + key)
    for key in ("sampler", "transform", "objective", "overrides"):
        require(arm["training"][key] == reference["training"][key], "Initialization peers differ outside initial state: " + key)
    require({k: v for k, v in arm["initialization"].items() if k != "state_sha256"} == {k: v for k, v in reference["initialization"].items() if k != "state_sha256"}, "Initialization comparison must retain initialization kind and seed")
    require(arm["initialization"]["state_sha256"] != reference["initialization"]["state_sha256"], "Initialization comparison requires distinct initial states")
    fixed = []
    for side, recipe in ((arm, contract), (reference, reference_contract)):
        require(recipe.get("initialization_sha256") == side["initialization"]["state_sha256"], "Initialization contract differs from frozen Spec")
        fixed.append({k: v for k, v in recipe.items()
                      if k not in {"initialization_sha256", "initial_development_check"}})
    require(fixed[0] == fixed[1], "Initialization peers differ outside initial state: recipe")


def _json_bytes(raw: bytes) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    value = json.loads(raw, object_pairs_hook=unique,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    require(type(value) is dict, "Expected JSON object")
    return value


def _positive(value, label):
    require(type(value) is int and (not value <= 0), f"{label}: expected positive integer")


def _artifact_path(root: Path, value: str) -> Path:
    require(type(value) is str and "\\" not in value and (":" not in value) and (not value.startswith("/")), "Expected relative POSIX artifact path")
    require(not any((part in {"", ".", ".."} for part in value.split("/"))), "Invalid artifact path")
    _safe_local((root / value).absolute())
    path = repo_local_path(root, value)
    require(path.is_file(), f"Missing artifact: {value}")
    return path


def _pinned_pointer(pointer, message="Expected pinned repository artifact"):
    require_dict(pointer, message, exact_keys=("path", "sha256"))
    _digest(pointer["sha256"], "plan artifact digest")


def _pin(repo_root, pointer, *, external=False, metadata_only=False):
    """Resolve one pinned plan pointer to its verified file; external custody is opt-in."""
    _pinned_pointer(pointer)
    name = pointer["path"]
    if external and type(name) is str and name.startswith("external://"):
        if metadata_only:
            return name  # Other-host reference custody is not a worker input.
        path = _common_paths.bound_artifact_path(Path(repo_root).resolve(), name)
        _safe_local(path)
        require(path.is_file(), "Missing artifact: " + name)
    else:
        path = _artifact_path(Path(repo_root).absolute(), name)
    require(file_digest(path) == pointer["sha256"], "Plan artifact hash mismatch")
    return path


def _check_expected(expected, shapes=None, message="Incomplete terminal expectations"):
    """Frozen terminal expectations: counters, digests and precision."""
    require(type(expected) is dict and set(expected) in (shapes or (EXPECTED, EXPECTED_FAMILY)), message)
    for key in ("optimizer_steps", "sample_presentations", "development_rows"):
        _positive(expected[key], key)
    if "epochs" in expected:
        _positive(expected["epochs"], "epochs")
    else:
        for key in ("completed_passes", "next_batch"):
            require(type(expected[key]) is int and expected[key] >= 0, "Invalid shared terminal counter: " + key)
    for key in ("source_idx_sha256", "target_sha256"):
        _digest(expected[key], key)
    require(expected["precision"] in {"fp32", "fp16", "bf16"}, "Unsupported precision")


@dataclass(frozen=True)
class RunContext:
    experiment_id: str
    logical_run_id: str
    arm_id: str
    arm_identity: str
    spec_identity: str
    family_name: str
    family_version: str
    source_commit: str
    source_archive_sha256: str
    package_identity: str
    training_recipe_sha256: str
    platform: str
    account: str
    run_reference: str
    platform_version: str | None

    def __post_init__(self):
        for field in ("experiment_id", "logical_run_id", "arm_id"):
            _identifier(getattr(self, field), field)
        for field in ("arm_identity", "spec_identity", "source_archive_sha256", "package_identity", "training_recipe_sha256"):
            _digest(getattr(self, field), field)
        for field in ("family_name", "family_version", "platform", "account", "run_reference"):
            _text(getattr(self, field), field)
        if self.platform_version is not None:
            _text(self.platform_version, "platform_version")
        import re
        require(re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', self.source_commit), "Expected full source commit")
        if any(c in self.run_reference for c in "?@#") or self.account != self.run_reference.split("/")[0]:
            raise ValueError("Run reference/account mismatch or credential-bearing reference")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def for_training(cls, spec: ExperimentSpec, package_dir: Path, *,
                     expected_package_identity: str, arm_id: str,
                     account: str, run_reference: str, _verification=None) -> RunContext:
        """Producer context before a submitter returns a version.

        The account/slug are frozen declarations, not a platform observation.
        Unknown version remains null; acceptance binds the real receipt later.
        """
        receipt = build_launch_receipt(spec, Path(package_dir), expected_package_identity=expected_package_identity,
            **({"_verification": _verification} if _verification is not None else {}))
        arm = next((a for a in spec.to_dict()["arms"] if a["arm_id"] == arm_id), None)
        require(arm is not None, "Unknown producer arm")
        return cls._of(spec, arm, receipt["binding"], account, run_reference, None)

    @classmethod
    def _of(cls, spec, arm, binding, account, run_reference, platform_version):
        declaration = spec.to_dict()
        return cls(declaration["experiment_id"], declaration["logical_run_id"], arm["arm_id"],
                   canonical_fingerprint(arm), spec.identity, arm["family"]["name"],
                   arm["family"]["version"], binding["source_commit"], binding["source_archive_sha256"],
                   binding["package_identity"], arm["training"]["recipe"]["sha256"], declaration["platform"]["name"],
                   account, run_reference, platform_version)

    @classmethod
    def from_launch(cls, spec: ExperimentSpec, receipt_path: Path, package_dir: Path,
                    *, expected_package_identity: str, arm_id: str, _verification=None) -> RunContext:
        receipt = read_launch_receipt(Path(receipt_path).absolute(), spec, Path(package_dir),
                                      expected_package_identity=expected_package_identity,
                                      **({"_verification": _verification} if _verification is not None else {}))
        require(receipt["submission_state"] in {"ACCEPTED", "RECONCILED_EXISTING"}, "RunContext requires a reconciled observed launch")
        runs = receipt["physical_runs"]["value"]
        require(runs is not None, "Missing physical arm mapping")
        run = next((item for item in runs if arm_id in item["arm_ids"]), None)
        require(run is not None and run["platform_version"]["value"] is not None, "Missing exact physical run/version")
        arm = next(item for item in spec.to_dict()["arms"] if item["arm_id"] == arm_id)
        reference = run["canonical_reference"]
        return cls._of(spec, arm, receipt["binding"], reference.split("/")[0], reference, run["platform_version"]["value"])


def _check_context(observed: dict, expected: RunContext) -> None:
    require(type(observed) is dict and set(observed) == set(expected.to_dict()), "Output context missing identity fields")
    values = expected.to_dict()
    for key, value in observed.items():
        if key == "platform_version" and value is None:
            continue  # Missing producer observation is retained, never backfilled.
        require(value == values[key], "Output context/source/arm mismatch: " + key)


class StageRecorder:
    """Use one trace per phase; counters are acknowledged processed work.

    Explicit stage/run identities prevent pretraining and downstream metrics or
    optimizer resets from being silently combined into one curve.
    """
    def __init__(self, path: Path, context: RunContext, stage_id: str,
                 metric_semantics: dict, *, trajectory_id: str | None = None,
                 device_time_semantics: str | None = None):
        _identifier(stage_id, "stage_id")
        _safe_local(Path(path).absolute())
        self.context = context
        _publish(Path(path).with_suffix(Path(path).suffix + ".context.json"),
                 {"context": context.to_dict(), "stage_id": stage_id})
        self.recorder = RMLTraceRecorder(path,
            trajectory_id=trajectory_id or context.experiment_id + "-" + context.arm_id,
            run_id=context.logical_run_id + ":" + context.arm_id + ":" + stage_id,
            metric_semantics=metric_semantics, device_time_semantics=device_time_semantics)
        # The companion is immutable and disallows reuse with another source/arm.

    def observe(self, *, optimizer_step: int, sample_presentations: int,
                epoch_or_pass: int | float, **fields) -> None:
        _positive(optimizer_step, "optimizer_step")
        _positive(sample_presentations, "sample_presentations")
        require(_finite_number(epoch_or_pass), "Invalid epoch_or_pass")
        self.recorder.append_observation(optimizer_step=optimizer_step,
            sample_presentations=sample_presentations, epoch_or_pass=epoch_or_pass, **fields)


def _publish(path: Path, value: dict) -> Path:
    """Immutable metadata publication, with identical retries allowed."""
    _safe_local(path.absolute())
    publish_immutable_bytes(path.absolute(), json_bytes(value))
    return path


def write_output_manifest(output_dir: Path, context: RunContext, *, adapter: str,
                          artifacts: dict[str, str], progress: dict,
                          runtime: dict, costs: list[dict]) -> Path:
    root = Path(output_dir).absolute()
    _safe_local(root)
    profile = artifact_adapter(adapter, (context.family_name, context.family_version))
    roles = ROLES
    if profile.protocol == "family-session" and "predictions" not in artifacts:
        roles = ROLES - {"predictions"}
    if profile.protocol == "family-session":
        from .experiment_spec import AUX_EMA_ROLES
        for model_role, pred_role in AUX_EMA_ROLES.values():
            if model_role in artifacts or pred_role in artifacts:
                roles = roles | ({model_role, pred_role} if "predictions" in artifacts else {model_role})
        if "trace_context" in artifacts:
            roles = roles | {"trace_context"}
            require(artifacts["trace_context"] == artifacts["trace"] + ".context.json", "Trace companion must bind the declared trace")
        if "data_open" in artifacts:
            roles = roles | {"data_open"}
    require(set(artifacts) == roles, "Output requires exactly predictions/selected_model/resume/trace/contract")
    entries = {role: {"path": name, "sha256": file_digest(_artifact_path(root, name))}
               for role, name in artifacts.items()}
    require(len({item["path"].casefold() for item in entries.values()}) == len(roles), "Artifact roles must bind distinct files")
    return _publish(root / "output_manifest.json", {
        "format": OUTPUT_FORMAT, "context": context.to_dict(), "adapter": adapter,
        "artifacts": entries, "progress": progress, "runtime": runtime, "costs": costs,
    })


def write_selected_state(path: Path, context: RunContext, *, model_state: dict,
                         epoch: int, optimizer_step: int, weights: str,
                         development_mae_eV: float) -> Path:
    """Producer hook; the owning trainer selects the endpoint and its weights."""
    from .training_reproducibility import atomic_torch_save, assert_finite_state_dict
    _safe_local(Path(path).absolute())
    _positive(epoch, "epoch")
    _positive(optimizer_step, "optimizer_step")
    require(weights in {"live", "ema"} and _finite_number(development_mae_eV), "Invalid selected weight/metric semantics")
    assert_finite_state_dict(model_state, label="selected_model")
    atomic_torch_save(Path(path), {"context": context.to_dict(), "model": model_state,
        "epoch": epoch, "optimizer_step": optimizer_step, "weights": weights,
        "development_mae_eV": development_mae_eV})
    return Path(path)


def write_resume_state(path: Path, context: RunContext, *, adapter: str, model_state: dict,
                       optimizer_state: dict, rng_state: dict, cursor: dict,
                       optimizer_step: int, sample_presentations: int,
                       scheduler_state: dict | None = None, ema_state: dict | None = None,
                       auxiliary_ema_state: dict | None = None,
                       owner_state: dict | None = None) -> Path:
    """Atomic output translation; resume loading stays with the owning trainer."""
    from .training_reproducibility import atomic_torch_save
    _safe_local(Path(path).absolute())
    profile = artifact_adapter(adapter, (context.family_name, context.family_version))
    _positive(optimizer_step, "optimizer_step")
    _positive(sample_presentations, "sample_presentations")
    state = {"context": context.to_dict(), "model": model_state, "optimizer": optimizer_state,
             "rng_state": tensor_safe_rng_state(rng_state), "cursor": cursor, "optimizer_step": optimizer_step,
             "sample_presentations": sample_presentations}
    state.update({key: value for key, value in (("scheduler", scheduler_state), ("ema", ema_state),
                                                ("auxiliary_ema", auxiliary_ema_state)) if value is not None})
    if owner_state is not None:
        require(type(owner_state) is dict and owner_state, "Owner checkpoint state must be a nonempty mapping")
        state["owner_state"] = owner_state
    require(not any((not isinstance(state.get(key), dict) or not state[key] for key in profile.resume_keys)), "Incomplete checkpoint/resume state")
    _finite_tree(state, "resume")
    atomic_torch_save(Path(path), state)
    return Path(path)


def tensor_safe_rng_state(state: dict) -> dict:
    """Translate the existing RNG helper's NumPy array to safe primitive data."""
    import copy
    result = copy.deepcopy(state)
    numpy_state = result.get("numpy")
    if isinstance(numpy_state, tuple) and len(numpy_state) == 5 and hasattr(numpy_state[1], "tolist"):
        result["numpy"] = (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])
    _validate_rng_state(result)
    return result


def _validate_rng_state(state):
    import torch
    require(isinstance(state, dict) and {"python", "numpy", "torch", "cuda"} <= set(state), "Incomplete Python/NumPy/Torch/CUDA RNG resume state")
    for value in (state["torch"], *state["cuda"]):
        require(isinstance(value, torch.Tensor) and value.dtype == torch.uint8 and (value.ndim == 1) and len(value), "Invalid torch/CUDA RNG state")
    python = state["python"]
    numpy = state["numpy"]
    require(isinstance(python, tuple) and len(python) == 3 and isinstance(python[1], tuple), "Invalid Python RNG state")
    require(isinstance(numpy, tuple) and len(numpy) == 5 and isinstance(numpy[1], list) and numpy[1] and not any(type(n) is not int or not 0 <= n < 2**32 for n in numpy[1]), "Invalid tensor-safe NumPy RNG state")


def _finite_tree(value, label):
    import torch
    from .training_reproducibility import nonfinite_tensor_keys

    tensors, paths, host_failure = {}, [], []

    def visit(child, path):
        if host_failure:
            return
        if isinstance(child, torch.Tensor):
            # Ordinals keep distinct tensors even when their display paths collide.
            tensors[len(paths)] = child
            paths.append(path)
        elif isinstance(child, dict):
            for key, item in child.items():
                visit(item, path + "." + str(key))
        elif isinstance(child, (list, tuple)):
            for item in child:
                visit(item, path)
        elif isinstance(child, float) and not math.isfinite(child):
            host_failure.append(path)

    visit(value, label)
    failures = nonfinite_tensor_keys(tensors)
    if failures or host_failure:
        path = paths[failures[0]] if failures else host_failure[0]
        raise ValueError("Nonfinite checkpoint state: " + path)


def _development_role(contract: dict) -> str:
    """The retained recipe owns the exact development-role identity."""
    identity = contract.get("development_role_identity")
    _text(identity, "contract.development_role_identity")
    return identity


def _validate_development_semantics(contract: dict, semantics: dict) -> None:
    role = _development_role(contract)
    pairs = (("live_dev_metric", "live"), ("ema_dev_metric", "ema"),
             ("ema_0p999_dev_metric", "ema-0.999"), ("ema_0p9999_dev_metric", "ema-0.9999"))
    for field, weights in pairs:
        definition = semantics.get(field)
        if definition is None:
            continue  # The selected metric still requires an observation below.
        expected = {"metric": "MAE", "unit": "eV", "target": "Gap",
                    "role_identity": role, "weights": weights, "direction": "minimize"}
        require(definition == expected, "Development metric semantics disagree with the frozen Gap MAE contract: " + field)


class FamilyOutputSession:
    """Small event adapter for an existing trainer; no replacement training loop.

    The trainer provides acknowledged counters, selected weights, predictions,
    sampler cursor and actual runtime observations. This session handles their
    persistence and translation consistently for both registered families.
    """
    def __init__(self, output_dir: Path, context: RunContext, *, adapter: str,
                 contract: Path, trajectory_id: str, metric_semantics: dict):
        import time
        from .v4_bundle import _payload
        from .v4_runtime import normalized_source_sha256
        self.started = time.perf_counter()
        self.root, self.context, self.adapter = Path(output_dir).absolute(), context, adapter
        _safe_local(self.root)
        _safe_local(Path(contract).absolute())
        artifact_adapter(adapter, (context.family_name, context.family_version))
        require(normalized_source_sha256(Path(contract)) == context.training_recipe_sha256, "Session contract/Spec recipe mismatch")
        contract_record = _json(Path(contract))
        self.expected = contract_record.get("acceptance_requirements")
        require(isinstance(self.expected, dict) and set(self.expected) == EXPECTED, "Owning recipe lacks frozen acceptance_requirements")
        _validate_development_semantics(contract_record, metric_semantics)
        self.root.mkdir(parents=True, exist_ok=True)
        publish_immutable_bytes(self.root / "training_contract.json", _payload(Path(contract)))
        self.stage = StageRecorder(self.root / "canonical_trace.json", context, "downstream",
                                   metric_semantics, trajectory_id=trajectory_id)

    def epoch_finished(self, *, epoch: int, optimizer_step: int, sample_presentations: int, **metrics):
        self.stage.observe(epoch_or_pass=epoch, optimizer_step=optimizer_step,
                           sample_presentations=sample_presentations, **metrics)

    def selected(self, *, model_state: dict, epoch: int, optimizer_step: int, weights: str,
                 prediction_eV, target_eV, source_idx):
        from .training_reproducibility import atomic_torch_save
        mae = (prediction_eV.detach().cpu().double() - target_eV.detach().cpu().double()).abs().mean().item()
        write_selected_state(self.root / "selected_model.pt", self.context, model_state=model_state,
            epoch=epoch, optimizer_step=optimizer_step, weights=weights, development_mae_eV=mae)
        atomic_torch_save(self.root / "development_predictions.pt", {
            "context": self.context.to_dict(),
            "prediction_eV": prediction_eV.detach().cpu(), "target_eV": target_eV.detach().cpu(),
            "source_idx": source_idx.detach().cpu()})

    def checkpoint(self, *, model_state: dict, optimizer_state: dict, cursor: dict,
                   optimizer_step: int, sample_presentations: int, rng_state: dict,
                   scheduler_state: dict | None = None, ema_state: dict | None = None,
                   owner_state: dict | None = None):
        write_resume_state(self.root / "last_checkpoint.pt", self.context, adapter=self.adapter,
            model_state=model_state, optimizer_state=optimizer_state, rng_state=rng_state,
            cursor=cursor, optimizer_step=optimizer_step, sample_presentations=sample_presentations,
            scheduler_state=scheduler_state, ema_state=ema_state, owner_state=owner_state)

    def complete(self, *, runtime: dict, hardware: str, observed_costs: list | None = None,
                 target_identity: TargetIdentityBinding | None = None) -> dict:
        """Inspect retained outputs with the owning prelaunch target binding.

        An omitted binding retains canonical float64 identity. Historical target
        encodings require an explicit pinned binding and the same strict checks
        used during terminal closure.
        """
        import time
        rows = [row for row in self.stage.recorder.record["observations"]
                if row["event"] == "observation"]
        require(rows, "Cannot complete a session without observed training work")
        progress = {"epochs": len(rows), "optimizer_steps": rows[-1]["optimizer_step"],
                    "sample_presentations": rows[-1]["sample_presentations"]}
        costs = observed_costs if observed_costs is not None else [
            {"metric": "wall_seconds", "unit": "seconds", "value": time.perf_counter() - self.started,
             "status": "measured", "semantics": "process_wall", "hardware": hardware},
            {"metric": "device_seconds", "unit": "seconds", "value": None,
             "status": "missing", "semantics": "allocated_device", "hardware": hardware},
        ]
        _costs(costs)
        write_output_manifest(self.root, self.context, adapter=self.adapter,
            artifacts={"predictions": "development_predictions.pt", "selected_model": "selected_model.pt",
                       "resume": "last_checkpoint.pt", "trace": "canonical_trace.json", "contract": "training_contract.json"},
            progress=progress, runtime=runtime, costs=costs)
        return inspect_output(self.root, context=self.context, expected=self.expected,
                              target_identity=target_identity)


def tensor_digest(tensor, *, role: str) -> str:
    """Canonical row/target identity: little-endian int64 or float64 CPU bytes."""
    import torch
    require(isinstance(tensor, torch.Tensor) and tensor.ndim == 1, "Expected one-dimensional tensor")
    if role == "source_idx":
        require(tensor.dtype == torch.int64, "source_idx must be int64")
        array = tensor.detach().cpu().contiguous().numpy().astype("<i8", copy=False)
    elif role == "target":
        require(tensor.is_floating_point() and torch.isfinite(tensor).all(), "target must be finite floating point")
        array = tensor.detach().cpu().double().contiguous().numpy().astype("<f8", copy=False)
    else:
        raise ValueError("Unknown digest role")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _runtime(runtime: dict, context: RunContext, precision: str):
    required = {"platform", "account", "precision", "source_commit", "source_archive_sha256"}
    require(type(runtime) is dict and required <= set(runtime) and not (set(runtime) - required - {"runtime_certificate_id"}), "Runtime requires explicit platform/account/precision/source identity")
    for key in required - {"precision"}:
        require(runtime[key] == getattr(context, key), f"Runtime identity mismatch: {key}")
    require(runtime["precision"] == precision, "Runtime precision mismatch")
    if "runtime_certificate_id" in runtime:
        _digest(runtime["runtime_certificate_id"], "runtime.runtime_certificate_id")


def _finite_number(value, *, minimum=0):
    """A real, finite, non-boolean number at or above ``minimum``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= minimum


def _costs(costs):
    require(type(costs) is list and costs, "Missing native cost observations")
    seen = set()
    for cost in costs:
        required = {"metric", "unit", "value", "status", "semantics", "hardware"}
        require(type(cost) is dict and required <= set(cost) and not (set(cost) - required - {"scope", "reason"}), "Cost requires native metric/unit/status/semantics/hardware")
        require(cost["metric"] not in seen, "Duplicate native cost metric")
        seen.add(cost["metric"])
        require(cost["status"] in {"missing", "measured", "estimated"}, "Unknown cost status")
        if cost["status"] == "missing":
            require(cost["value"] is None, "Missing cost must remain null")
        else:
            require(_finite_number(cost["value"]), "Invalid native cost")
        require((cost["metric"], cost["unit"], cost["semantics"]) in {
            ("wall_seconds", "seconds", "process_wall"), ("device_seconds", "seconds", "allocated_device"),
            ("device_seconds", "seconds", "device_busy")}, "Unsupported or conflated native cost semantics")
        _text(cost["hardware"], "cost.hardware")
        if "scope" in cost:
            _text(cost["scope"], "cost.scope")
        if "reason" in cost:
            require(cost["status"] != "measured" or cost["reason"] is None, "Measured cost cannot have a missing/estimate reason")
            if cost["status"] != "measured":
                _text(cost["reason"], "cost.reason")


@dataclass(frozen=True)
class TargetIdentityBinding:
    """An explicit prelaunch encoding binding; never infer it from outputs."""

    repo_root: Path
    plan_path: str
    plan_sha256: str
    package_dir: Path | None = None
    _verification: object = field(default=None, repr=False, compare=False)

    @classmethod
    def from_acceptance_plan(cls, spec: ExperimentSpec, repo_root: Path,
                             plan_path: str, *, plan_sha256: str):
        root = Path(repo_root).absolute()
        path = _artifact_path(root, plan_path)
        _digest(plan_sha256, "acceptance plan digest")
        require(file_digest(path) == plan_sha256, "Target identity acceptance plan hash mismatch")
        report = check_acceptance_plan(spec, root, _json(path), external_metadata_only=True)
        if report["status"] != "ACCEPTANCE_INPUTS_AVAILABLE":
            raise ValueError("Target identity acceptance plan is blocked: " + "; ".join(
                arm["arm_id"] + ": " + issue for arm in report["arms"] for issue in arm["blockers"]))
        return cls(root, plan_path, plan_sha256)

    @classmethod
    def from_frozen_package(cls, spec: ExperimentSpec, repo_root: Path,
                            package_dir: Path, plan_path: str, *, _verification=None):
        """Bind encoding metadata already verified by the original run resolver."""
        from .experiment_package import read_packaged_text
        raw = read_packaged_text(package_dir, plan_path, _verification=_verification)
        plan = json.loads(raw, object_pairs_hook=_unique_object)
        _canonical(plan)
        require(plan.get("format") in {"molgap-family-acceptance-plan-v1", "molgap-family-same-run-acceptance-plan-v1"} and plan.get("spec_identity") == spec.identity and [entry.get("arm_id") for entry in plan.get("arms", [])] == [arm["arm_id"] for arm in spec.to_dict()["arms"]], "Frozen target identity plan/Spec mismatch")
        return cls(Path(repo_root).absolute(), plan_path,
                   hashlib.sha256(raw.encode()).hexdigest(), Path(package_dir).absolute(), _verification)

    def _pinned_json(self, name, digest, *, label="metadata"):
        _digest(digest, "target identity metadata digest")
        if self.package_dir is not None:
            from .experiment_package import read_packaged_text
            inventory = _json(self.package_dir / "package_manifest.json")
            if name in inventory["relative_allowlist"]:
                raw = read_packaged_text(self.package_dir, name, _verification=self._verification)
                require(hashlib.sha256(raw.encode()).hexdigest() == digest, "Target identity " + label + " hash mismatch")
                result = json.loads(raw, object_pairs_hook=_unique_object)
                _canonical(result)
                return result
        path = _artifact_path(self.repo_root, name)
        require(file_digest(path) == digest, "Target identity " + label + " hash mismatch")
        return _json(path)

    def digest(self, target, *, context: RunContext, expected: dict) -> tuple[str, dict]:
        import torch

        _digest(self.plan_sha256, "acceptance plan digest")
        plan = self._pinned_json(self.plan_path, self.plan_sha256, label="acceptance plan")
        require(plan.get("format") in {"molgap-family-acceptance-plan-v1", "molgap-family-same-run-acceptance-plan-v1"} and plan.get("spec_identity") == context.spec_identity, "Target identity plan/Spec mismatch")
        entries = [entry for entry in plan["arms"] if entry["arm_id"] == context.arm_id]
        require(len(entries) == 1, "Target identity plan requires one matching arm")
        entry = entries[0]
        require(entry["expected"] == expected and entry["contract"]["sha256"] == context.training_recipe_sha256, "Target identity plan/frozen expectations mismatch")
        pointer = (entry["target_manifest"] if plan["format"] == "molgap-family-same-run-acceptance-plan-v1"
                   else entry["reference_artifacts"]["target_manifest"])
        require(set(pointer) == {"path", "sha256"}, "Target identity requires a pinned manifest")
        _digest(pointer["sha256"], "target manifest digest")
        manifest = self._pinned_json(pointer["path"], pointer["sha256"], label="manifest")
        require(manifest.get("development_target_sha256") == expected["target_sha256"], "Target identity manifest/frozen target mismatch")
        encoding = manifest.get("target_encoding")
        if encoding == "little-endian-float32-contiguous-raw-bytes":
            # Requiring the original dtype prevents a lossy cast hiding changes.
            require(target.dtype == torch.float32 and torch.isfinite(target).all(), "Pinned float32 targets require finite original float32 tensors")
            data = target.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
            digest = hashlib.sha256(data).hexdigest()
        elif encoding == "little-endian-float64-contiguous-raw-bytes":
            digest = tensor_digest(target, role="target")
        else:
            raise ValueError("Unsupported pinned target encoding")
        return digest, {"encoding": encoding, "manifest": pointer,
                        "acceptance_plan_sha256": self.plan_sha256}


def _inspect_predictions(path, *, context, expected, target_identity):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(type(payload) is dict and {"source_idx", "target_eV", "prediction_eV", "context"} <= payload.keys(), "Unsupported predictions payload")
    _check_context(payload["context"], context)
    require(not any(value is True for key, value in payload.items() if key in {"official_validation_used", "test_dev_used", "test_challenge_used"}), "Protected role consumption declared")
    tensors = [payload[key] for key in ("source_idx", "target_eV", "prediction_eV")]
    require(not any(not isinstance(t, torch.Tensor) or t.ndim != 1 or len(t) != expected["development_rows"] for t in tensors), "Prediction/target/row shape mismatch")
    idx, target, prediction = tensors
    require(idx.dtype == torch.int64 and len(torch.unique(idx)) == len(idx), "Invalid or duplicate source rows")
    require(prediction.is_floating_point() and torch.isfinite(prediction).all(), "Nonfinite or nonfloating predictions")
    require(tensor_digest(idx, role="source_idx") == expected["source_idx_sha256"], "Development row identity mismatch")
    observed = {}
    if target_identity is None:
        target_sha256 = tensor_digest(target, role="target")
    else:
        require(isinstance(target_identity, TargetIdentityBinding), "Expected explicit pinned target identity binding")
        target_sha256, observed["target_identity"] = target_identity.digest(
            target, context=context, expected=expected)
    require(target_sha256 == expected["target_sha256"], "Development target identity mismatch")
    observed["development_mae_eV"] = (prediction.double() - target.double()).abs().mean().item()
    return observed


def _inspect_selected_state(state, *, rows, trace, profile, observed):
    step, epoch = state.get("optimizer_step"), state.get("epoch")
    require(type(epoch) is int and 1 <= epoch <= len(rows) and type(step) is int and step in {r["optimizer_step"] for r in rows}, "Selected endpoint is outside the retained trace")
    require(state.get("weights") in {"live", "ema"} and (state["weights"] != "ema" or profile.ema_required), "Unsupported selected weight semantics")
    selected = rows[epoch - 1]
    require(selected["optimizer_step"] == step, "Selected epoch/step disagree")
    metric = "ema_dev_metric" if state["weights"] == "ema" else "live_dev_metric"
    semantics = trace["metric_semantics"][metric]
    require(semantics and semantics.get("unit") == "eV" and semantics.get("weights") == state["weights"], "Selected development metric semantics missing or mismatched")
    for value in (state.get("development_mae_eV"), selected[metric]):
        require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and math.isclose(value, observed["development_mae_eV"], rel_tol=1e-6, abs_tol=1e-8), "Selected trace/checkpoint/prediction metric mismatch")
    observed.update(selected_epoch=epoch, selected_optimizer_step=step, selected_weights=state["weights"])


def inspect_terminal_output(item: dict) -> dict:
    """Carry an explicit encoding binding through every closure reinspection."""
    kwargs = {"context": item["context"], "expected": item["expected"]}
    if item.get("target_identity") is not None:
        kwargs["target_identity"] = item["target_identity"]
    return inspect_output(item["output_dir"], **kwargs)


def inspect_output(output_dir: Path, *, context: RunContext, expected: dict,
                   target_identity: TargetIdentityBinding | None = None) -> dict:
    """Inspect pinned retained files on CPU, using safe tensor-only loading.

    Expected row/target hashes and exposure must come from the frozen contract,
    not from these outputs. No reference, role, runtime performance or causal
    qualification is inferred from this mechanical inspection.
    """
    import torch
    from .training_reproducibility import assert_finite_state_dict
    root = Path(output_dir).absolute()
    _safe_local(root)
    hook = session_inspector((context.family_name, context.family_version))
    if hook is not None:
        module, function = hook.split(":")
        return getattr(import_module(module), function)(
            root, context=context, expected=expected, target_identity=target_identity)
    blockers, observed = [], {}
    try:
        _check_expected(expected, (EXPECTED,), "Missing or unknown acceptance expectations")
        manifest = _json(_artifact_path(root, "output_manifest.json"))
        require(set(manifest) == {"format", "context", "adapter", "artifacts", "progress", "runtime", "costs"} and manifest["format"] == OUTPUT_FORMAT, "Unsupported output manifest")
        _check_context(manifest["context"], context)
        observed["producer_platform_version"] = manifest["context"]["platform_version"]
        profile = artifact_adapter(manifest["adapter"], (context.family_name, context.family_version))
        artifacts = manifest["artifacts"]
        require(type(artifacts) is dict and set(artifacts) == ROLES, "Missing or unknown artifact roles")
        paths = {}
        for role, entry in artifacts.items():
            require(type(entry) is dict and set(entry) == {"path", "sha256"}, "Invalid artifact binding")
            _digest(entry["sha256"], role + ".sha256")
            paths[role] = _artifact_path(root, entry["path"])
            require(file_digest(paths[role]) == entry["sha256"], f"Artifact hash mismatch: {role}")
        require(len(set(paths.values())) == len(ROLES), "Artifact roles alias each other")
        require(artifacts["contract"]["sha256"] == context.training_recipe_sha256, "Acceptance contract is not pinned by the Spec recipe")
        contract = _json(paths["contract"])
        require(contract.get("acceptance_requirements") == expected, "Supplied expectations disagree with the frozen recipe contract")
        _development_role(contract)
        _runtime(manifest["runtime"], context, expected["precision"])
        _costs(manifest["costs"])
        progress = manifest["progress"]
        require(type(progress) is dict and set(progress) == {"epochs", "optimizer_steps", "sample_presentations"}, "Missing explicit progress counters")
        for key, value in progress.items():
            require(type(value) is int and value == expected[key], f"Progress mismatch: {key}")
        observed.update(_inspect_predictions(paths["predictions"], context=context,
            expected=expected, target_identity=target_identity))
        trace = validate_canonical_trace(_json(paths["trace"]))
        _validate_development_semantics(contract, trace["metric_semantics"])
        rows = [r for r in trace["observations"] if r["event"] == "observation"]
        require(rows and not any(r["optimizer_step"] is None or r["sample_presentations"] is None or r["epoch_or_pass"] is None for r in rows), "Trace missing observed exposure/epoch counters")
        last = rows[-1]
        require(last["optimizer_step"] == progress["optimizer_steps"] and last["sample_presentations"] == progress["sample_presentations"], "Trace/terminal exposure mismatch")
        require(len(rows) == progress["epochs"], "Protocol requires one observation per completed epoch")
        require([r["epoch_or_pass"] for r in rows] == list(range(1, progress["epochs"] + 1)), "Trace epochs must be one-based contiguous completed epochs")
        expected_run = context.logical_run_id + ":" + context.arm_id + ":downstream"
        require(trace["run_id"] == expected_run, "Trace arm/stage identity mismatch")
        for role in ("selected_model", "resume"):
            state = torch.load(paths[role], map_location="cpu", weights_only=True)
            require(type(state) is dict, f"{role} context identity mismatch")
            _check_context(state.get("context"), context)
            require(isinstance(state.get("model"), dict) and state["model"] and all(isinstance(t, torch.Tensor) for t in state["model"].values()), f"{role}: missing tensor model state")
            assert_finite_state_dict(state["model"], label=role)
            if role == "selected_model":
                _inspect_selected_state(state, rows=rows, trace=trace, profile=profile, observed=observed)
            else:
                require(not any(not isinstance(state.get(key), dict) or not state[key] for key in profile.resume_keys), "Incomplete checkpoint/resume state")
                if profile.ema_required:
                    assert_finite_state_dict(state["ema"], label="resume.ema")
                optimizer = state["optimizer"]
                require(isinstance(optimizer.get("state"), dict) and isinstance(optimizer.get("param_groups"), list) and optimizer["param_groups"], "Incomplete optimizer resume state")
                _validate_rng_state(state["rng_state"])
                _finite_tree(state, "resume")
                cursor = state.get("cursor")
                require(type(cursor) is dict and set(cursor) == {"epoch", "next_batch", "sampler_order_sha256"}, "Missing acknowledged sampler cursor")
                require(type(cursor["epoch"]) is int and cursor["epoch"] == progress["epochs"] and type(cursor["next_batch"]) is int and cursor["next_batch"] >= 0, "Resume cursor/epoch mismatch")
                _digest(cursor["sampler_order_sha256"], "resume.sampler_order_sha256")
                _positive(state.get("optimizer_step"), "resume.optimizer_step")
                _positive(state.get("sample_presentations"), "resume.sample_presentations")
                require(state.get("optimizer_step") == progress["optimizer_steps"] and state.get("sample_presentations") == progress["sample_presentations"], "Resume/terminal exposure mismatch")
        observed.update(progress=progress, costs=manifest["costs"], artifacts=artifacts)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, EOFError) as exc:
        blockers.append(str(exc))
    return {"status": "BLOCKED" if blockers else "MECHANICALLY_VERIFIED", "blockers": blockers,
            "context": context.to_dict(), "observed": observed,
            "scientific_acceptance": "NOT_EVALUATED", "replay_readiness": "NOT_EVALUATED",
            "runtime_qualification": "NOT_EVALUATED"}


def _check_same_run_acceptance_plan(spec: ExperimentSpec, repo_root: Path, plan: dict, *,
                                    require_training_targets=False) -> dict:
    """Check frozen peer/target availability, never certify a future reference."""
    declaration = spec.to_dict()
    pair = declaration["prospective"].get("same_run_replay")
    require(pair is not None, "Same-run acceptance requires a prospective Spec pair")
    arms = {arm["arm_id"]: arm for arm in declaration["arms"]}
    require(type(plan) is dict and set(plan) in (
            {"format", "spec_identity", "arms"}, {"format", "spec_identity", "arms", "comparison_source"}) and plan["spec_identity"] == spec.identity, "Acceptance plan/Spec mismatch")
    entries = plan["arms"]
    require(type(entries) is list and [entry.get("arm_id") for entry in entries] == list(arms), "Acceptance plan requires exactly all Spec arms in order")
    require(set(arms) == {pair["reference_arm_id"], *pair["candidate_arm_ids"]}, "Same-run acceptance cannot include unbound arms")
    reference = arms[pair["reference_arm_id"]]
    configuration = None
    if "comparison_source" in plan:
        source = require_dict(plan["comparison_source"], "Expected pinned scientific comparison source", exact_keys=("path", "sha256"))
        _digest(source["sha256"], "comparison source digest")
        path = _artifact_path(Path(repo_root).absolute(), source["path"])
        require(file_digest(path) == source["sha256"], "Scientific comparison source hash mismatch")
        configuration = _json(path)
        require(configuration.get("format") == "molgap-scientific-experiment-v1" and configuration.get("logical_run_id") == declaration["logical_run_id"] and configuration.get("same_run", {}).get("reference_arm_id") == pair["reference_arm_id"], "Scientific comparison source differs from frozen run")
    initialization_pair = configuration is not None and all(
        same_run_comparison_scope(configuration, candidate, pair["reference_arm_id"])["experiment_purpose"]
        == "initialization_comparison" for candidate in pair["candidate_arm_ids"])
    require(not initialization_pair or len(arms) == 2, "Initialization comparison requires one exact same-run pair")
    results, contracts, expectations = [], [], []
    pinned = lambda pointer: _json(_pin(repo_root, pointer))
    for entry in entries:
        blockers = []
        try:
            require(set(entry) == {"arm_id", "adapter", "expected", "contract", "target_manifest"}, "Missing or unknown same-run acceptance fields")
            arm = arms[entry["arm_id"]]
            artifact_adapter(entry["adapter"], (arm["family"]["name"], arm["family"]["version"]))
            for key in ("family", "base", "data", *(("initialization",) if not initialization_pair else ())):
                require(arm[key] == reference[key], "Same-run peer identity differs: " + key)
            if initialization_pair:
                require(arm["addons"] == reference["addons"] and arm["training"]["objective"] == reference["training"]["objective"], "Initialization comparison must retain architecture and loss")
                require(arm is reference or arm["initialization"] != reference["initialization"], "Initialization comparison requires distinct initial states")
            for key in ("sampler", "transform", "overrides"):
                require(arm["training"][key] == reference["training"][key], "Same-run peer training identity differs: " + key)
            expected = entry["expected"]
            _check_expected(expected)

            contract = pinned(entry["contract"])
            require(not initialization_pair or contract.get("initialization_sha256") == arm["initialization"]["state_sha256"], "Initialization contract differs from frozen Spec")
            require(entry["contract"]["sha256"] == arm["training"]["recipe"]["sha256"] and contract.get("acceptance_requirements") == expected, "Acceptance expectations are not pinned by the owning Spec recipe")
            _development_role(contract)
            target = pinned(entry["target_manifest"])
            if require_training_targets:
                _digest(target.get("training_float32_target_sha256"), "training_float32_target_sha256")
            require(target.get("development_target_sha256") == expected["target_sha256"] and target.get("target_encoding") in {
                "little-endian-float32-contiguous-raw-bytes", "little-endian-float64-contiguous-raw-bytes"
            }, "Target encoding/identity differs from frozen expectations")
            contracts.append(contract)
            expectations.append(expected)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            blockers.append(str(exc))
        results.append({"arm_id": entry["arm_id"], "status": "BLOCKED" if blockers else "AVAILABLE", "blockers": blockers})
    if len(contracts) == len(entries) and (
        any(expected != expectations[0] for expected in expectations)
        or any(contract.get("training_recipe") != contracts[0].get("training_recipe") for contract in contracts)
        or any(_development_role(contract) != _development_role(contracts[0]) for contract in contracts)
    ):
        for row in results:
            row.update(status="BLOCKED", blockers=["Same-run peers differ in exposure, optimization or development identity"])
    if initialization_pair and len(contracts) == len(entries):
        by_id = dict(zip(arms, contracts))
        try:
            for candidate in pair["candidate_arm_ids"]:
                validate_initialization_peer(arms[candidate], reference, by_id[candidate], by_id[pair["reference_arm_id"]])
        except ValueError as exc:
            for row in results:
                row.update(status="BLOCKED", blockers=[str(exc)])
    return {"status": "BLOCKED" if any(row["blockers"] for row in results) else "ACCEPTANCE_INPUTS_AVAILABLE",
        "spec_identity": spec.identity, "arms": results, "trainer_execution": "NOT_VERIFIED",
        "reference_authority": "prospective_same_run_only; terminal reference not yet accepted"}


def acceptance_dependency_pins(plan: dict) -> dict[str, str]:
    """Project typed artifact references once for transport and recovery.

    Scientific/schema admission remains with check_acceptance_plan. Traversing
    the existing pointer type keeps optional dependencies in the same inventory.
    """
    from .common.paths import validate_relative_path
    pins = {}

    def collect(value):
        if type(value) is dict:
            if set(value) == {"path", "sha256"}:
                name = value["path"]
                _digest(value["sha256"], "acceptance dependency digest")
                if type(name) is str and name.startswith("external://"):
                    _common_paths.bound_artifact_path(Path.cwd(), name)
                    return
                validate_relative_path(name)
                require(pins.setdefault(name, value["sha256"]) == value["sha256"], "Conflicting acceptance artifact pins")
            else:
                for child in value.values():
                    collect(child)
        elif type(value) is list:
            for child in value:
                collect(child)

    collect(plan)
    return pins


def check_acceptance_plan(spec: ExperimentSpec, repo_root: Path, plan: dict, *,
                          require_training_targets=False, external_metadata_only=False) -> dict:
    """Prelaunch capability and retained-reference check, without execution.

    The owning contract still provides comparison_prelaunch and reference_bundle.
    A passing plan only checks availability and schemas, not trainer execution.
    """
    if type(plan) is dict and plan.get("format") == "molgap-family-same-run-acceptance-plan-v1":
        return _check_same_run_acceptance_plan(spec, repo_root, plan,
                                               require_training_targets=require_training_targets)
    declaration = spec.to_dict()
    expected_arms = {a["arm_id"]: a for a in declaration["arms"]}
    results = []
    pinned = lambda pointer: _pin(repo_root, pointer, external=True, metadata_only=external_metadata_only)
    require(type(plan) is dict and set(plan) == {"format", "spec_identity", "arms"} and plan["format"] == "molgap-family-acceptance-plan-v1" and plan["spec_identity"] == spec.identity, "Acceptance plan/spec mismatch")
    entries = plan["arms"]
    require(type(entries) is list and [e.get("arm_id") for e in entries] == list(expected_arms), "Acceptance plan requires exactly all Spec arms in order")
    for entry in entries:
        blockers = []
        try:
            require(set(entry) == {"arm_id", "adapter", "expected", "contract", "comparison_prelaunch", "reference_bundle", "reference_artifacts"}, "Missing or unknown acceptance plan fields")
            arm = expected_arms[entry["arm_id"]]
            artifact_adapter(entry["adapter"], (arm["family"]["name"], arm["family"]["version"]))
            _check_expected(entry["expected"])

            contract_path = pinned(entry["contract"])
            contract_record = _json(contract_path)
            require(entry["contract"]["sha256"] == arm["training"]["recipe"]["sha256"] and contract_record.get("acceptance_requirements") == entry["expected"], "Acceptance expectations are not pinned by the owning Spec recipe")
            _development_role(contract_record)
            comparison = validate_comparison_prelaunch(_json(pinned(entry["comparison_prelaunch"])))
            require(comparison["prelaunch_ready"], "Owning comparison prelaunch is blocked")
            bundle = validate_reference_bundle(_json(pinned(entry["reference_bundle"])))
            require(comparison["reference_bundle_id"] == bundle["reference_bundle_id"] and comparison["reference_bundle_sha256"] == reference_bundle_digest(bundle), "Comparison/reference bundle mismatch")
            predictions = bundle["prediction_manifest"]
            require(predictions["source_idx_sha256"] == entry["expected"]["source_idx_sha256"] and predictions["target_sha256"] == entry["expected"]["target_sha256"] and predictions["row_count"] == entry["expected"]["development_rows"], "Reference/expected development identity mismatch")
            bindings = entry["reference_artifacts"]
            require(type(bindings) is dict and set(bindings) == REQUIRED_REFERENCE_ARTIFACTS | {"predictions"}, "Incomplete retained reference artifacts")
            for pointer in bindings.values():
                pinned(pointer)
            require(bindings["predictions"]["sha256"] == predictions["prediction_sha256"], "Retained reference prediction hash mismatch")
            owners = {"runtime_certificate": "runtime_certificate_ref", "row_manifest": "row_manifest_ref",
                      "target_manifest": "target_manifest_ref", "trace_manifest": "trace_manifest_ref",
                      "role_history": "role_history_ref", "target_transform_asset": "target_transform_asset_ref",
                      "cost_records": "cost_records_ref", "acceptance": "acceptance_ref", "decision": "decision_ref"}
            for artifact, field in owners.items():
                require(bindings[artifact]["path"] == bundle[field] or _common_paths.bound_artifact_path(Path(repo_root).resolve(), bindings[artifact]["path"]) == _common_paths.bound_artifact_path(Path(repo_root).resolve(), bundle[field]), "Reference artifact/owner pointer mismatch: " + artifact)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            blockers.append(str(exc))
        results.append({"arm_id": entry["arm_id"], "status": "BLOCKED" if blockers else "AVAILABLE", "blockers": blockers})
    return {"status": "BLOCKED" if any(r["blockers"] for r in results) else "ACCEPTANCE_INPUTS_AVAILABLE",
            "spec_identity": spec.identity, "arms": results, "trainer_execution": "NOT_VERIFIED"}


def terminal_attempt_id(spec, arm_id, platform_version):
    """A same-job pair shares an attempt; arm identity remains separate."""
    if not platform_version:
        return None
    declaration = spec.to_dict()
    prefix = declaration["logical_run_id"] if declaration["prospective"].get("same_run_replay") else arm_id
    return prefix + "-v" + platform_version
