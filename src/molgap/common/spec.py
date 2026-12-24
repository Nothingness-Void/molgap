"""One strict Spec wire parser; reviewed catalogs are data supplied by callers."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
import math
from pathlib import PureWindowsPath
from types import MappingProxyType

from .wire import canonical_fingerprint


SCHEMA_VERSION = "molgap-experiment-spec-v1"
SCHEMA_VERSION_V2 = "molgap-experiment-spec-v2"
TERMINAL_PROTOCOL = "molgap-experiment-terminal-descriptor-v1"
TERMINAL_AUDIT_ROLES = ("official_validation", "test_dev", "test_challenge")
PROTECTED_ROLES = (*TERMINAL_AUDIT_ROLES, "tail_holdout_v1")
EDGE_STATE_BASE_LAYERS = 9
EDGE_STATE_MIN_LAYERS = 1
EDGE_STATE_MAX_LAYERS = 16
FINAL_WEIGHT_TOKENS = ("selected_model", "best_model", "ema")
FINAL_WEIGHT_EXTS = (".pt", ".pth", ".ckpt", ".safetensors")
DEFAULT_CONTRACT_OUTPUTS = {"final_weight": "selected_model.pt", "predictions": "development_predictions.pt",
                            "metrics": "train_log.jsonl", "resume_checkpoint": "last_checkpoint.pt"}


@dataclass(frozen=True)
class FamilyExecution:
    """Pure catalog data; parsing never imports these implementation strings."""
    module: str
    artifact_adapter: str
    serialization_modules: tuple[str, ...] = ()
    source_files: tuple[str, ...] = ()
    model_factory: str | None = None
    target_identity_in_completion: bool = False
    profile_adapter: str | None = None
    cpu_synthetic_only: bool = False
    # Everything below is runtime-only and stays out of the catalog listing.
    resume_keys: tuple[str, ...] = ("model", "optimizer", "scheduler", "rng_state")
    ema_required: bool = False
    artifact_protocol: str = "family-session"
    inspector: str = "molgap.family_training_outputs:inspect_session_output"
    batch_size: int = 128
    prepared_loader: bool = False
    substrate: bool = False
    backbone: str | None = None  # "module:function(variant=)" for policies without their own construct


EXECUTION_RUNTIME_FIELDS = ("resume_keys", "ema_required", "artifact_protocol", "inspector",
                            "batch_size", "prepared_loader", "substrate", "backbone")


@dataclass(frozen=True)
class FamilyContract:
    """Static adapter lookup key and supported declaration contracts."""

    name: str
    version: str
    source_module: str
    recipe: str
    feature_schema: str
    roles: tuple[str, ...]
    sampler: str
    transform: str
    architecture_base: str | None = None
    optional_roles: tuple[str, ...] = ()
    allow_any_seed: bool = False
    replication_samplers: tuple[tuple[int, str], ...] = ()
    execution: FamilyExecution | None = None


@dataclass(frozen=True)
class AddonConfigField:
    name: str
    kind: str = "literal"
    value: object = None
    minimum: int | None = None
    maximum: int | None = None
    excluded: tuple[int, ...] = ()


@dataclass(frozen=True)
class AddonContract:
    family: str
    exclusive_group: str
    source_module: str
    config_fields: tuple[AddonConfigField, ...] = ()
    family_versions: tuple[str, ...] = ()
    single_addon: bool = False
    execution_modes: tuple[tuple[str, str], ...] = ()
    apply_hook: str | None = None
    policy_hook: str | None = None
    extra_source_files: tuple[str, ...] = ()


def validate_addon_config(contract: AddonContract, config: dict, *, name="addon",
                          family_version: str | None = None, initialization_seed: int = 42) -> None:
    """Validate reviewed configuration fields without addon-specific dispatch."""
    _object(config, " ".join(field.name for field in contract.config_fields), "addon.config")
    for field in contract.config_fields:
        value = config[field.name]
        if field.kind == "literal":
            if type(value) is not type(field.value) or value != field.value:
                raise ValueError("Addon configuration differs from the bounded frozen configuration")
        elif field.kind == "initialization_seed":
            _integer(initialization_seed, "initialization.seed", 0)
            expected = initialization_seed if family_version == "3" else field.value
            if type(value) is not int or value != expected:
                raise ValueError("Addon seed differs from its frozen family initialization")
        elif field.kind == "integer":
            _integer(value, "addon.config." + field.name, field.minimum or 0)
            if (field.maximum is not None and value > field.maximum) or value in field.excluded:
                raise ValueError(f"{name} requires {field.name} in [{field.minimum}, {field.maximum}] except {field.excluded}")
        else:
            raise ValueError("Unsupported reviewed addon configuration field kind")


def require(condition, message: str) -> None:
    """One-line fail-closed assertion shared by every validator."""
    if not condition:
        raise ValueError(message)


def require_dict(value, message: str, *, exact_keys=None, required_keys=None, allowed_keys=None) -> dict:
    """Return ``value`` when it is a plain dict whose key set satisfies the given constraints."""
    keys = set(value) if type(value) is dict else set()
    require(type(value) is dict and (exact_keys is None or keys == set(exact_keys))
            and (required_keys is None or set(required_keys) <= keys)
            and (allowed_keys is None or keys <= set(allowed_keys)), message)
    return value


def _object(value, fields: str, path: str) -> dict:
    return require_dict(value, f"{path}: expected exactly fields [{fields}]", exact_keys=fields.split())


def _text(value, path: str) -> None:
    require(type(value) is str and value != "" and value == value.strip(), f"{path}: expected nonempty trimmed string")


def _digest(value, path: str) -> None:
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), f"{path}: expected lowercase SHA-256")


def _identifier(value, path: str) -> None:
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value), f"{path}: expected safe identity")


def _integer(value, path: str, minimum: int = 1) -> None:
    require(type(value) is int and value >= minimum, f"{path}: expected integer >= {minimum}")


def _choice(value, choices, path: str) -> None:
    require(type(value) is str and value in choices, f"{path}: unsupported value {value!r}")


def _each(check, mapping: dict, fields, path: str) -> None:
    """Apply one leaf check to several named fields of ``mapping``."""
    for field in fields.split() if isinstance(fields, str) else fields:
        check(mapping[field], f"{path}.{field}")


def _reference(value, path: str, *, name: str | None = None) -> None:
    _object(value, "name version sha256", path)
    _text(value["name"], path + ".name")
    _choice(value["version"], ("1",), path + ".version")
    _digest(value["sha256"], path + ".sha256")
    require(name is None or value["name"] == name, f"{path}: expected {name}")


def _list(value, path: str, *, nonempty: bool = True) -> None:
    require(type(value) is list and (value or not nonempty), f"{path}: expected {'nonempty ' if nonempty else ''}array")


def _repo_path(value, path: str, *, output: bool = False) -> None:
    _text(value, path)
    if ("\\" in value or ":" in value or value.startswith("/")
            or PureWindowsPath(value).drive or PureWindowsPath(value).root):
        raise ValueError(f"{path}: expected repository-relative POSIX path")
    parts = value.split("/")
    for part in parts:
        if (part in {"", ".", ".."} or part.endswith((" ", "."))
                or any(ord(char) < 32 or char in '<>"|?*' for char in part)
                or PureWindowsPath(part).is_reserved()):
            raise ValueError(f"{path}: unsafe path component")
    if output:
        require(len(parts) >= 2 and parts[0] == "experiments", f"{path}: output must be below experiments/")
    elif not value.endswith(".json"):
        raise ValueError(f"{path}: expected JSON plan input")


def _addon_declaration(addon):
    _object(addon, "name version config source_sha256", "addon")
    _text(addon["name"], "addon.name")
    _text(addon["version"], "addon.version")
    require(type(addon["config"]) is dict, "addon.config: expected an object")
    _digest(addon["source_sha256"], "addon.source_sha256")


def _arm(arm: dict, *, families, addons, _frozen=False) -> None:
    _object(arm, "arm_id scientific_role family base initialization data training addons addon_semantics", "arm")
    _identifier(arm["arm_id"], "arm.arm_id")
    _choice(arm["scientific_role"], ("reference", "candidate", "ablation"), "arm.scientific_role")
    family = _object(arm["family"], "name version", "family")
    _text(family["name"], "family.name")
    _text(family["version"], "family.version")
    contract = families.get((family["name"], family["version"]))
    require(contract is not None, "Unknown family/version")
    _reference(arm["base"], "base")
    init = _object(arm["initialization"], "kind seed state_sha256", "initialization")
    _choice(init["kind"], ("random", "frozen_state"), "initialization.kind")
    _integer(init["seed"], "initialization.seed", 0)
    _digest(init["state_sha256"], "initialization.state_sha256")

    data = _object(arm["data"], "dataset split roles feature_schema feature_sha256 target", "data")
    _reference(data["dataset"], "data.dataset", name="pcqm4mv2")
    _reference(data["split"], "data.split")
    _choice(data["feature_schema"], (contract.feature_schema,), "data.feature_schema")
    _digest(data["feature_sha256"], "data.feature_sha256")
    _choice(data["target"], ("pcqm4mv2-gap-eV-direct",), "data.target")
    _list(data["roles"], "data.roles")
    roles = []
    for role in data["roles"]:
        _object(role, "role membership_sha256 row_order_sha256 usage_sha256", "data.role")
        _choice(role["role"], (*contract.roles, *contract.optional_roles), "data.role.role")
        _each(_digest, role, "membership_sha256 row_order_sha256 usage_sha256", "data.role")
        roles.append(role["role"])
    if (len(set(roles)) != len(roles) or not set(contract.roles) <= set(roles)
            or not set(roles) <= set(contract.roles + contract.optional_roles)):
        raise ValueError("Data roles must match the recipe exactly, without duplicates")

    training = _object(arm["training"], "recipe overrides objective sampler transform", "training")
    _reference(training["recipe"], "training.recipe", name=contract.recipe)
    # Frozen legacy recipes have no override allowance. A reviewed new recipe
    # version must define typed bounds before any override can become executable.
    _object(training["overrides"], "", "training.overrides")
    replication = dict(contract.replication_samplers)
    if init["seed"] != 42 and not contract.allow_any_seed and init["seed"] not in replication:
        raise ValueError("Frozen recipe initialization requires seed 42")
    _reference(training["objective"], "training.objective", name="normalized-gap-l1")
    _reference(training["sampler"], "training.sampler",
               name=replication.get(init["seed"], contract.sampler))
    _reference(training["transform"], "training.transform", name=contract.transform)

    _list(arm["addons"], "addons", nonempty=False)
    expected = "ordered" if arm["addons"] else "baseline"
    _choice(arm["addon_semantics"], (expected,), "addon_semantics")
    groups = set()
    for addon in arm["addons"]:
        _addon_declaration(addon)
        if _frozen:
            # Artifact identity survives retirement of its executable catalog entry.
            continue
        extension = addons.get((addon["name"], addon["version"]))
        require(extension is not None, "Unknown addon/version")
        if extension.family != contract.name or extension.exclusive_group in groups:
            raise ValueError("Incompatible addon combination/family")
        groups.add(extension.exclusive_group)
        if ((extension.family_versions and family["version"] not in extension.family_versions)
                or (extension.single_addon and len(arm["addons"]) != 1)):
            raise ValueError("Addon requires its registered family/version and one extension")
        validate_addon_config(extension, addon["config"], name=addon["name"],
                              family_version=family["version"], initialization_seed=init["seed"])


def _thin_arm(arm: dict) -> None:
    if type(arm) is not dict or not ({"arm_id", "scientific_role"} <= set(arm) <= {"arm_id", "scientific_role", "data", "notes"}):
        raise ValueError("arm: contract mode allows arm_id, scientific_role, and optional data/notes")
    _identifier(arm["arm_id"], "arm.arm_id")
    _choice(arm["scientific_role"], ("reference", "candidate", "ablation"), "arm.scientific_role")
    if "notes" in arm:
        _text(arm["notes"], "arm.notes")
    if "data" in arm:
        require(type(arm["data"]) is dict, "arm.data: expected an object")
        require("target" not in arm["data"], "arm.data.target: forbidden when contract block owns targets")


def _validate_contract(contract: dict, arm_ids: list[str]) -> None:
    if type(contract) is not dict or "arms" not in contract or not set(contract) <= {"arms", "task", "submit"}:
        raise ValueError("contract: expected arms and optional task/submit")
    require("submit" not in contract or type(contract["submit"]) is dict, "contract.submit: expected an object")
    if "task" in contract:
        task = _object(contract["task"], "task_id targets metric selection_split comparability_key scale_bucket", "contract.task")
        _identifier(task["task_id"], "contract.task.task_id")
        _list(task["targets"], "contract.task.targets")
        for item in task["targets"]:
            _text(item, "contract.task.targets")
        _each(_text, task, "metric selection_split scale_bucket", "contract.task")
        if "_".join(task["selection_split"].lower().replace("-", " ").split()) in PROTECTED_ROLES:
            raise ValueError(f"contract.task.selection_split: protected role {task['selection_split']!r}")
        require(type(task["comparability_key"]) is dict, "contract.task.comparability_key: expected an object")
    arms = contract["arms"]
    require(type(arms) is dict and set(arms) == set(arm_ids), "contract.arms: keys must match spec arms exactly")
    exp_dirs = set()
    for arm_id, cfg in arms.items():
        _object(cfg, "entry config outputs", f"contract.arms.{arm_id}")
        for key in ("entry", "config"):
            _repo_path(cfg[key], f"contract.arms.{arm_id}.{key}", output=True)
            parts = cfg[key].split("/")
            require(len(parts) >= 3, f"contract.arms.{arm_id}.{key}: expected path below experiments/<q>/")
            exp_dirs.add(parts[1])
        outputs = _object(cfg["outputs"], "final_weight predictions metrics resume_checkpoint", f"contract.arms.{arm_id}.outputs")
        for key, name in outputs.items():
            _text(name, f"contract.arms.{arm_id}.outputs.{key}")
            require("/" not in name and "\\" not in name, f"contract.arms.{arm_id}.outputs.{key}: expected basename")
        fw = outputs["final_weight"].lower()
        if not any(t in fw for t in FINAL_WEIGHT_TOKENS) or not fw.endswith(FINAL_WEIGHT_EXTS) or "prediction" in fw or "oof" in fw:
            raise ValueError(f"contract.arms.{arm_id}.outputs.final_weight: unsafe weight filename {outputs['final_weight']!r}")
    if len(exp_dirs) > 1:
        raise ValueError("contract.arms: entry and config paths must stay within one experiments/<q>/ directory")


def validate_experiment_spec(payload: dict, *, families, addons, _frozen=False) -> dict:
    """Return a detached strict JSON declaration; never certify runtime/evidence."""
    required_top = {"schema_version", "experiment_id", "logical_run_id", "arms", "platform", "prospective", "evidence", "terminal_protocol"}
    if type(payload) is not dict or not (required_top <= set(payload) <= (required_top | {"contract"})):
        raise ValueError("spec: expected exactly fields [schema_version experiment_id logical_run_id arms platform prospective evidence terminal_protocol] and optional contract")
    spec = payload
    _choice(spec["schema_version"], (SCHEMA_VERSION, SCHEMA_VERSION_V2), "schema_version")
    _identifier(spec["experiment_id"], "experiment_id")
    _identifier(spec["logical_run_id"], "logical_run_id")
    _choice(spec["terminal_protocol"], (TERMINAL_PROTOCOL,), "terminal_protocol")
    _list(spec["arms"], "arms")
    has_contract = "contract" in spec
    for arm in spec["arms"]:
        _thin_arm(arm) if has_contract else _arm(arm, families=families, addons=addons, _frozen=_frozen)
    ids = [arm["arm_id"] for arm in spec["arms"]]
    require(len(ids) == len(set(ids)), "Duplicate arm_id")
    if has_contract:
        _validate_contract(spec["contract"], ids)
    platform = _object(spec["platform"], "name accelerator device_count cpu_cores memory_gib atomic_checkpoints retrievable_chunks", "platform")
    _identifier(platform["name"], "platform.name")
    _text(platform["accelerator"], "platform.accelerator")
    _each(_integer, platform, "device_count cpu_cores memory_gib", "platform")
    # Device count declares resources; runner/platform gates must verify arm,
    # process and visible-device isolation before execution.
    for field in ("atomic_checkpoints", "retrievable_chunks"):
        require(platform[field] is True, "Durability requirements cannot be disabled")
    if spec["schema_version"] == SCHEMA_VERSION:
        prospective = _object(spec["prospective"], "trajectory_id hypothesis cheapest_falsifier stop_rule budget_sha256", "prospective")
        _identifier(prospective["trajectory_id"], "prospective.trajectory_id")
        _each(_text, prospective, "hypothesis cheapest_falsifier stop_rule", "prospective")
        _digest(prospective["budget_sha256"], "prospective.budget_sha256")
    else:
        prospective = spec["prospective"]
        if type(prospective) is not dict or set(prospective) not in ({"arms"}, {"arms", "same_run_replay"}):
            raise ValueError("prospective: expected arms and optional same_run_replay")
        _list(prospective["arms"], "prospective.arms")
        mapped_ids = []
        trajectory_ids = set()
        outputs = set()
        for entry in prospective["arms"]:
            _object(entry, "arm_id trajectory_id plan_spec_ref plan_spec_sha256 output", "prospective.arm")
            _each(_identifier, entry, "arm_id trajectory_id", "prospective.arm")
            _digest(entry["plan_spec_sha256"], "prospective.arm.plan_spec_sha256")
            _repo_path(entry["plan_spec_ref"], "prospective.arm.plan_spec_ref")
            _repo_path(entry["output"], "prospective.arm.output", output=True)
            mapped_ids.append(entry["arm_id"])
            require(entry["trajectory_id"] not in trajectory_ids, "Duplicate prospective trajectory_id")
            trajectory_ids.add(entry["trajectory_id"])
            output_key = entry["output"].casefold()
            require(output_key not in outputs, "Duplicate prospective output")
            outputs.add(output_key)
        if len(mapped_ids) != len(set(mapped_ids)) or set(mapped_ids) != set(ids):
            raise ValueError("Prospective arm mapping must match spec arms exactly once")
        if "same_run_replay" in prospective:
            paired = _object(prospective["same_run_replay"], "reference_arm_id candidate_arm_ids", "prospective.same_run_replay")
            _identifier(paired["reference_arm_id"], "prospective.same_run_replay.reference_arm_id")
            _list(paired["candidate_arm_ids"], "prospective.same_run_replay.candidate_arm_ids")
            for candidate_id in paired["candidate_arm_ids"]:
                _identifier(candidate_id, "prospective.same_run_replay.candidate_arm_ids")
            if len(set(paired["candidate_arm_ids"])) != len(paired["candidate_arm_ids"]):
                raise ValueError("Duplicate same-run candidate arm")
            roles = {arm["arm_id"]: arm["scientific_role"] for arm in spec["arms"]}
            if roles.get(paired["reference_arm_id"]) != "reference" or any(
                roles.get(candidate_id) != "candidate" for candidate_id in paired["candidate_arm_ids"]
            ):
                raise ValueError("same-run replay arms must declare reference and candidate roles")
    evidence = _object(spec["evidence"], "policy required_artifacts", "evidence")
    _reference(evidence["policy"], "evidence.policy", name="molgap-v5")
    _list(evidence["required_artifacts"], "evidence.required_artifacts")
    required = {"v5_evidence", "costs", "roles", "trace_manifest", "terminal_artifact"}
    for item in evidence["required_artifacts"]:
        _choice(item, required, "evidence.required_artifacts")
    if set(evidence["required_artifacts"]) != required or len(evidence["required_artifacts"]) != len(required):
        raise ValueError("Evidence requirements must be complete and unique")
    return json.loads(_canonical(spec))


def _canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _unique_object(pairs) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON field: {key}")
        result[key] = value
    return result


@dataclass(frozen=True, init=False)
class ExperimentSpec:
    """Immutable validated canonical snapshot for future adapters and packaging."""

    _canonical_json: str

    def __init__(self, payload: dict, *, families, addons):
        object.__setattr__(self, "_canonical_json", _canonical(
            validate_experiment_spec(payload, families=families, addons=addons)))
        object.__setattr__(self, "_families", MappingProxyType(dict(families)))

    @classmethod
    def from_json(cls, text: str, **catalogs) -> ExperimentSpec:
        return cls(json.loads(text, object_pairs_hook=_unique_object), **catalogs)

    def to_dict(self) -> dict:
        return json.loads(self._canonical_json)

    def to_json(self) -> str:
        return self._canonical_json

    def write(self, path) -> None:
        """Publish immutable canonical bytes through the existing IO owner."""
        from .io import publish_immutable_bytes
        from pathlib import Path
        publish_immutable_bytes(Path(path).absolute(), self.to_json().encode("utf-8"))

    @property
    def identity(self) -> str:
        return canonical_fingerprint(self.to_dict())

    def family_contract(self, arm_id: str) -> FamilyContract:
        """Resolve a static contract without importing or running model code."""
        return self._family_contract(arm_id, self._families)

    def _family_contract(self, arm_id: str, families) -> FamilyContract:
        for arm in self.to_dict()["arms"]:
            if arm["arm_id"] == arm_id:
                family = arm["family"]
                return families[(family["name"], family["version"])]
        raise ValueError(f"Unknown arm: {arm_id}")


# Training schedule spec: torch-free here, re-exported by family_training_recipe.
def _recipe_integer(value, name, minimum=1):
    require(type(value) is int and value >= minimum, "Invalid integer: " + name)


def _recipe_number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError("Invalid finite number: " + name)


@dataclass(frozen=True)
class ScheduleSpec:
    kind: str
    total_units: int
    minimum_lr: float = 1e-6
    warmup_units: int = 0
    reference_epochs: int = 60

    def __post_init__(self):
        if self.kind not in {"cosine_epoch", "cosine_step", "warmup_cosine_epoch",
                             "four_stage_warmup_cosine_step"}:
            raise ValueError("Unsupported frozen schedule")
        _recipe_integer(self.total_units, "schedule.total_units")
        _recipe_number(self.minimum_lr, "schedule.minimum_lr")
        _recipe_integer(self.warmup_units, "schedule.warmup_units", 0)
        _recipe_integer(self.reference_epochs, "schedule.reference_epochs")
        require(not self.kind.startswith("cosine_") or self.warmup_units == 0, "Cosine schedule has no warmup")
        if self.kind == "warmup_cosine_epoch" and not 0 < self.warmup_units < self.total_units:
            raise ValueError("Epoch warmup must leave a cosine tail")
        if self.kind == "four_stage_warmup_cosine_step" and (
                self.warmup_units != 4 or self.reference_epochs <= 4 or
                math.ceil(self.total_units * 4 / self.reference_epochs) >= self.total_units):
            raise ValueError("Four-stage warmup requires four stages and a positive prefix")

    @property
    def epoch_based(self):
        return self.kind.endswith("epoch")

    def pre_update_lr(self, unit, peak_lr):
        """Exact existing GPTrans warmup/cosine policies, parameterized by budget."""
        require(type(unit) is int, "Schedule unit must be an exact integer")
        if self.kind == "warmup_cosine_epoch":
            require(0 <= unit < self.total_units, "Epoch is outside the frozen schedule")
            if unit < self.warmup_units:
                return peak_lr * float(unit + 1) / self.warmup_units
            progress = float(unit - self.warmup_units) / max(1, self.total_units - self.warmup_units - 1)
        elif self.kind == "four_stage_warmup_cosine_step":
            require(1 <= unit <= self.total_units, "Step is outside the frozen schedule")
            warmup_steps = math.ceil(self.total_units * 4 / self.reference_epochs)
            if unit <= warmup_steps:
                stage = min(4, math.ceil(unit * self.reference_epochs / self.total_units))
                return peak_lr * stage / 4
            progress = (unit - warmup_steps) / (self.total_units - warmup_steps)
        else:
            raise ValueError("Post-update cosine is owned by the native Torch scheduler")
        return self.minimum_lr + (peak_lr - self.minimum_lr) * .5 * (1 + math.cos(math.pi * progress))
