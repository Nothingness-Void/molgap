"""Catalog-bound Spec parser, the reviewed execution registry and EMA artifact names."""
from dataclasses import dataclass
import json
import re
from types import MappingProxyType

from .common.spec import (
    ExperimentSpec as _Spec, FamilyContract, AddonContract, AddonConfigField,
    SCHEMA_VERSION, SCHEMA_VERSION_V2, TERMINAL_PROTOCOL,
    EDGE_STATE_BASE_LAYERS, EDGE_STATE_MIN_LAYERS, EDGE_STATE_MAX_LAYERS,
    validate_addon_config, validate_experiment_spec as _validate, _arm as _validate_arm,
    _object, _text, _digest, _identifier, _integer, _choice, _reference, _list,
    _repo_path, _canonical, _unique_object,
)
from .common.spec import require
from .experiment_catalog import FAMILIES, ADDONS


def _arm(arm):
    return _validate_arm(arm, families=FAMILIES, addons=ADDONS)


def validate_experiment_spec(payload):
    return _validate(payload, families=FAMILIES, addons=ADDONS)


@dataclass(frozen=True, init=False)
class ExperimentSpec(_Spec):
    """Existing import/constructor retained; catalog is not a machine adapter."""

    def __init__(self, payload):
        # Keep the wire-only snapshot checked by existing launch/model adapters.
        object.__setattr__(self, "_canonical_json", _canonical(validate_experiment_spec(payload)))

    def family_contract(self, arm_id):
        return self._family_contract(arm_id, FAMILIES)

    @classmethod
    def from_frozen_json(cls, text):
        """Read retained declaration data; package/receipt owners bind its bytes.

        This does not register an addon or admit a new package or execution.
        """
        payload = json.loads(text, object_pairs_hook=_unique_object)
        spec = object.__new__(cls)
        object.__setattr__(spec, "_canonical_json", _canonical(
            _validate(payload, families=FAMILIES, addons=ADDONS, _frozen=True)))
        return spec


# Reviewed execution interfaces: only this registry selects executable owners.
@dataclass(frozen=True)
class TrainingAddon:
    """Reviewed execution delta; declaration and source identity stay with Spec."""
    name: str
    version: str
    mode: str
    extra_source_files: tuple[str, ...] = ()
    apply_hook: str | None = None
    policy_hook: str | None = None


@dataclass(frozen=True)
class TrainingAdapter:
    family: tuple[str, str]
    module: str
    artifact_adapter: str
    addons: tuple[TrainingAddon, ...]
    serialization_modules: tuple[str, ...] = ()
    source_files: tuple[str, ...] = ()
    model_factory: str | None = None
    target_identity_in_completion: bool = False
    profile_adapter: str | None = None
    cpu_synthetic_only: bool = False

    def __post_init__(self):
        # Preserve reviewed legacy tuple registrations while exposing typed hooks.
        addons = tuple(a if isinstance(a, TrainingAddon) else TrainingAddon(a[0], "1", a[1])
                       for a in self.addons)
        object.__setattr__(self, "addons", addons)
        if not self.source_files:
            object.__setattr__(self, "source_files",
                               ("src/" + self.module.replace(".", "/") + ".py",))

    @property
    def addon_modes(self) -> tuple[tuple[str, str], ...]:
        return tuple((addon.name, addon.mode) for addon in self.addons)

    def addon(self, name: str, version: str = "1") -> TrainingAddon:
        match = next((a for a in self.addons if (a.name, a.version) == (name, version)), None)
        require(match is not None, "Addon has no executable family adapter")
        return match

    def mode(self, arm: dict) -> str:
        addons = arm["addons"]
        if not addons:
            return "reference"
        if self.module == "molgap.family_training_runner":
            entries = [self.addon(a["name"], a["version"]) for a in addons]
            if any(entry.apply_hook is not None for entry in entries):
                require(all((entry.apply_hook is not None for entry in entries)), "Slot composition cannot mix frozen mode dispatch")
                return "composed"
        if self.model_factory is not None:
            modes = [self.addon(a["name"], a["version"]).mode for a in addons]
            return modes[0] if len(modes) == 1 else "composed"
        require(len(addons) == 1, "Execution requires one supported addon")
        return self.addon(addons[0]["name"], addons[0]["version"]).mode


def _hook_source(hook: str) -> str:
    if type(hook) is not str or re.fullmatch(r"molgap(?:\.[A-Za-z_][A-Za-z0-9_]*)+:[A-Za-z_][A-Za-z0-9_]*", hook) is None:
        raise ValueError("Expected a reviewed molgap module:function hook")
    return "src/" + hook.split(":", 1)[0].replace(".", "/") + ".py"


def catalog_addons(family):
    """Read-only execution projection of the single human-maintained catalog."""
    result=[]
    for (name,version), contract in ADDONS.items():
        if contract.family != family[0]:
            continue
        modes=dict(contract.execution_modes)
        require(len(modes) == len(contract.execution_modes), "Duplicate catalog execution family version")
        if family[1] in modes:
            result.append(TrainingAddon(name,version,modes[family[1]],contract.extra_source_files,
                                        contract.apply_hook,contract.policy_hook))
    return tuple(result)


def _catalog_training_adapters():
    result={}
    for key, contract in FAMILIES.items():
        entry=contract.execution
        if entry is None:
            continue
        require(entry.model_factory is None, "Graph-screen model factories are archived at git tag pre-infra-slim-20261209")
        adapter=TrainingAdapter(key,entry.module,entry.artifact_adapter,catalog_addons(key),
            entry.serialization_modules,entry.source_files,entry.model_factory,
            entry.target_identity_in_completion,entry.profile_adapter,entry.cpu_synthetic_only)
        result[key]=adapter
    return result


TRAINING_ADAPTERS = MappingProxyType(_catalog_training_adapters())


def training_adapter(arm: dict) -> TrainingAdapter:
    key = (arm["family"]["name"], arm["family"]["version"])
    try:
        adapter = TRAINING_ADAPTERS[key]
    except KeyError as exc:
        raise ValueError(f"Family {key} has declaration/model support only; no training adapter") from exc
    adapter.mode(arm)
    return adapter


def validate_family_addons(family, addons):
    """Reuse static Spec/execution registrations for accelerated slot composition."""
    adapter = shared_training_adapters()[family]
    names, groups = set(), set()
    for addon in addons:
        require(not (type(addon) is not dict or set(addon) != {'name', 'version', 'config', 'source_sha256'}), "Invalid reviewed slot declaration")
        entry = adapter.addon(addon["name"], addon["version"])
        contract = ADDONS[(addon["name"], addon["version"])]
        if (entry.apply_hook is None or addon["name"] in names or
                contract.exclusive_group in groups or contract.single_addon):
            raise ValueError("Unsupported ordered slot composition")
        validate_addon_config(contract, addon["config"], name=addon["name"])
        _digest(addon["source_sha256"], "addon source")
        names.add(addon["name"])
        groups.add(contract.exclusive_group)
    return adapter


def shared_training_adapters():
    """Project the shared recipe owners without guessing a family version."""
    result = {}
    for adapter in TRAINING_ADAPTERS.values():
        if adapter.module != "molgap.family_training_runner" or adapter.model_factory is not None:
            continue
        name = adapter.family[0]
        if name in result:
            raise ValueError("Ambiguous shared training family version: " + name)
        result[name] = adapter
    return MappingProxyType(result)


# Artifact names of the auxiliary EMA weights a shared recipe may retain.
def ema_label(decay):
    """One stable text key for a decay in checkpoints, artifacts and roles."""
    return repr(float(decay))


def aux_ema_names(decay):
    label = ema_label(decay)
    slug = label.replace(".", "p")
    return (label, slug, f"selected_model_ema_{slug}", f"predictions_ema_{slug}",
            f"selected_model_ema{label}.pt", f"development_predictions_ema{label}.pt", f"ema_{slug}_dev_metric")


AUX_EMA_ROLES = {d: aux_ema_names(d)[2:4] for d in (.999, .9999)}


AUX_EMA_FILES = tuple(f for d in (.999, .9999) for f in aux_ema_names(d)[4:6])
