"""Catalog-bound Spec parser, the reviewed execution registry and EMA artifact names."""
from dataclasses import dataclass
from types import MappingProxyType

from .common.spec import (
    ExperimentSpec as _Spec, validate_experiment_spec as _validate, _arm as _validate_arm, _canonical,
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

# Reviewed execution interfaces: only this registry selects executable owners.
SHARED_WORKER = "molgap.family_recipe_run"


@dataclass(frozen=True)
class TrainingAddon:
    name: str
    version: str
    mode: str
    policy_hook: str | None = None


@dataclass(frozen=True)
class TrainingAdapter:
    family: tuple[str, str]
    module: str
    addons: tuple[TrainingAddon, ...]


def catalog_addons(family):
    """Derive execution registrations from the one static addon contract."""
    result = []
    for (name, version), contract in ADDONS.items():
        modes = dict(contract.execution_modes)
        require(len(modes) == len(contract.execution_modes), "Duplicate catalog execution family version")
        if contract.family == family[0] and family[1] in modes:
            result.append(TrainingAddon(name, version, modes[family[1]], contract.policy_hook))
    return tuple(result)


TRAINING_ADAPTERS = MappingProxyType({key: TrainingAdapter(key, contract.execution.module, catalog_addons(key))
                                      for key, contract in FAMILIES.items() if contract.execution is not None})


def shared_training_adapters():
    """Project the shared recipe owners without guessing a family version."""
    result = {}
    for adapter in TRAINING_ADAPTERS.values():
        if adapter.module != SHARED_WORKER:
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
