"""Reviewed family/addon capabilities, read from the files in model_families/.

Parsing and IO live in common. A new family is a new file there, no edit here.
"""
from importlib import import_module
from pkgutil import iter_modules
from types import MappingProxyType

from . import model_families


def _discover():
    families, addons, sources, artifacts = {}, {}, [], set()
    for name in sorted(info.name for info in iter_modules(model_families.__path__)):
        module = import_module(model_families.__name__ + "." + name)
        contract = module.FAMILY
        key = (contract.name, contract.version)
        if key in families or set(module.ADDONS) & set(addons):
            raise ValueError("Duplicate family or addon registration: " + name)
        if contract.execution is not None:
            if contract.execution.artifact_adapter in artifacts:
                raise ValueError("Duplicate artifact adapter registration: " + name)
            artifacts.add(contract.execution.artifact_adapter)
        families[key] = contract
        addons.update(module.ADDONS)
        sources.append("src/molgap/model_families/" + name + ".py")
    if not families:
        raise ImportError("model_families holds no contract file; the source package is incomplete")
    return MappingProxyType(families), MappingProxyType(addons), ("src/molgap/model_families/__init__.py", *sources)


# Sealed K1, edge_state_gps and gptrans_t/1 entries are archived at git tag
# pre-infra-slim-20261209.
FAMILIES, ADDONS, FAMILY_SOURCE_FILES = _discover()

# Families whose models expose the typed slots; K1 slot shapes remain for retained addons.
SUBSTRATE_FAMILIES = frozenset({"neural_atom_k1", *(
    c.name for c in FAMILIES.values() if c.execution is not None and c.execution.substrate)})
