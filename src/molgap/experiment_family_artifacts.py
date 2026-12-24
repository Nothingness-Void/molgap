"""Static family differences for the shared, metadata-only output inspector.

These profiles describe the new output protocol, not every historical runner.
Registering one does not provide a trainer or authorize execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .experiment_catalog import FAMILIES


@dataclass(frozen=True)
class ArtifactAdapter:
    name: str
    family: tuple[str, str]
    resume_keys: tuple[str, ...]
    ema_required: bool
    protocol: str = "screen"
    inspector: str | None = None  # "module:function"; the output owner is selected, never imported statically


# Retired profiles kept only so retained outputs stay readable.
_RETAINED = {name: ArtifactAdapter(name, family, resume, ema, *rest) for name, family, resume, ema, *rest in (
    ("k1-session-v1", ("neural_atom_k1", "3"), ("model", "optimizer", "scheduler", "rng_state"), False,
     "family-session", "molgap.family_training_outputs:inspect_session_output"),
    ("k1-screen-v1", ("neural_atom_k1", "2"), ("model", "optimizer", "scheduler", "rng_state"), False),
    ("k1-v1", ("neural_atom_k1", "1"), ("model", "optimizer", "scheduler", "rng_state"), False),
    ("gptrans-v1", ("gptrans_t", "1"), ("model", "ema", "optimizer", "rng_state"), True),
)}
_CURRENT = {e.artifact_adapter: ArtifactAdapter(e.artifact_adapter, key, e.resume_keys, e.ema_required,
                                                e.artifact_protocol, e.inspector)
            for key, c in FAMILIES.items() if (e := c.execution) is not None}
if set(_CURRENT) & set(_RETAINED):
    raise ValueError("A family file reuses a retired artifact adapter name")
ADAPTERS = MappingProxyType({**_RETAINED, **_CURRENT})


def session_inspector(family: tuple[str, str]) -> str | None:
    return next((a.inspector for a in ADAPTERS.values() if a.family == family and a.inspector), None)


def artifact_adapter(name: str, family: tuple[str, str]) -> ArtifactAdapter:
    try:
        adapter = ADAPTERS[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported artifact adapter: {name}") from exc
    if adapter.family != family:
        raise ValueError("Artifact adapter/family mismatch")
    return adapter
