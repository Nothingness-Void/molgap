"""Reusable PubChemQC streaming, filtering, and molecule identity helpers."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem


ALLOWED_ELEMENTS = frozenset({"C", "H", "N", "O", "S", "F", "Cl"})


@dataclass(frozen=True)
class PubChemQCFilter:
    allowed_elements: tuple[str, ...] = tuple(sorted(ALLOWED_ELEMENTS))
    min_mw: float = 200.0
    max_mw: float = 1000.0
    state: str = "S0"
    charge: int = 0
    multiplicity: int = 1
    alpha_beta_tolerance_ev: float = 1e-6
    gap_consistency_tolerance_ev: float = 1e-5

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def formula_elements(formula: object) -> set[str]:
    if not isinstance(formula, str):
        return set()
    elements = set()
    index = 0
    while index < len(formula):
        if formula[index].isupper():
            symbol = formula[index]
            index += 1
            while index < len(formula) and formula[index].islower():
                symbol += formula[index]
                index += 1
            elements.add(symbol)
        else:
            index += 1
    return elements


def _float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def molecule_identity(smiles: object) -> tuple[str, str] | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    try:
        inchikey = Chem.MolToInchiKey(mol)
    except Exception:
        inchikey = ""
    return canonical, inchikey
