"""Deterministic discovery of explicit RML and V5 records."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, fields
from pathlib import Path
from molgap.common.io import prefetch, read_memo
from .paths import repo_local_path


@dataclass(frozen=True)
class DiscoveredRecords:
    evidence: tuple[Path, ...]
    trajectories: tuple[Path, ...]
    costs: tuple[Path, ...]
    roles: tuple[Path, ...]
    traces: tuple[Path, ...]
    ready: tuple[Path, ...]
    comparison_prelaunch: tuple[Path, ...] = ()
    comparison_readiness: tuple[Path, ...] = ()
    reference_bundles: tuple[Path, ...] = ()
    target_transform_assets: tuple[Path, ...] = ()


def walk_experiments(root: Path, visit) -> None:
    """Visit entries as Path.glob("experiments/**/*") yields them (descend junctions, not symlinks).

    ``direct`` marks an entry whose whole path has no link or junction, so it is its own resolved path.
    """
    def scan(directory: str, parent: str, plain: bool) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = list(iterator)
        except PermissionError:
            return
        for entry in entries:
            name, linked, is_dir = os.path.normcase(entry.name), entry.is_symlink(), entry.is_dir()
            direct = plain and not linked and not (os.name == "nt" and stat.FILE_ATTRIBUTE_REPARSE_POINT
                                                   & entry.stat(follow_symlinks=False).st_file_attributes)
            visit(entry, name, parent, is_dir, direct)
            if is_dir and name != "__pycache__" and not linked:
                scan(entry.path, name, direct)

    experiments = root / "experiments"
    if experiments.is_dir():
        scan(str(experiments), "experiments", experiments.resolve() == experiments)


@read_memo()
def discover_records(repo_root: str | Path) -> DiscoveredRecords:
    root = Path(repo_root).resolve()
    paths = {field.name: set() for field in fields(DiscoveredRecords)}
    names = {"v5_evidence.json": "evidence", "trajectory.json": "trajectories", "trace_manifest.json": "traces",
        "comparison_readiness_prelaunch.json": "comparison_prelaunch",
        "comparison_readiness.json": "comparison_readiness", "reference_bundle.json": "reference_bundles",
        "target_transform.json": "target_transform_assets"}
    finalized = set()

    def collect(path: Path, *, suffix_only: bool = False, entry: os.DirEntry | None = None) -> None:
        exists = (lambda: True) if entry is not None else path.exists  # link-free entries are resolved
        name, parent = os.path.normcase(path.name), os.path.normcase(path.parent.name)
        kinds = set()
        if not suffix_only and name in names and exists():
            kinds.add(names[name])
        draft = parent == "roles" and (name == "audit_map.json" or name.startswith("roles_"))
        if parent in {"costs", "roles"} and name.endswith(".json") and not draft:
            kinds.add(parent)
        elif parent == "handoff" and name == os.path.normcase("READY_FOR_DESKTOP.json"):
            if exists():
                kinds.add("ready")
        if kinds:
            local = path if entry is not None else repo_local_path(root, path)
            if entry.is_file() if entry is not None else local.is_file():
                for kind in kinds:
                    paths[kind].add(local)
        if not suffix_only and name == "rml_finalized" and exists():
            finalized.add(path if entry is not None else repo_local_path(root, path))

    lexical, ready_name = {*names, "rml_finalized"}, os.path.normcase("READY_FOR_DESKTOP.json")

    def visit(entry: os.DirEntry, name: str, parent: str, is_dir: bool, direct: bool) -> None:
        # Match lexical names before building paths or resolving links, as the original glob selectors did.
        if (name in lexical or (parent in {"costs", "roles"} and name.endswith(".json"))
                or (parent == "handoff" and name == ready_name)):
            collect(Path(entry.path), entry=entry if direct else None)
        # Recursive glob does not descend symbolic links, but the explicit
        # costs/roles/handoff suffixes historically inspect their direct children.
        if is_dir and name in {"costs", "roles", "handoff"} and entry.is_symlink():
            path = Path(entry.path)
            if name in {"costs", "roles"}:
                for child in path.glob("*.json"):
                    collect(child, suffix_only=True)
            else:
                collect(path / "READY_FOR_DESKTOP.json", suffix_only=True)

    walk_experiments(root, visit)
    from .published import current_finalized_directory, verified_receipt

    prefetch(verified_receipt, sorted(finalized))
    inventory = {kind: set(candidates) for kind, candidates in paths.items()}
    checked_owners = set()
    for directory in sorted(finalized):
        receipt = verified_receipt(directory)
        owner = (repo_local_path(root, receipt["prospective_ref"]).parent
                 if receipt.get("prospective_ref") else directory.parent)
        if owner not in checked_owners:
            current_finalized_directory(root, owner)
            checked_owners.add(owner)
        for published, original in receipt["replacements"].items():
            old = repo_local_path(root, original)
            old.relative_to(owner.resolve())
            for kind, candidates in paths.items():
                if directory / published in inventory[kind]:
                    candidates.discard(old)
    return DiscoveredRecords(**{name: tuple(sorted(values)) for name, values in paths.items()})
