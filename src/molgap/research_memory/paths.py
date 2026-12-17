"""Confine RML filesystem access while preserving metadata URI semantics."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from urllib.parse import quote, unquote, urlparse

from molgap.common.io import file_digest, memoized  # noqa: F401  shared owner
from molgap.evidence_pointers import ALLOWED_REMOTE_SCHEMES


@lru_cache(maxsize=16)
def _resolved_root(repo_root: str) -> Path:
    return Path(repo_root).resolve()


ARCHIVED_REGISTRY = "research_memory/archived_artifacts.json"
_archived_skips: list[str] | None = None  # set only inside tolerate_archived_records


@contextmanager
def tolerate_archived_records():
    """U11: inside this block a missing artifact under a registered archived prefix is skipped and listed, never restored."""
    global _archived_skips
    previous, _archived_skips = _archived_skips, []
    try:
        yield _archived_skips
    finally:
        _archived_skips = previous


def archived_prefix(root: str | Path, rel: str) -> str | None:
    """The registered prefix covering `rel` (exact match on a path or a folder), noted as skipped; None when not tolerated."""
    if _archived_skips is None:
        return None
    registry = Path(root) / ARCHIVED_REGISTRY
    try:
        listed = json.loads(registry.read_text(encoding="utf-8"))["archived"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for prefix in listed:
        if rel == prefix or rel.startswith(prefix.rstrip("/") + "/"):
            _archived_skips.append(rel)
            return prefix
    return None


def repo_local_path(repo_root: str | Path, value: str | Path) -> Path:
    """Reject traversal before normalization and escapes through existing links."""
    root = _resolved_root(str(repo_root))
    raw = str(value)
    if not raw or "://" in raw:
        raise ValueError("a local filesystem path is required, not a metadata URI")
    if ".." in Path(raw).parts or ".." in PureWindowsPath(raw).parts:
        raise ValueError(f"repository path traversal is forbidden: {value}")
    spelling = os.path.normcase(os.path.normpath(os.path.join(root, raw)))  # one key per lexical path
    path = memoized(("resolve", spelling), lambda: (root / value).resolve())
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"filesystem path escapes repository: {value}") from exc
    return path


def resolve_repo_pointer(repo_root: str | Path, pointer: str) -> Path | None:
    """Remote metadata stays unresolved; local pointers use the shared boundary."""
    parsed = urlparse(pointer)
    if parsed.scheme in ALLOWED_REMOTE_SCHEMES:
        return None
    if parsed.scheme == "repo":
        pointer = f"{parsed.netloc}{parsed.path}".lstrip("/")
    elif parsed.scheme and not PureWindowsPath(pointer).drive:
        raise ValueError(f"unsupported pointer scheme: {pointer}")
    path = repo_local_path(repo_root, pointer)
    if not memoized(("is_file", path), path.is_file):
        from molgap.common.io import is_archived_source
        rel = path.relative_to(_resolved_root(str(repo_root))).as_posix()
        if not is_archived_source(_resolved_root(str(repo_root)), rel) and not archived_prefix(repo_root, rel):
            raise ValueError(f"required repository pointer is missing: {pointer}")
    return path


def bound_artifact_path(root: str | Path, pointer: str | Path) -> Path:
    """Resolve retained bytes, keeping metadata confined to ``repo_local_path``.

    Existing external locators may name an absolute file on this machine. They
    confer neither portability nor availability elsewhere; every consumer still
    verifies the frozen digest. No network retrieval or fallback is performed.
    """
    raw = str(pointer)
    if not raw.startswith("external://"):
        return repo_local_path(root, pointer)
    parsed = urlparse(raw)
    if parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("external artifact requires an absolute local path without a host")
    value = unquote(parsed.path)
    if len(value) >= 4 and value[0] == "/" and PureWindowsPath(value[1:]).drive:
        value = value[1:]
    path = Path(value)
    if not path.is_absolute() or path == Path(path.anchor):
        raise ValueError("external artifact requires an absolute file path")
    from molgap.common.io import _safe_local
    _safe_local(path)
    return path.resolve()


def artifact_locator(root: str | Path, path: str | Path) -> str:
    """Use a portable repo pointer when possible, otherwise explicit local custody."""
    path = Path(path).absolute()
    from molgap.common.io import _safe_local
    _safe_local(path)
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        locator = "external:///" + quote(path.as_posix().lstrip("/"), safe="/:")
        bound_artifact_path(root, locator)
        return locator


def verify_bound_artifact(root: Path, pointer: str, expected_sha256: str) -> None:
    external = pointer.startswith("external://")
    path = bound_artifact_path(root, pointer) if external else resolve_repo_pointer(root, pointer)
    if path is None:
        raise ValueError(f"bound artifact must be repository-local: {pointer}")
    if not external and not path.is_file():
        from molgap.common.io import read_archived_source
        rel = path.relative_to(_resolved_root(str(root))).as_posix()
        raw = memoized(("arch_blob", str(root), rel), lambda: read_archived_source(root, rel))
        if raw is None and archived_prefix(root, rel):
            return
        if raw is None:
            raise ValueError(f"required repository pointer is missing: {pointer}")
        lf = b"\0" if b"\0" in raw else raw.replace(b"\r\n", b"\n")
        digests = {hashlib.sha256(raw).hexdigest()} | (set() if b"\0" in lf else {hashlib.sha256(f).hexdigest() for f in (lf, lf.replace(b"\n", b"\r\n"))})
        if expected_sha256 not in digests:
            raise ValueError(f"bound artifact SHA mismatch: {pointer}")
        return
    if file_digest(path) == expected_sha256:
        return
    # autocrlf: any NUL-free HEAD file matches its uniform LF/CRLF form (attributes ignored); external, mixed-ending bytes stay exact.
    lf = b"\0" if external else path.read_bytes().replace(b"\r\n", b"\n")
    if b"\0" in lf or expected_sha256 not in {hashlib.sha256(f).hexdigest() for f in (lf, lf.replace(b"\n", b"\r\n"))} \
            or subprocess.run(["git", "cat-file", "-e", f"HEAD:./{path.relative_to(_resolved_root(str(root))).as_posix()}"],
                              cwd=root, capture_output=True).returncode:
        raise ValueError(f"bound artifact SHA mismatch: {pointer}")
