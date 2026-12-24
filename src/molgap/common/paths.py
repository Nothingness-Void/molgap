"""One portable relative-path check, reused by descriptors and transport."""
import os
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import quote, unquote, urlparse
from .io import memoized
from .spec import _text, require


class MachinePaths:
    """Machine-local locations, never scientific identities or role authority."""
    def __init__(self, *, python, data_root, artifact_root, scratch_root, **groups):
        from .io import _safe_local
        from .spec import _identifier
        self.python = Path(python)
        self.data_root, self.artifact_root, self.scratch_root = (
            Path(p) for p in (data_root, artifact_root, scratch_root))
        for path in (self.python, self.data_root, self.artifact_root, self.scratch_root):
            _safe_local(path)
            if path == Path(path.anchor):
                raise ValueError("A drive/filesystem root is not a machine storage location")
        roots = (self.data_root, self.artifact_root, self.scratch_root)
        if any(a == b or a.is_relative_to(b) or b.is_relative_to(a)
               for i, a in enumerate(roots) for b in roots[i + 1:]):
            raise ValueError("Data, artifact and scratch roots must be separate")
        if not self.python.is_file():
            raise ValueError("Configured dependency interpreter is missing")
        # <platform>_credentials remains readable when that plugin is uninstalled.
        self.credentials = {}
        for field, entries in groups.items():
            name = field.removesuffix("_credentials")
            if name == field or not name:
                raise ValueError(f"Unknown machine profile field: {field}")
            _identifier(name, "credential platform")
            if type(entries) is not dict:
                raise ValueError(f"{field} must map account slugs to paths")
            paths = self.credentials[name] = {}
            for account, raw in entries.items():
                _identifier(account, "credential account")
                if not isinstance(raw, (str, Path)) or not Path(raw).is_absolute():
                    raise ValueError(f"{field} paths must be absolute")
                paths[account] = Path(raw)
                _safe_local(paths[account])

    @classmethod
    def from_file(cls, path):
        import json
        from .io import _safe_local
        from .spec import _object, _unique_object
        path = Path(path).absolute()
        _safe_local(path)
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        groups = {k: value.pop(k) for k in list(value) if k.endswith("_credentials")} if type(value) is dict else {}
        _object(value, "format python data_root artifact_root scratch_root", "machine profile")
        if value.pop("format") != "molgap-machine-paths-v1":
            raise ValueError("Unknown machine profile")
        return cls(**value, **groups)

    def outside_checkout(self, repo_root):
        from .io import _safe_local
        root = Path(repo_root).absolute()
        _safe_local(root)
        for path in (self.data_root, self.artifact_root, self.scratch_root):
            if path.is_relative_to(root) or root.is_relative_to(path):
                raise ValueError("New task storage must not overlap the selected code checkout")
        return self

    def run_directory(self, run_id, attempt_id):
        from .spec import _identifier
        from .io import _safe_local
        _identifier(run_id, "run_id")
        _identifier(attempt_id, "attempt_id")
        path = self.artifact_root / "runs" / run_id / attempt_id
        _safe_local(path)
        return path


def validate_relative_path(value: Any) -> None:
    _text(value, "descriptor path")
    # Portable repository-relative spelling avoids host-dependent drive/ADS and
    # separator interpretation; repo_local_path additionally checks symlinks.
    if "\\" in value or ":" in value or value.startswith("/"):
        raise ValueError("descriptor paths must be repository-relative POSIX paths")
    for part in value.split("/"):
        if (part in {"", ".", ".."} or part.endswith((" ", "."))
                or any(ord(c) < 32 or c in '<>"|?*' for c in part)
                or PureWindowsPath(part).is_reserved()):
            raise ValueError("invalid descriptor path or path traversal")


@lru_cache(maxsize=16)
def _resolved_root(repo_root: str) -> Path:
    return Path(repo_root).resolve()


def repo_local_path(repo_root: str | Path, value: str | Path) -> Path:
    """Reject traversal before normalization and escapes through existing links."""
    root = _resolved_root(str(repo_root))
    raw = str(value)
    require(not (not raw or "://" in raw), "a local filesystem path is required, not a metadata URI")
    require(not (".." in Path(raw).parts or ".." in PureWindowsPath(raw).parts), f"repository path traversal is forbidden: {value}")
    spelling = os.path.normcase(os.path.normpath(os.path.join(root, raw)))  # one key per lexical path
    path = memoized(("resolve", spelling), lambda: (root / value).resolve())
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"filesystem path escapes repository: {value}") from exc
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
    require(not (parsed.netloc or parsed.query or parsed.fragment), "external artifact requires an absolute local path without a host")
    value = unquote(parsed.path)
    if len(value) >= 4 and value[0] == "/" and PureWindowsPath(value[1:]).drive:
        value = value[1:]
    path = Path(value)
    require(not (not path.is_absolute() or path == Path(path.anchor)), "external artifact requires an absolute file path")
    from .io import _safe_local
    _safe_local(path)
    return path.resolve()


def artifact_locator(root: str | Path, path: str | Path) -> str:
    """Use a portable repo pointer when possible, otherwise explicit local custody."""
    path = Path(path).absolute()
    from .io import _safe_local
    _safe_local(path)
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        locator = "external:///" + quote(path.as_posix().lstrip("/"), safe="/:")
        bound_artifact_path(root, locator)
        return locator
