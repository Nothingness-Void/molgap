"""Local path safety and immutable publication, without launch/controller imports."""
import os
import hashlib
import json
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from pathlib import Path
import stat
import tempfile

_READ_MEMO: ContextVar = ContextVar("molgap_read_memo", default=None)


@contextmanager
def read_memo():
    """Scope one read-only verification pass; nested scopes share the outermost memo."""
    if _READ_MEMO.get() is not None:
        yield; return
    token = _READ_MEMO.set({})
    try: yield
    finally: _READ_MEMO.reset(token)


def memoized(key, compute):
    """Reuse ``compute()`` for ``key`` inside ``read_memo``; outside it always recomputes."""
    memo = _READ_MEMO.get()
    if memo is None: return compute()
    if key not in memo: memo[key] = compute()
    return memo[key]


def memoized_read(kind: str, path: str | Path, compute):
    """``memoized`` keyed by an unchanged file (same path, inode, size, mtime)."""
    if _READ_MEMO.get() is None: return compute()
    try: info = os.stat(path)
    except OSError: return compute()
    return memoized((kind, os.fspath(path), info.st_ino, info.st_size, info.st_mtime_ns), compute)


def prefetch(function, items) -> None:
    """Run ``function`` over ``items`` on threads sharing the current ``read_memo``; errors resurface serially."""
    def warm(ctx, item):
        try: ctx.run(function, item)
        except Exception: pass
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(warm, [copy_context() for _ in items], items))


def file_digest(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    def compute() -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            while chunk := stream.read(chunk_size):
                digest.update(chunk)
        return digest.hexdigest()
    return memoized_read("sha256", path, compute)


def atomic_json_write(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(value: object, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


_WIN_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)),
                           *(f"LPT{i}" for i in range(10))})


def _safe_local(path):
    """Reject unsafe paths; every call re-checks each ancestor, never cached."""
    if type(path) is not type(Path()) or not path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected absolute concrete local Path without traversal")
    if str(path).startswith(("\\\\", "//")):
        raise ValueError("Network paths are forbidden")
    cur = str(path)
    while True:
        head, name = os.path.split(cur)
        if name and (":" in name or name.endswith((".", " ")) or any(ord(c) < 32 for c in name)
                     or name.split(".")[0].upper() in _WIN_RESERVED):
            raise ValueError("Unsafe local path component")
        try:
            info = Path(cur).lstat()
        except FileNotFoundError:
            info = None
        if info is not None and (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError("Symlink/junction/reparse paths are forbidden")
        if not name:
            break
        cur = head


def replace_retrying(source, target) -> None:
    """os.replace that rides out Windows scanners briefly holding the target open."""
    import time
    for attempt in range(5):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def publish_immutable_bytes(path: Path, payload: bytes) -> Path:
    """Share the receipt's atomic no-overwrite publication with producer metadata."""
    _safe_local(path)
    if not isinstance(payload, bytes):
        raise TypeError("Immutable publication requires exact bytes")
    output_dir = path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    def identical():
        _safe_local(path)
        if not stat.S_ISREG(path.stat().st_mode) or path.read_bytes() != payload:
            raise ValueError("Receipt retry conflict; refusing overwrite")
    if path.exists():
        identical()
        return path
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".launch-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        _safe_local(output_dir)
        try: os.link(temporary, path)
        except FileExistsError: identical()
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    return path


def copy_immutable_file(source: Path, destination: Path, *, expected_sha256: str) -> dict:
    """Copy then stream-verify; never delete the source or clobber another copy."""
    from .spec import _digest
    _digest(expected_sha256, "retained artifact SHA256")
    source, destination = Path(source).absolute(), Path(destination).absolute()
    _safe_local(source); _safe_local(destination)
    if not stat.S_ISREG(source.stat().st_mode):
        raise ValueError("Retained source identity mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not stat.S_ISREG(destination.stat().st_mode) or file_digest(destination) != expected_sha256:
            raise ValueError("Retained artifact retry conflict")
    else:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".copy-", delete=False) as handle:
                temporary, copied_digest = Path(handle.name), hashlib.sha256()
                with source.open("rb") as reader:
                    while block := reader.read(1024 * 1024):
                        handle.write(block); copied_digest.update(block)
                handle.flush(); os.fsync(handle.fileno())
            if copied_digest.hexdigest() != expected_sha256:
                raise ValueError("Copied artifact checksum mismatch; original retained")
            _safe_local(destination)
            try: os.link(temporary, destination)
            except FileExistsError:
                if file_digest(destination) != expected_sha256: raise ValueError("Concurrent retained artifact conflict")
        finally:
            if temporary is not None: temporary.unlink(missing_ok=True)
    if file_digest(source) != expected_sha256 or file_digest(destination) != expected_sha256:
        raise ValueError("Retained artifact changed during relocation")
    return {"path": str(destination), "sha256": expected_sha256, "bytes": destination.stat().st_size, "original_retained": True}


ARCHIVED_SOURCE_COMMIT = "ea538bc65e74e88b42fc60a7d935a850d5965406"
_ARCHIVED_INDEX: dict[str, frozenset[str]] = {}


def is_archived_source(repo_root: Path, rel_posix: str) -> bool:
    """True when a retired src/molgap or platforms .py file exists at the pinned immutable commit."""
    if not (rel_posix.endswith(".py") and rel_posix.startswith(("src/molgap/", "platforms/"))): return False
    key = str(Path(repo_root).resolve())
    index = _ARCHIVED_INDEX.get(key)
    if index is None:
        import subprocess
        if not (Path(key) / ".git").exists(): index = frozenset()
        else:
            out = subprocess.run(["git", "ls-tree", "-r", "--name-only", ARCHIVED_SOURCE_COMMIT, "--", "src/molgap", "platforms"], cwd=key, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            index = frozenset(out.stdout.splitlines()) if out.returncode == 0 else frozenset()
        _ARCHIVED_INDEX[key] = index
    return rel_posix in index


def read_archived_source(repo_root: Path, rel_posix: str) -> bytes | None:
    if not is_archived_source(repo_root, rel_posix): return None
    import subprocess
    out = subprocess.run(["git", "cat-file", "blob", f"{ARCHIVED_SOURCE_COMMIT}:{rel_posix}"], cwd=str(Path(repo_root).resolve()), capture_output=True, check=False)
    return out.stdout if out.returncode == 0 else None
