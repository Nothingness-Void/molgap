"""Account selection for monitors, new pushes and frozen receipts."""
import json
import os
from pathlib import Path
from .common.kaggle import api_for_credentials
from .platform_registry import get

DEFAULT_PROFILE = Path("D:/molgap-machine-profile.json")
DEFAULT_KEY_DIR = Path(os.environ.get("MOLGAP_KAGGLE_KEY_DIR", "D:/\u4e0b\u8f7d/Key"))


def read_credentials(path):
    from .common.io import _safe_local
    from .common.spec import _unique_object
    path = Path(path).absolute()
    _safe_local(path)
    if any((parent / ".git").exists() for parent in path.parents):
        raise ValueError("Keep Kaggle credentials outside Git checkouts")
    value = json.loads(path.read_bytes(), object_pairs_hook=_unique_object,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    if type(value) is not dict or not all(type(value.get(key)) is str and value[key] for key in ("username", "key")):
        raise ValueError("Kaggle credential file is incomplete")
    return value


def _resolve_targets(cred_args: list[str] | None, key_dir: Path) -> list[tuple[str, Path]]:
    if not cred_args:
        return [(label, key_dir / rel) for label, rel in get("kaggle")["accounts"].items()]
    result = []
    for item in cred_args:
        label, sep, value = item.partition("=")
        path = Path((value if sep else item).strip())
        result.append((label.strip() if sep else path.parent.name, path))
    return result


def _load_accounts(key_dir: Path, cred_overrides: list[str] | None) -> dict[str, tuple[Path, dict]]:
    rows = ((path, read_credentials(path)) for _, path in _resolve_targets(cred_overrides, key_dir) if path.is_file())
    return {raw["username"]: (path, raw) for path, raw in rows}


def _matches(path, owner):
    try:
        return read_credentials(path)["username"] == owner
    except (OSError, ValueError):
        return False


def resolve_owner_credentials(owner: str, explicit: Path | None = None, *, profile_path: Path | None = DEFAULT_PROFILE,
                              key_dir: Path | None = None) -> Path:
    """Return a credential file whose username equals owner; never returns or prints the key."""
    if explicit is not None:
        if read_credentials(explicit)["username"] != owner:
            raise ValueError(f"Credential username does not match requested owner {owner!r}")
        return Path(explicit)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8")) if profile_path and Path(profile_path).is_file() else {}
    mapped = (profile.get("kaggle_credentials") or {}).get(owner)
    candidates = [Path(mapped)] if mapped else []
    candidates.extend(p for _, p in _resolve_targets(None, key_dir or DEFAULT_KEY_DIR))
    for path in candidates:
        if _matches(path.expanduser(), owner):
            return path.expanduser()
    raise ValueError(f"No Kaggle credential file found for owner {owner!r}; pass --credentials")


class CredentialBindingError(ValueError):
    """A frozen receipt requires its own account."""


def receipt_credential(paths, account):
    entries = paths.credentials.get("kaggle", {})
    if account in entries:
        path = entries[account]
        if not path.is_file():
            raise CredentialBindingError(f"kaggle_credentials file mapped for account {account} does not exist")
        return path
    pattern = get("kaggle")["credential_glob"]
    for root in sorted({p.parent.parent for p in entries.values()}):
        for path in sorted(root.glob(pattern)):
            if _matches(path, account):
                return path
    raise CredentialBindingError(f"No kaggle_credentials entry for receipt account {account}. Pass --credentials.")
