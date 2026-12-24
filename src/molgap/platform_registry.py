"""Platforms register themselves: platforms/<name>/platform.json is the descriptor (plain data, host side only).

Workers get no platforms/ tree, so every lookup there is empty; code that runs on a worker must not need a descriptor to stay safe."""
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib import import_module
from pathlib import Path

PLAN_KEY = "kaggle"  # Frozen editable-input wire key.
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def _scan(root: str) -> dict:
    found = {}
    for path in sorted(Path(root, "platforms").glob("*/platform.json")):
        desc = json.loads(path.read_text(encoding="utf-8"))
        if desc.get("name") != path.parent.name:
            raise ValueError(f"{path}: name must equal the directory name")
        found[desc["name"]] = desc
    return found


def all_platforms(repo_root=None) -> dict:
    """Descriptors of the package tree, then of repo_root (a test repo may carry its own platform)."""
    found = dict(_scan(str(_PACKAGE_ROOT)))
    if repo_root is not None and Path(repo_root).resolve() != _PACKAGE_ROOT:
        found.update(_scan(str(Path(repo_root).resolve())))
    return found


def get(name, repo_root=None) -> dict:
    try:
        return all_platforms(repo_root)[name]
    except KeyError:
        raise ValueError(f"No registered platform {name!r}") from None


def field_union(key) -> tuple:
    """Package-tree only, so a repo under test cannot change shared inventories."""
    return tuple(sorted({v for d in _scan(str(_PACKAGE_ROOT)).values() for v in ((d[key],) if isinstance(d.get(key), str) else d.get(key, ()))}))


def default_platform():
    marked = [d for d in _scan(str(_PACKAGE_ROOT)).values() if d.get("default")]
    if len(marked) != 1:
        raise ValueError("Exactly one platform descriptor must be the default")
    return marked[0]


def flag(name, key, repo_root=None) -> bool:
    """A boolean descriptor field; False for an unregistered platform (a worker has no platforms/ tree)."""
    return bool(all_platforms(repo_root).get(name, {}).get(key))


def backend(name, repo_root=None):
    """The platform's local workflow preparation module."""
    module = get(name, repo_root).get("workflow_module")
    if not module:
        raise ValueError("No registered local workflow preparation adapter for this platform")
    return import_module(module)


def resources(root) -> dict:
    """{name: the descriptor's "resources" facts} of the tree at root only: a copied tree must not reach other monitors."""
    return {name: desc["resources"] for name, desc in _scan(str(Path(root).resolve())).items() if "resources" in desc}


def platform_name(spec) -> str | None:
    """experiment.json names its platform as platform.name or, in the prospective form, profile.platform."""
    return next((part[key] for block, key in (("platform", "name"), ("profile", "platform"))
                 if isinstance(part := spec.get(block), dict) and part.get(key)), None)


def resource_monitor(name):
    return import_module(f"platforms.{name}.resource_monitor")


def collect_resources(facts_by_name, enabled):
    def alert(rule, target, detail):
        return {"rule": rule, "target": target, "detail": str(detail)[:200]}

    def probe(name):
        try:
            return resource_monitor(name).collect(alert)
        except Exception as error:
            return [alert("source_error", name, f"{type(error).__name__}: {error}")], None

    names = [n for n, f in facts_by_name.items() if f.get("monitor")]
    state = {n: f"not asked: {facts_by_name[n]['opt_in']}; add --{n}" for n in names
             if facts_by_name[n].get("opt_in") and n not in enabled}
    live = [n for n in names if n not in state]
    with ThreadPoolExecutor(max(1, len(live))) as pool:  # independent probes; platform order kept
        found = dict(zip(live, pool.map(probe, live)))
    return {"alerts": [a for n in live for a in found[n][0]], **{n: state[n] if n in state else found[n][1] for n in names}}
