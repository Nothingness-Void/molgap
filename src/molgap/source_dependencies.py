"""Deterministic source closure from reviewed roots, without importing code.

The resulting list is input to the existing immutable packager. Registry roots
remain reviewed; AST discovery removes per-addon transitive file bookkeeping.
Dynamic imports are reported and still require registry/runtime qualification.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat

from .common.io import _safe_local
from .common.spec import require


@dataclass(frozen=True)
class DependencyClosure:
    roots: tuple[str, ...]
    source_files: tuple[str, ...]
    external_modules: tuple[str, ...]
    dynamic_imports: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


_BLOCKED_PARTS = frozenset({
    ".git", ".ssh", ".aws", ".azure", "credential", "credentials", "secret",
    "secrets", "key", "keys", "password", "passwords", "token", "tokens",
    "data", "dataset", "datasets", "checkpoint",
    "checkpoints", "_records", "records", "output", "outputs", "result",
    "results", "artifacts", "receipt", "receipts",
})
_BLOCKED_SUFFIXES = frozenset({
    ".pem", ".key", ".p12", ".pfx", ".pt", ".pth", ".ckpt", ".pkl",
    ".pickle", ".npy", ".npz", ".parquet", ".csv", ".tsv", ".sdf",
    ".h5", ".hdf5", ".sqlite", ".db", ".zip", ".gz", ".tar",
})


def _name(value) -> str:
    # Reject aliases instead of silently changing the caller's allowlist.
    require(not (type(value) is not str or not value or '\\' in value or (':' in value)), "Source paths must be nonempty POSIX relative strings")
    path = PurePosixPath(value)
    if (path.is_absolute() or PureWindowsPath(value).drive
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or any(ord(c) < 32 for c in value)
            or any(part.endswith((".", " ")) for part in path.parts)):
        raise ValueError(f"Unsafe source path: {value}")
    lowered = [part.lower() for part in path.parts]
    tokens = {token for part in lowered for token in re.split(r"[._-]+", part)}
    # A Python module under the reviewed package is source, even when its
    # responsibility is data/checkpoint IO. Directories and credential names
    # retain their existing confinement; artifact payload suffixes stay blocked.
    if (value.startswith(("src/molgap/", "platforms/")) and path.suffix == ".py"
            and path.name == path.name.lower()):
        io_tokens = {"data", "dataset", "datasets", "checkpoint", "checkpoints",
                     "records", "output", "outputs", "result", "results", "artifacts"}
        # Token model source is not an authentication payload. Credential-like
        # token names and directories remain blocked, even under the source root.
        leaf_tokens = set(re.split(r"[._-]+", lowered[-1]))
        if ("token" in leaf_tokens and path.stem not in {"token","tokens"} and
                not leaf_tokens & {"auth","access","refresh","bearer","api","private"}):
            io_tokens.add("token")
        lowered = [part for part in lowered if part not in io_tokens]
        directory_tokens = {token for part in lowered[:-1] for token in re.split(r"[._-]+", part)}
        filename_tokens = set(re.split(r"[._-]+", lowered[-1])) - io_tokens
        tokens = directory_tokens | filename_tokens
    if (set(lowered) & _BLOCKED_PARTS or tokens & _BLOCKED_PARTS
            or any(part == ".env" or part.startswith(".env.") for part in lowered)
            or path.suffix.lower() in _BLOCKED_SUFFIXES
            or path.name.lower().startswith(("id_rsa", "id_ed25519"))):
        raise ValueError(f"Source allowlist includes reserved or sensitive path: {value}")
    return value


def _allowlist(relative_paths) -> list[str]:
    require(not isinstance(relative_paths, (str, bytes)), "Expected an explicit collection of relative paths")
    names = [_name(value) for value in relative_paths]
    require(not (not names or len(names) != len(set(names))), "Source allowlist must be nonempty and unique")
    require(len({name.casefold() for name in names}) == len(names), "Case-colliding source names are not portable")
    return names


def _source(root: Path, name: str) -> Path:
    path = root / name
    _safe_local(path)
    require(not (not path.resolve().is_relative_to(root) or not path.is_file()), f"Source must be a regular repository file: {name}")
    require(stat.S_ISREG(path.stat().st_mode), f"Nonregular source: {name}")
    return path


def _module(path: str) -> str | None:
    parts = path.split("/")
    if parts[0] == "platforms" and parts[2:3] == ["molgap"]:
        path = "src/" + "/".join(parts[2:])
    if not path.startswith("src/molgap/") or not path.endswith(".py"):
        return None
    name = path[4:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name


def _module_path(root: Path, name: str) -> str | None:
    if name != "molgap" and not name.startswith("molgap."):
        return None
    base = "src/" + name.replace(".", "/")
    # Match Python's FileFinder: a package wins over a same-named module.
    candidates = (base + "/__init__.py", base + ".py")
    for path in candidates:
        if (root / path).is_file():
            return path
    return next((p.relative_to(root).as_posix() for p in sorted(root.glob("platforms/*/" + base[4:] + ".py")) if p.is_file()), None)


def _package_paths(root: Path, name: str):
    pieces = name.split(".")
    for length in range(1, len(pieces)):
        path = "src/" + "/".join(pieces[:length]) + "/__init__.py"
        if (root / path).is_file():
            yield path


def _relative_module(path: str, level: int, name: str | None) -> str:
    module = _module(path)
    if module is None:
        raise ValueError(f"Relative import outside a reviewed package: {path}")
    package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
    pieces = package.split(".")
    if level > len(pieces):
        raise ValueError(f"Relative import escapes molgap: {path}")
    prefix = pieces[:len(pieces) - level + 1]
    return ".".join((*prefix, *((name or "").split(".") if name else ())))


def _import_nodes(tree, *, package_startup):
    if not package_startup:
        yield from ast.walk(tree)
        return
    # Importing a package does not call its lazy public API functions. Treat
    # only their startup imports as roots; explicitly selected submodules are
    # followed normally, including all function-local dependencies.
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__getattr__":
            continue
        yield node
        pending.extend(ast.iter_child_nodes(node))


def discover_source_dependencies(repo_root, roots, *, require_static=False, search_paths=()) -> DependencyClosure:
    """Follow all static imports, including imports inside functions/branches.

    Lazy package export functions are not selected by importing the package;
    select their actual implementation module as a root when using that API.
    Only ``src/molgap`` imports (and sibling modules found in ``search_paths``, the
    repo-relative script directories of an arm's PYTHONPATH) become additional source
    files. Third-party modules are named in the report, never copied from the host.
    Dynamic names cannot be inferred safely: optional strict mode rejects them.
    Existing source confinement/link/secret boundaries are applied to every file.
    Report all reachable missing internal modules together; never return a
    partial closure that could be mistaken for a publishable source package.
    """
    root = Path(repo_root).resolve()
    seeds = tuple(sorted(_allowlist(roots)))
    pending, seen, external, dynamic, edges = list(seeds), set(), set(), set(), set()
    missing = set()
    for seed in seeds:
        module = _module(seed)
        if module is not None:
            pending.extend(_package_paths(root, module))
    parsed, import_aliases = {}, {}
    # Per-call memos: each file is validated once, not once per import edge.
    allowed, sources, module_paths, package_dirs = set(), {}, {}, {}

    def allow(relative):
        if relative not in allowed:
            _allowlist([relative])
            allowed.add(relative)

    def source(relative):
        if relative not in sources:
            sources[relative] = _source(root, relative)
        return sources[relative]

    def module_path(name):
        if name not in module_paths:
            module_paths[name] = _module_path(root, name)
        return module_paths[name]

    def package_paths(name):
        if name not in package_dirs:
            package_dirs[name] = tuple(_package_paths(root, name))
        return package_dirs[name]

    def tree_for(relative):
        if relative not in parsed:
            allow(relative)
            parsed[relative] = ast.parse(source(relative).read_bytes(), filename=relative)
        return parsed[relative]

    def import_functions_for(relative):
        if relative not in import_aliases:
            import_aliases[relative] = {alias.asname or alias.name for statement in ast.walk(tree_for(relative))
                if isinstance(statement, ast.ImportFrom) and statement.module == "importlib"
                for alias in statement.names if alias.name == "import_module"}
        return import_aliases[relative]

    def unresolved(importer, node, callee=None):
        # Report the source location/callee, never literal arguments which may
        # contain private configuration in a trusted caller's source.
        callee = callee or ast.unparse(node.func)
        dynamic.add(f"{importer}:{node.lineno}: {callee}(...) requires registry binding")

    def export_nodes(module, symbol):
        path = module_path(module)
        if path is None or not path.endswith("/__init__.py"):
            return ()
        tree = tree_for(path)
        declared = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                declared.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                declared.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.Assign):
                declared.update(target.id for target in node.targets if isinstance(target, ast.Name))
        if symbol in declared:
            return ()
        getter = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == "__getattr__"), None)
        return tuple((path, node) for node in ast.walk(getter)) if getter is not None else ()

    local_dirs = tuple("" if d in ("", ".") else d.strip("/") + "/" for d in search_paths)

    def local_path(name):  # a script's sibling module on the arm's PYTHONPATH, outside src
        base = name.replace(".", "/")
        return next((p for d in local_dirs for p in (f"{d}{base}/__init__.py", f"{d}{base}.py") if (root / p).is_file()), None)

    def include(importer, name, *, required=True):
        if name != "molgap" and not name.startswith("molgap."):
            parts = name.split(".")
            if local_path(parts[0]) is None:
                external.add(parts[0])
                return
            chain = [local_path(".".join(parts[:i])) for i in range(1, len(parts) + 1)]
            if chain[-1] is None:
                if required:
                    missing.add(f"{name!r} imported by {importer}")
                return
            for relative in filter(None, chain):
                allow(relative)
                source(relative)
            edges.add((importer, chain[-1]))
            pending.extend(filter(None, chain))
            return
        relative = module_path(name)
        if relative is None:
            if required:
                missing.add(f"{name!r} imported by {importer}")
            return
        allow(relative)
        source(relative)
        edges.add((importer, relative))
        pending.extend((*package_paths(name), relative))

    while pending:
        relative = pending.pop()
        if relative in seen:
            continue
        path = source(relative)
        seen.add(relative)
        if path.suffix != ".py":
            continue
        if relative == "src/molgap/model_families/__init__.py":
            # Contract files are discovered at run time, so no static import names them.
            for sibling in sorted(path.parent.glob("[!_]*.py")):
                include(relative, "molgap.model_families." + sibling.stem)
        tree = tree_for(relative)
        nodes = [(relative, node) for node in _import_nodes(tree,
                    package_startup=relative.endswith("/__init__.py"))]
        visited_nodes = set()
        while nodes:
            importer, node = nodes.pop()
            node_identity = (importer, id(node))
            if node_identity in visited_nodes:
                continue
            visited_nodes.add(node_identity)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    include(importer, alias.name)
            elif isinstance(node, ast.ImportFrom):
                name = (_relative_module(importer, node.level, node.module)
                        if node.level else node.module)
                if not name:
                    raise ValueError(f"Unresolved import at {importer}:{node.lineno}")
                include(importer, name)
                for alias in node.names:
                    if alias.name == "*":
                        # __all__ may be computed and may select lazy modules.
                        unresolved(importer, node, "from " + name + " import *")
                        nodes.extend(export_nodes(name, "*"))
                    else:
                        # A from-import may refer to a module or to a symbol;
                        # only actual module files add an edge.
                        include(importer, name + "." + alias.name, required=False)
                        if module_path(name + "." + alias.name) is None:
                            nodes.extend(export_nodes(name, alias.name))
            elif isinstance(node, ast.Call):
                function = node.func
                import_functions = import_functions_for(importer)
                builtin = isinstance(function, ast.Name) and function.id == "__import__"
                is_dynamic = ((isinstance(function, ast.Name) and
                               (builtin or function.id in import_functions)) or
                              (isinstance(function, ast.Attribute) and function.attr == "import_module"))
                if not is_dynamic:
                    continue
                name = node.args[0] if node.args else next(
                    (item.value for item in node.keywords if item.arg == "name"), None)
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    resolved = name.value
                    if name.value.startswith("."):
                        level = len(name.value) - len(name.value.lstrip("."))
                        package = node.args[1] if len(node.args) > 1 and not builtin else next(
                            (item.value for item in node.keywords if item.arg == "package"), None)
                        # Compatibility aliases pass the importer's own ``__package__``.
                        if isinstance(package, ast.Name) and package.id == "__package__":
                            own = _module(importer)
                            package = ast.Constant(own if importer.endswith("/__init__.py")
                                                   else own.rsplit(".", 1)[0])
                        if (not isinstance(package, ast.Constant) or not isinstance(package.value, str) or
                                level > len(package.value.split("."))):
                            unresolved(importer, node)
                            continue
                        parts = package.value.split(".")
                        resolved = ".".join((*parts[:len(parts) - level + 1], name.value[level:]))
                    if builtin:
                        level = node.args[4] if len(node.args) > 4 else next(
                            (item.value for item in node.keywords if item.arg == "level"), None)
                        if level is not None:
                            if not isinstance(level, ast.Constant) or type(level.value) is not int or level.value < 0:
                                unresolved(importer, node)
                                continue
                            if level.value:
                                resolved = _relative_module(importer, level.value, name.value)
                    include(importer, resolved)
                    # __import__('molgap', fromlist=['some_module']) also
                    # loads literal submodules; symbol names remain optional.
                    fromlist = node.args[3] if builtin and len(node.args) > 3 else next(
                        (item.value for item in node.keywords if item.arg == "fromlist"), None)
                    if isinstance(fromlist, (ast.List, ast.Tuple)):
                        for item in fromlist.elts:
                            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value != "*":
                                include(importer, resolved + "." + item.value, required=False)
                                if module_path(resolved + "." + item.value) is None:
                                    nodes.extend(export_nodes(resolved, item.value))
                            else:
                                unresolved(importer, node)
                    elif fromlist is not None and not (isinstance(fromlist, ast.Constant) and fromlist.value is None):
                        unresolved(importer, node)
                else:
                    unresolved(importer, node)
    if missing:
        raise ValueError("Missing internal dependency: " + "; ".join(sorted(missing)))
    if require_static and dynamic:
        raise ValueError("Dynamic import requires reviewed registry roots and runtime checks: " +
                         "; ".join(sorted(dynamic)))
    return DependencyClosure(seeds, tuple(_allowlist(sorted(seen))), tuple(sorted(external)),
                             tuple(sorted(dynamic)), tuple(sorted(edges)))
