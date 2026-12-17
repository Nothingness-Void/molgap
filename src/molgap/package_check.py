"""Check a packed source tree in a clean interpreter, not the one that built it.

The Kaggle image's package list is a public file (platforms/kaggle/image_packages.txt). A third-party module whose
package is not on it is refused unless the lane declares it in pip_packages. The import check then runs under
``python -I`` in a cached env holding only the packages the code needs (stdlib-only code uses ``-I -S``), so a
package that only this machine has cannot hide a gap. Shard pickles are read with pickletools, never loaded.
"""
from __future__ import annotations

import json
import os
import pickletools
import re
import subprocess
import sys
import zipfile
from pathlib import Path

IMAGE_FILE = Path(__file__).resolve().parents[2] / "platforms" / "kaggle" / "image_packages.txt"
ENV_DIR = Path("D:/molgap-envs/kaggle-image")
IMAGE_BUILTIN = {"kaggle_secrets"}  # Kaggle-only modules that no pip list shows
ALIASES = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow", "cv2": "opencv-python", "skimage": "scikit-image",
           "bs4": "beautifulsoup4", "dateutil": "python-dateutil", "attr": "attrs", "OpenSSL": "pyopenssl", "Crypto": "pycryptodome"}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def image_index(path: Path | None = None) -> dict[str, str]:
    """{normalized package name: its line}; the first line of a package wins (part 1 is pinned)."""
    index: dict[str, str] = {}
    for line in (path or IMAGE_FILE).read_text(encoding="utf-8").splitlines():
        name = re.match(r"[A-Za-z0-9][A-Za-z0-9_.-]*", line.strip()) if line.strip() and not line.startswith("#") else None
        if name:
            index.setdefault(_norm(name.group()), line.strip())
    return index


def image_line(module: str, index: dict[str, str]) -> str | None:
    return next((index[k] for k in (_norm(ALIASES.get(module, module)),) if k in index), None)


def not_in_image(modules, pip_modules, index) -> list[str]:
    return sorted(m for m in set(modules) - sys.stdlib_module_names - IMAGE_BUILTIN - set(pip_modules) if image_line(m, index) is None)


def _spec(line: str) -> str:
    name = re.match(r"[A-Za-z0-9][A-Za-z0-9_.\[\]-]*", line).group()
    pin = re.match(r"\s*(==[^\s;#+]+)", line[len(name):])  # drop a local tag such as +cu130
    return name + (pin.group(1) if pin else "")


def _uv_install(python: Path, specs: list[str]) -> None:
    base = ["uv", "pip", "install", "--python", str(python), "--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    if subprocess.run([*base, *specs], capture_output=True, text=True, encoding="utf-8", errors="replace").returncode == 0:
        return
    for spec in specs:  # a pin the CPU index lacks: take the newest version of that package
        for attempt in (spec, re.split(r"[=<>]", spec)[0]):
            run = subprocess.run([*base, attempt], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if run.returncode == 0:
                break
        else:
            raise RuntimeError(f"Could not install {spec} into the clean env:\n{run.stderr[-800:]}")


def _installed(python: Path, names: list[str]) -> dict[str, str]:
    code = "import importlib.metadata as m,json,sys\nr={}\nfor n in json.loads(sys.argv[1]):\n    try: r[n]=m.version(n)\n    except m.PackageNotFoundError: pass\nprint(json.dumps(r))"
    run = subprocess.run([str(python), "-I", "-c", code, json.dumps(names)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {_norm(k): v for k, v in json.loads(run.stdout.strip().splitlines()[-1]).items()} if run.returncode == 0 else {}


def major_mismatches(specs, installed: dict[str, str]) -> list[str]:
    """Pins (name==version) whose installed major version differs; minor versions and +cu tags are ignored. Unpinned or absent: skipped."""
    major = lambda v: re.match(r"\d+", v).group() if re.match(r"\d+", v) else v  # noqa: E731
    out = []
    for spec in specs:
        name, _, pin = spec.partition("==")
        have = installed.get(_norm(name.split("[")[0]))
        if pin and have and major(have) != major(pin):
            out.append(f"{name}: image lists {pin}, clean env has {have}")
    return out


def clean_python(modules, pip_specs=(), *, index=None, env_dir=None, installer=None) -> tuple[list[str], str]:
    """(interpreter command, label). Third-party code gets the cached image env with exactly what it needs; built once."""
    index = index if index is not None else image_index()
    specs = list(dict.fromkeys([_spec(image_line(m, index)) for m in sorted(modules) if image_line(m, index)] + list(pip_specs)))
    if not specs:
        return [sys.executable, "-I", "-S"], "stdlib-only"
    env = Path(env_dir or os.environ.get("MOLGAP_KAGGLE_ENV_DIR") or ENV_DIR)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", "3.13", str(env)], check=True, capture_output=True, encoding="utf-8", errors="replace")
    done_file = env / "installed.json"
    done = set(json.loads(done_file.read_text(encoding="utf-8"))) if done_file.is_file() else set()
    if todo := [s for s in specs if s not in done]:
        (installer or _uv_install)(python, todo)
        done_file.write_text(json.dumps(sorted(done | set(todo))), encoding="utf-8")
    if bad := major_mismatches(specs, _installed(python, [re.split(r"[=\[]", s)[0] for s in specs])):
        raise RuntimeError("Clean env has a different major version than the image list:\n" + "\n".join(bad))
    return [str(python), "-I"], str(env)


_DRIVER = r"""
import ast, importlib, json, sys
root, entries, paths = json.loads(sys.argv[1])
sys.path[:0] = [root + "/" + p for p in paths]
def imports(nodes):  # what running the file's top level imports; not functions, classes, try blocks or the __main__ guard
    for n in nodes:
        if isinstance(n, ast.Import):
            yield from ((a.name, ()) for a in n.names)
        elif isinstance(n, ast.ImportFrom) and not n.level:
            yield n.module, [a.name for a in n.names]
        elif isinstance(n, ast.If) and "__main__" not in ast.dump(n.test):
            yield from imports(n.body + n.orelse)
bad = []
for entry in entries:
    for module, names in imports(ast.parse(open(root + "/" + entry, encoding="utf-8").read()).body):
        try:
            loaded = importlib.import_module(module)
            for name in names:
                if name != "*" and not hasattr(loaded, name):
                    importlib.import_module(module + "." + name)
        except Exception as error:
            bad.append({"entry": entry, "module": module, "error": type(error).__name__ + ": " + str(error)[:200],
                        "name": getattr(error, "name", None)})
print(json.dumps(bad))
"""


def check_entries(command, source: Path, entries, pythonpath, *, project_names=None) -> list[str]:
    """Import what each entry script imports at its top level, from `source`, in the clean interpreter.
    project_names limits the verdict to project modules (when there is no package list for the target env)."""
    run = subprocess.run([*command, "-c", _DRIVER, json.dumps([str(source), list(entries), list(pythonpath)])],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        return [f"import check crashed: {run.stderr[-600:]}"]
    bad = json.loads(run.stdout.strip().splitlines()[-1])
    if project_names is not None:
        bad = [b for b in bad if (b["name"] or b["module"]).split(".")[0] in project_names | {"molgap"}]
    return [f"{b['entry']} imports {b['module']}: {b['error']}" for b in bad]


def pickle_refs(path: Path) -> set[tuple[str, str]]:
    """(module, name) of every class or function a torch/pickle shard names, read opcode by opcode without loading it."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            member = next(n for n in archive.namelist() if n.endswith("data.pkl"))
            data = archive.read(member)
    else:
        data = path.read_bytes()
    refs, memo, recent, strings = set(), {}, [], {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}
    for op, arg, _ in pickletools.genops(data):
        if op.name in strings:
            recent = [*recent, arg][-2:]
        elif op.name in {"BINGET", "LONG_BINGET", "GET"}:
            recent = [*recent, memo.get(arg)][-2:]
        elif op.name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif op.name in {"BINPUT", "LONG_BINPUT", "PUT"}:
            memo[arg] = recent[-1] if recent else None
        elif op.name == "GLOBAL":
            refs.add(tuple(str(arg).split(" ", 1)))
        elif op.name == "STACK_GLOBAL" and len(recent) == 2 and all(isinstance(x, str) for x in recent):
            refs.add(tuple(recent))
    return refs


def shard_sources(refs, repo_root: Path) -> tuple[list[str], list[str]]:
    """(project source files the shards need, third-party top-level modules they name)."""
    files, external = set(), set()
    for module, _ in refs:
        top = module.split(".")[0]
        if top == "molgap":
            base = "src/" + module.replace(".", "/")
            files.add(next((p for p in (base + ".py", base + "/__init__.py") if (repo_root / p).is_file()), None) or f"{base}.py")
        elif top not in sys.stdlib_module_names:
            external.add(top)
    return sorted(files), sorted(external)


__all__ = ["check_entries", "clean_python", "image_index", "not_in_image", "pickle_refs", "shard_sources"]
