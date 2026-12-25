"""Checks before a job starts: does the script do anything when run, and do its imports resolve in a clean interpreter."""
import ast
import json
from pathlib import Path
import subprocess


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


def _inert(node, local) -> bool:
    """local: names of the functions this file defines; `result = train()` runs one, `ROOT = Path(...)` does not."""
    if isinstance(node, (ast.If, ast.Try)):  # an `if __name__ == "__main__":` block is a start
        return "__main__" not in ast.dump(node) and all(_inert(n, local) for n in [*node.body, *node.orelse, *getattr(node, "finalbody", ())])
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Constant) or "sys.path" in ast.unparse(node)
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in local for n in ast.walk(node))
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Pass))


def starts_nothing(path) -> str | None:
    """Why running this Python file would exit 0 without doing anything, and how to fix it; None when it does something."""
    body = ast.parse(Path(path).read_text(encoding="utf-8-sig")).body
    functions = [n.name for n in body if isinstance(n, ast.FunctionDef)]
    if not functions and not any(isinstance(n, ast.ClassDef) for n in body) or not all(_inert(n, functions) for n in body):
        return None
    fix = ('add at the end of the file:\n    if __name__ == "__main__":\n        raise SystemExit(main())' if "main" in functions else
           "this is a library file; run the script that imports it")
    return f"NOTHING WOULD RUN: {path} only defines functions and classes, so it would exit 0 (\"success\") without doing any work.\n  Fix: {fix}"


def command_starts_nothing(tokens, root) -> str | None:
    """starts_nothing for the script of a `python script.py ...` command; root is the directory it runs in."""
    tokens = list(map(str, tokens))
    script = next((t for t in tokens if t.endswith(".py")), None)
    if "-m" in tokens[1:-1] and not script:
        script = "src/" + tokens[tokens.index("-m") + 1].replace(".", "/") + ".py"
    path = Path(root) / script if script else None
    return starts_nothing(path) if path and path.is_file() else None
