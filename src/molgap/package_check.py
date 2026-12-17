"""Validate packed entry imports in an isolated interpreter."""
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
