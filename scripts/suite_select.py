"""The test map (what each test reached in the last full run) and the choice of tests for a change."""
import ast
import gzip
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALWAYS_FILES = {"tests/test_documentation_navigation.py"}
PROTECTED = re.compile(r"holdout|official_?valid|official_?test|test[_-]dev|test[_-]challenge|protected|role_read|3_?250_?000", re.I)
FULL_RUN_FILES = {"pyproject.toml", "requirements.txt", "uv.lock"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                          check=True).stdout


def map_file():
    return (ROOT / git("rev-parse", "--git-common-dir").strip()).resolve() / "molgap_suite_map.json.gz"


def parse(source):
    """(functions as {name: (first line, last line, body)}, everything outside function bodies)."""
    units = {}

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                old = units.get(name, (first, 0, ""))
                units[name] = (min(old[0], first), child.end_lineno,
                               old[2] + ast.dump(ast.Module(child.body, [])) + ast.dump(child.args))
                child.body = []
            else:
                walk(child, prefix + child.name + "." if isinstance(child, ast.ClassDef) else prefix)

    tree = ast.parse(source)
    walk(tree, "")
    return units, ast.dump(tree)


def build(records, commit):
    """Turn raw record lines into the stored map: line numbers become function names."""
    buckets, cases, tables = {}, {}, {}
    for log in Path(records).glob("*.jsonl"):
        for line in log.read_text("utf-8", "replace").splitlines():
            bucket, item = json.loads(line)
            if bucket.startswith("dur:"):
                cases[bucket[4:]] = item
                continue
            items = buckets.setdefault(bucket, set())
            if item.startswith("c:"):
                _, name, number = item.split(":")
                if name not in tables:
                    try:
                        tables[name] = parse((ROOT / name).read_text("utf-8"))[0]
                    except (OSError, SyntaxError, ValueError):
                        tables[name] = {}
                items.add(f"m:{name}")
                items.update(f"u:{name}:{q}" for q, (a, b, _) in tables[name].items() if a <= int(number) <= b)
            else:
                items.add(item)
    index = {item: i for i, item in enumerate(sorted(set().union(*buckets.values())))}
    data = {"commit": commit, "cases": cases, "items": list(index),
            "buckets": {name: sorted(index[i] for i in items) for name, items in buckets.items()}}
    target = map_file()
    part = target.with_suffix(f".{os.getpid()}.tmp")
    part.write_bytes(gzip.compress(json.dumps(data).encode()))
    os.replace(part, target)
    return target


def load():
    data = json.loads(gzip.decompress(map_file().read_bytes()))
    git("cat-file", "-e", data["commit"])
    data["buckets"] = {n: {data["items"][i] for i in items} for n, items in data["buckets"].items()}
    return data


def changes(ref, *other):
    """{path: status} from ``ref`` to ``other``, or to the working tree with its untracked files."""
    fields = git("diff", "--name-status", "--no-renames", "-z", ref, *other).split("\0")
    found = {path: status for status, path in zip(fields[::2], fields[1::2])}
    if not other:
        found.update({p: "A" for p in git("ls-files", "--others", "--exclude-standard", "-z").split("\0") if p})
    return found


def changed_items(path, status, old_ref):
    """Items one changed file stands for: its functions, or the whole module when anything else moved."""
    items = {f"p:{path}"}
    if status != "M":
        # Its folder, and the nearest one that holds files without it: only that one can have been listed before.
        folder = near = Path(path).parent
        while near.parts and not (git("ls-tree", old_ref, "--", near.as_posix()) if status == "A" else (ROOT / near).is_dir()):
            near = near.parent
        items |= {f"m:{path}", f"d:{folder.as_posix()}", f"d:{near.as_posix()}"}
    elif path.endswith(".py"):
        try:
            old, new = parse(git("show", f"{old_ref}:{path}")), parse((ROOT / path).read_text("utf-8"))
        except (SyntaxError, ValueError, OSError, subprocess.CalledProcessError):
            return items | {f"m:{path}"}
        if old[1] != new[1]:
            items.add(f"m:{path}")
        items |= {f"u:{path}:{q}" for q in old[0].keys() & new[0].keys() if old[0][q][2] != new[0][q][2]}
    return items


def protected_tests():
    for file in (ROOT / "tests").rglob("test_*.py"):
        source = file.read_text("utf-8")
        lines = source.splitlines()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                if PROTECTED.search("\n".join(lines[first - 1:node.end_lineno])):
                    yield file.relative_to(ROOT).as_posix(), node.name


def select(base, data):
    """(keep, fresh test files, notes) for the change from ``base`` to the working tree; keep is None for all."""
    changed, notes = changes(base), []
    if FULL_RUN_FILES & changed.keys():
        return None, set(), [f"{sorted(FULL_RUN_FILES & changed.keys())} changed: every test can be affected"]
    buckets, recorded = data["buckets"], set().union(*data["buckets"].values())
    tests = {f.relative_to(ROOT).as_posix(): f.read_text("utf-8") for f in (ROOT / "tests").rglob("test_*.py")}
    wanted, files = set(), set(ALWAYS_FILES)
    mapped = set(git("ls-tree", "-r", "--name-only", "-z", data["commit"]).split("\0"))
    for path, status in changed.items():
        items = changed_items(path, status, base)
        units = {i for i in items if i.startswith("u:")}
        if units - recorded:  # a function no test was seen to run: take everything that imports its module
            items.add(f"m:{path}")
        wanted |= items
        code = {i for i in items if i[0] in "um"}
        if path in tests or code & recorded or (path.endswith(".py") and not code):
            continue
        if not path.endswith(".py"):
            if f"p:{path}" not in recorded:
                notes.append(f"no recorded test reads {path}")
            continue
        stem = re.compile(rf"\b{re.escape(Path(path).stem)}\b")
        mention = {name for name, source in tests.items() if stem.search(source)}
        files |= mention
        used = any(stem.search((ROOT / p).read_text("utf-8", "replace")) for p in changed
                   if p != path and p.endswith(".py") and (ROOT / p).is_file())
        # A file the recording run already had and no test reached cannot fail one; an unseen file can.
        if not mention and not used and path not in mapped and path.startswith(("src/", "platforms/", "scripts/", "tests/")):
            return None, set(), [f"no test is known to reach {path}"]
        notes.append(f"no recorded test reaches {path}; {len(mention)} test files mention it")
    if changed:
        wanted |= {"d:*"} | ({"d:+"} if set(changed.values()) != {"M"} else set())
    wanted.add("isolated")  # before the walk below: an isolated start in a shared fixture counts for every user
    # The map may be older than the base: a test through code that moved since then is matched by module.
    stale, moved = set(), changes(data["commit"], base)
    for path, status in moved.items():
        stale |= {i for i in changed_items(path, status, data["commit"]) if i[0] in "um"}
    # An import added since the map was recorded is not in it: follow it from the file that gained it.
    newer = {p: (ROOT / p).read_text("utf-8", "replace") for p in moved if p.endswith(".py") and (ROOT / p).is_file()}
    for path in (p for p in changed if p.endswith(".py")):
        imported = re.compile(rf"^\s*(import|from)\b.*\b{re.escape(Path(path).stem)}\b", re.M)
        wanted |= {f"m:{other}" for other, source in newer.items() if other != path and imported.search(source)}
    modules = {f"m:{i.split(':')[1]}" for i in wanted if i.startswith("u:")}
    hit = {n for n, items in buckets.items() if items & wanted or (items & stale and items & modules)}
    while True:
        more = {f"m:{n}" for n in hit}
        grown = {n for n, items in buckets.items() if n not in hit and items & more}
        if not grown:
            break
        hit |= grown
    guards = set(protected_tests())
    keep = {case for case in data["cases"]
            if case.split("::")[0] in tests and (case in hit or case.split("::")[0] in files
            or (case.split("::")[0], case.split("::")[-1].split("[")[0]) in guards)}
    # Files that may hold cases the map has never seen.
    recent, known = changes(data["commit"]), {case.split("::")[0] for case in data["cases"]}
    fresh = {name for name in tests if name in recent or name in changed or name in files or name not in known}
    return keep, fresh, notes
