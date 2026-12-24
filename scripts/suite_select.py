"""The test map (what each test reached in the last full run) and the choice of tests for a change."""
import ast
import gzip
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    if status != "M":
        return {f"p:{path}", f"m:{path}", f"d:{Path(path).parent.as_posix()}"}
    if not path.endswith(".py"):
        return {f"p:{path}"}
    try:
        old, new = parse(git("show", f"{old_ref}:{path}")), parse((ROOT / path).read_text("utf-8"))
    except (SyntaxError, ValueError, OSError, subprocess.CalledProcessError):
        return {f"m:{path}"}
    items = {f"u:{path}:{q}" for q in old[0].keys() & new[0].keys() if old[0][q][2] != new[0][q][2]}
    return items | ({f"m:{path}"} if old[1] != new[1] else set())


def naming(path):
    """Matches a test that names a file: its path, its dotted module, or ``from package import module``."""
    options = [re.escape(path)]
    if path.endswith(".py"):
        parts = Path(path).with_suffix("").parts
        parts = [p for p in parts[parts[0] == "src":] if p != "__init__"]
        package, leaf = re.escape(".".join(parts[:-1])), re.escape(parts[-1])
        options += [re.escape(".".join(parts)) + r"\b", rf"from {package} import \(?(?:\s*\w+(?: as \w+)?,)*\s*{leaf}\b"]
    return re.compile("|".join(options))


def reaching(buckets, hit):
    """``hit`` and every bucket that reaches one of them through modules and shared fixtures."""
    while True:
        more = {f"m:{n}" for n in hit}
        grown = {n for n, items in buckets.items() if n not in hit and items & more}
        if not grown:
            return hit
        hit |= grown


def select(base, data):
    """(keep, test files that may hold unrecorded cases to run, notes) from ``base``; keep is None for all."""
    changed, notes = changes(base), []
    if FULL_RUN_FILES & changed.keys():
        return None, set(), [f"{sorted(FULL_RUN_FILES & changed.keys())} changed: every test can be affected"]
    buckets, recorded = data["buckets"], set().union(*data["buckets"].values())
    tests = {f.relative_to(ROOT).as_posix(): re.sub(r"""["']\s*/\s*["']""", "/", f.read_text("utf-8"))
             for f in (ROOT / "tests").rglob("test_*.py")}
    mapped = set(git("ls-tree", "-r", "--name-only", "-z", data["commit"]).split("\0"))
    # named: test files whose unrecorded parts (isolated children, source reads, new cases) may use the change.
    wanted, named, unreached = set(), set(), set()
    for path, status in changed.items():
        items = changed_items(path, status, base)
        if {i for i in items if i.startswith("u:")} - recorded:  # a function no test was seen to run
            items.add(f"m:{path}")
        wanted |= items
        if path in tests:
            continue
        mention = {name for name, source in tests.items() if naming(path).search(source)}
        named |= mention
        code = {i for i in items if i[0] in "um"}
        if (code or {f"p:{path}"}) & recorded or (path.endswith(".py") and not code):
            continue
        unreached |= mention
        notes.append(f"no recorded test reaches {path}; {len(mention)} test files name it")
        stem = re.compile(rf"\b{re.escape(Path(path).stem)}\b")
        used = any(stem.search((ROOT / p).read_text("utf-8", "replace")) for p in changed
                   if p != path and p.endswith(".py") and (ROOT / p).is_file())
        # A file the recording run already had and no test reached cannot fail one; an unseen file can.
        if (path.endswith(".py") and not mention and not used and path not in mapped
                and path.startswith(("src/", "platforms/", "scripts/", "tests/"))):
            return None, set(), [f"no test is known to reach {path}"]
    # The map may be older than the base: a test through code that moved since then is matched by module.
    stale, moved = set(), changes(data["commit"], base)
    for path, status in moved.items():
        stale |= {i for i in changed_items(path, status, data["commit"]) if i[0] in "um"}
    # An import added since the map was recorded is not in it: follow it from the file that gained it.
    newer = {p: (ROOT / p).read_text("utf-8", "replace") for p in moved if p.endswith(".py") and (ROOT / p).is_file()}
    for path in (p for p in changed if p.endswith(".py")):
        imported = re.compile(rf"^\s*(import|from)\b.*(?<!as )\b{re.escape(Path(path).stem)}\b", re.M)
        wanted |= {f"m:{other}" for other, source in newer.items() if other != path and imported.search(source)}
    modules = {f"m:{i.split(':')[1]}" for i in wanted if i.startswith("u:")}
    # A folder listing counts for the test that did it, not for everything that imports a module that listed.
    listed = {i for i in wanted if i.startswith("d:")}
    hit = reaching(buckets, {n for n, items in buckets.items()
                             if items & (wanted - listed) or (items & stale and items & modules)})
    isolated = reaching(buckets, {n for n, items in buckets.items() if "isolated" in items})
    source = {f"p:{p}" for p in changed}
    keep = {case for case in data["cases"] if (file := case.split("::")[0]) in tests
            and (case in hit or file in unreached or buckets.get(case, set()) & listed
                 or (file in named and (case in isolated or buckets.get(case, set()) & source)))}
    recent, known = changes(data["commit"]), {case.split("::")[0] for case in data["cases"]}
    fresh = {name for name in tests if name in changed or (name in named and (name in recent or name not in known))}
    return keep, fresh, notes
