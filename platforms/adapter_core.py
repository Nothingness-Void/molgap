"""Shared helpers for platform adapters. A platform adapter is a plugin: copy a small adapter, implement _cmd_submit/_cmd_status/_cmd_retrieve, import the rest from here."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import re
import stat
import subprocess
import sys


PROTECTED_MARKERS = ("official_validation", "test_dev", "test_challenge", "tail_holdout", "official_valid")

# tail_holdout_v1, rows [TAIL_START, TAIL_END) and shards 0065-0067: never train, tune or select on them, never upload them.
TAIL_START, TAIL_END = 3_250_000, 3_378_606
TAIL_SHARD = re.compile(r"shard[_-]?0*6[5-7](?!\d)", re.I)


def _tail_value(key: str, value: str, any_key: bool) -> bool:
    """One value under its flag or config key. With any_key a number inside the holdout counts under any name (command
    lines); past its end, and in config files, only a row-like name makes a number a row number."""
    if TAIL_SHARD.search(value):
        return True
    value = re.sub(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])", lambda m: m[0].replace(",", ""), value)  # 3,378,606
    words = set(re.split(r"[^a-z]+", key.lower()))
    numbers = [int(n.replace("_", "")) for n in re.findall(r"(?<![\w.])\d[\d_]*(?![\w.])", value)]
    numbers += [int(float(n)) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?[eE]\+?\d{1,2}(?![\w.])", value)]  # 3.3e6
    if words & {"shard", "shards"}:
        if words & {"size", "bytes"}:  # rows or bytes per shard, not a shard number
            return False
        if span := re.fullmatch(r"\s*(\d+)\s*(:|-|\.\.)\s*(\d+)\s*", value):  # a range; only ":" excludes its stop
            return int(span[1]) <= 67 and int(span[3]) - (span[2] == ":") >= 65
        # a count or exclusive stop ("shards 66" is 0..65); "0065", a list entry or "--shard 66" names a shard
        count = words & {"num", "n", "count", "total", "stop", "end"} or (
            "shards" in words and "id" not in words and value.isdigit() and not value.startswith("0"))
        return any(n > 65 if count else 65 <= n <= 67 for n in numbers)
    if re.search(r"[\\/]", value) and re.search(r"[A-Za-z]", value):
        return False  # a path: its date stamps are not row numbers
    rowish = (words >= {"n", "samples"} or words & {"row", "rows", "idx", "index", "range", "start", "stop", "end", "first", "offset", "skip", "train", "dev",
                      "limit"}) and not words & {
        "step", "steps", "evaluations", "bytes", "params", "seed", "time", "ts", "utc", "unix", "memory", "mem", "mib", "gb", "ram", "presentations", "optimizer", "updates", "forward"}
    floor = TAIL_START + (not words & {"start", "first", "offset", "skip"})
    return any(n >= floor and (rowish or any_key and n <= TAIL_END) for n in numbers)

def tail_holdout_token(tokens, root: Path | None = None) -> str | None:
    """The first command token that reaches the tail holdout, else None. A row count or exclusive stop of exactly
    3,250,000 is legal; a start there is not. With root, a token naming a local .json config there is read too.
    Rows chosen inside a script are not visible here."""
    flag, values = "", 0
    for token in map(str, tokens):
        name, eq, value = token.partition("=")
        key = name if eq else flag + "-id" if values else flag  # a second value of one flag is a list entry
        if TAIL_SHARD.search(token) or _tail_value(key, value if eq else token, True):
            return token
        if root is not None:
            ref = (value if eq else token).removeprefix("{source}/")
            path = root / ref
            if ref.endswith(".json") and "manifest" not in path.name.lower() and path.is_file():  # a manifest lists what exists, not what is read
                try:
                    bad = tail_holdout_config(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    bad = None
                if bad:
                    return f"{ref}: {bad}"
        if token.startswith("-"):
            flag, values = "" if eq else token, 0
        else:
            values += 1
    return None


def tail_holdout_config(node, key: str = "") -> str | None:
    """The same rule over parsed JSON (a lane or a training config): shard names and values under row or shard keys."""
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list):
        if any(isinstance(x, str) and x.startswith("-") for x in node):
            return tail_holdout_token(node)
        if "shard" in key.lower() and all(isinstance(x, (int, str)) for x in node):
            if "range" in key.lower() and len(node) == 2:
                bad = _tail_value(key, f"{node[0]}:{node[1]}", False)
            else:
                bad = any(_tail_value(f"{key} id", str(x), False) for x in node)
            return f"{key}={node}" if bad else None
        items = ((key, x) for x in node)
    else:
        text = str(node)
        if text.startswith("-") or " --" in text:
            return tail_holdout_token(text.split())
        return f"{key}={text}" if _tail_value(key, text, False) else None
    return next(filter(None, (tail_holdout_config(v, str(k)) for k, v in items)), None)


def tail_holdout_file(path: Path) -> str | None:
    """Why these local files must not leave the machine: a protected path, a tail shard, or a manifest declaring tail rows."""
    for item in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if _has_protected_path(item) or TAIL_SHARD.search(item.name):
            return str(item)
        if item.suffix == ".json" and "manifest" in item.name.lower():
            try:
                declared = re.findall(r'"source_idx_(max|stop)"\s*:\s*(\d+)', item.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return str(item)
            if any(int(value) >= TAIL_START + (key == "stop") for key, value in declared):
                return str(item)
    return None


PAUSE_REASONS = ("user_pause", "quota", "timeout", "gpu_busy")

TERMINAL_OK_STATUSES = {"COMPLETE", "COMPLETED", "OK"}

TERMINAL_FAIL_STATUSES = {"FAILED", "ERROR"}

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)

def _emit(payload: dict, code: int) -> int:
    print(json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False))
    return code

def _is_reparse(path: Path) -> bool:
    try:
        info = os.lstat(path)
        return bool(getattr(info, "st_file_attributes", 0) & REPARSE_FLAG) or os.path.islink(path)
    except OSError:
        return False

def _no_reparse_between(root: Path, target: Path) -> bool:
    try:
        rel = target.relative_to(root)
    except ValueError:
        return False
    cur = root
    if _is_reparse(cur):
        return False
    for part in rel.parts:
        cur = cur / part
        if _is_reparse(cur):
            return False
    return True

def _has_protected_path(path: Path) -> bool:
    cur = path
    for _ in range(len(path.parts) + 1):
        if _is_reparse(cur):
            return True
        if cur.parent == cur:
            break
        cur = cur.parent
    for candidate in (path, path.resolve()):
        for part in candidate.parts:
            low = part.lower()
            if any(tok in low for tok in PROTECTED_MARKERS):
                return True
    return False

def _validate_strict_if_contract(repo_root: Path, text: str, spec: dict) -> None:
    if "schema_version" in spec or "contract" in spec:
        adapter_src = str(Path(__file__).resolve().parents[2] / "src")
        if adapter_src not in sys.path:
            sys.path.insert(0, adapter_src)
        from molgap.experiment_spec import ExperimentSpec
        ExperimentSpec.from_json(text)

def _find_arm_dir(root: Path, aid: str, arm_count: int) -> Path:
    for cand in (root / aid, root / "experiment" / aid):
        if cand.is_dir() and _no_reparse_between(root, cand):
            return cand
    return root if arm_count == 1 else root / aid

def _count_arm_files(root: Path, arm_ids: list[str]) -> dict[str, dict[str, int]]:
    out = {}
    for aid in arm_ids:
        d = _find_arm_dir(root, aid, len(arm_ids))
        files = [f for f in d.rglob("*") if f.is_file() and _no_reparse_between(d, f)] if d.is_dir() and _no_reparse_between(root, d) else []
        out[aid] = {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}
    return out

def _ims_layout(exp_rel: str, exp_dir: Path) -> dict | None:
    """An IMS experiment has no experiment.json: its spec is serial_spec.json (preferred) or run_spec.json. Returns a spec the adapter can use."""
    serial, run = exp_dir / "serial_spec.json", exp_dir / "run_spec.json"
    for path, key in ((serial, "items"), (run, None)):
        if not path.is_file() or _is_reparse(path):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        fmt = str(data.get("format", "")) if isinstance(data, dict) else ""
        if not fmt.startswith("molgap-ims-"):
            continue
        ids = [i["name"] for i in data[key]] if key else [data.get("run_id")]
        if not ids or not all(isinstance(i, str) and SAFE_ID.fullmatch(i) for i in ids):
            raise ValueError(f"{path.name}: unsafe or missing item names / run_id")
        return {"platform": {"name": "ims"}, "arms": [{"arm_id": i} for i in ids], "logical_run_id": data.get("run_id") or exp_dir.name,
                "ims": {"kind": "serial" if key else "run", "spec": f"{exp_rel}/{path.name}"}}
    return None

def _safe_experiment(repo_root: Path, experiment: str) -> tuple[str, Path, dict, list[str]]:
    exp_rel = experiment.replace("\\", "/").rstrip("/")
    parts = exp_rel.split("/")
    if len(parts) != 2 or parts[0] != "experiments" or not SAFE_ID.fullmatch(parts[1]) or ":" in exp_rel:
        raise ValueError(f"Unsafe experiment path: {experiment!r}")
    exp_root_raw = repo_root / "experiments"
    if _is_reparse(exp_root_raw):
        raise ValueError("experiments/ root must not be a symlink/junction")
    exp_root = exp_root_raw.resolve()
    exp_dir = exp_root_raw / parts[1]
    if _is_reparse(exp_dir) or not exp_dir.resolve().is_relative_to(exp_root):
        raise ValueError(f"Experiment path escapes experiments/: {experiment!r}")
    spec_path = exp_dir / "experiment.json"
    if not spec_path.is_file() and (ims := _ims_layout(exp_rel, exp_dir)):
        return exp_rel, exp_dir, ims, [a["arm_id"] for a in ims["arms"]]
    if not spec_path.is_file() or _is_reparse(spec_path):
        raise ValueError(f"Missing {spec_path}")
    text = spec_path.read_text(encoding="utf-8")
    spec = json.loads(text)
    if not isinstance(spec, dict) or not isinstance(spec.get("arms"), list) or not spec["arms"]:
        raise ValueError("Invalid experiment.json arms")
    _validate_strict_if_contract(repo_root, text, spec)
    arm_ids = []
    for arm in spec["arms"]:
        aid = arm.get("arm_id") if isinstance(arm, dict) else None
        if not isinstance(aid, str) or not SAFE_ID.fullmatch(aid):
            raise ValueError(f"Unsafe arm_id: {aid!r}")
        arm_ids.append(aid)
    if len(arm_ids) != len(set(arm_ids)):
        raise ValueError("Duplicate arm_id in experiment.json")
    c_arms = (spec.get("contract") or {}).get("arms")
    if isinstance(c_arms, dict):
        for aid, cfg in c_arms.items():
            for key in ("entry", "config"):
                rel = str((cfg or {}).get(key, ""))
                rparts = rel.split("/")
                if ("\\" in rel or ":" in rel or not rel.startswith(exp_rel + "/")
                        or any(p in {"", ".", ".."} for p in rparts)):
                    raise ValueError(f"contract.arms.{aid}.{key} escapes {exp_rel}/")
    return exp_rel, exp_dir, spec, arm_ids

def _read_arm_state(arm_dir: Path, repo_root: Path) -> dict:
    if _is_reparse(arm_dir):
        return {"state": "UNKNOWN", "marker": None, "reason": None}
    rel = lambda p: p.relative_to(repo_root).as_posix() if p.is_relative_to(repo_root) else str(p)
    events: list[tuple[float, int, str, str, str | None]] = []
    corrupt_newest: tuple[float, str] | None = None
    for name in ("completion.json", "output_manifest.json", "completion_manifest.json"):
        m = arm_dir / name
        if m.is_file() and not _is_reparse(m):
            mtime = m.stat().st_mtime
            try:
                data = json.loads(m.read_text(encoding="utf-8"))
                st = str(data.get("status") or ((data.get("progress") or {}).get("status") if isinstance(data.get("progress"), dict) else "") or "").upper() if isinstance(data, dict) else ""
                if st in TERMINAL_OK_STATUSES:
                    events.append((mtime, 2, "COMPLETE", rel(m), None))
                elif st in TERMINAL_FAIL_STATUSES:
                    events.append((mtime, 2, "FAILED", rel(m), None))
                elif name == "completion.json":
                    corrupt_newest = max(corrupt_newest, (mtime, rel(m))) if corrupt_newest else (mtime, rel(m))
            except (OSError, ValueError):
                corrupt_newest = max(corrupt_newest, (mtime, rel(m))) if corrupt_newest else (mtime, rel(m))
    for name in ("pause_receipt.json", "PAUSED.json"):
        m = arm_dir / name
        if m.is_file() and not _is_reparse(m):
            mtime = m.stat().st_mtime
            try:
                data = json.loads(m.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("non-object")
                raw = data.get("reason")
                events.append((mtime, 1, "PAUSED", rel(m), raw if raw in PAUSE_REASONS else None))
            except (OSError, ValueError):
                if not any(e[2] in {"COMPLETE", "FAILED"} for e in events):
                    corrupt_newest = max(corrupt_newest, (mtime, rel(m))) if corrupt_newest else (mtime, rel(m))
    if events:
        events.sort(key=lambda item: (item[0], item[1]))
        best = events[-1]
        if corrupt_newest and corrupt_newest[0] > best[0] and best[2] not in {"COMPLETE", "FAILED"}:
            return {"state": "UNKNOWN", "marker": corrupt_newest[1], "reason": None}
        return {"state": best[2], "marker": best[3], "reason": best[4]}
    return {"state": "UNKNOWN", "marker": corrupt_newest[1] if corrupt_newest else None, "reason": None}

def _fold(arms: dict[str, dict]) -> str:
    states = [v["state"] for v in arms.values()]
    if not states or "UNKNOWN" in states:
        return "UNKNOWN"
    for target in ("RUNNING", "PAUSED"):
        if target in states:
            return target
    return "FAILED" if "FAILED" in states else ("COMPLETE" if all(s == "COMPLETE" for s in states) else "UNKNOWN")

def _git_clean_head(repo_root: Path) -> str | None:
    st = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if st.returncode != 0 or st.stdout.strip():
        return None
    hd = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    return hd.stdout.strip() if hd.returncode == 0 and hd.stdout.strip() else None


def run_adapter(doc: str, submit, status, retrieve, argv=None, extend=None) -> int:
    """The command line every platform adapter shares: parse, check the experiment, call the platform's three handlers.

    Each handler takes (args, exp_rel, exp_dir, spec, arm_ids) and returns the exit code.
    extend(sub, parsers) may add flags or verbs and returns {verb: handler} for the verbs it added."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = _JsonArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)
    parsers = {}
    for name in ("submit", "status", "retrieve"):
        p = parsers[name] = sub.add_parser(name)
        p.add_argument("--experiment", required=True)
        p.add_argument("--repo-root", type=Path, required=True)
        if name == "submit":
            p.add_argument("--execute", action="store_true")
            p.add_argument("--allow-idle-gpu", action="store_true")
            p.add_argument("--cpu-test", action="store_true", help="CPU route test; the config must say cpu_test true (and the flag is then required)")
            p.add_argument("--resume", action="store_true", help="continue a paused run: the adapter reads the local pause markers itself")
        elif name == "status":
            p.add_argument("--remote", action="store_true")
            p.add_argument("--retrieved-root", type=Path)
        else:
            p.add_argument("--destination", type=Path, required=True)
            p.add_argument("--execute", action="store_true")
    handlers = {"submit": submit, "status": status, "retrieve": retrieve, **(extend(sub, parsers) if extend else {})}
    try:
        args = ap.parse_args(argv)
        args.repo_root = args.repo_root.resolve()
        return handlers[args.verb](
            args, *_safe_experiment(args.repo_root, args.experiment))
    except SystemExit as exc:
        if exc.code == 0:
            raise
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": "invalid_arguments"}, 2)
    except Exception as exc:
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": str(exc)}, 2)


if __name__ == "__main__":
    raise SystemExit("library for platforms/*/adapter.py; run one of those instead")
