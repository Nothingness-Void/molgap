"""Thin local GPU/CPU platform adapter implementing the subprocess JSON contract."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

PROTECTED_MARKERS = ("official_validation", "test_dev", "test_challenge", "tail_holdout", "official_valid")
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
    for name in ("completion.json", "output_manifest.json"):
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


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    job = spec.get("logical_run_id")
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"submit --experiment {exp_rel} --execute"}, 0)
    contract_arms = (spec.get("contract") or {}).get("arms")
    if contract_arms:
        resolved_plan: list[tuple[str, Path, Path]] = []
        exp_resolved = exp_dir.resolve()
        for aid in arm_ids:
            entry = args.repo_root / contract_arms[aid]["entry"]
            cfg = args.repo_root / contract_arms[aid]["config"]
            if (not entry.is_file() or not cfg.is_file()
                    or not _no_reparse_between(exp_dir, entry) or not _no_reparse_between(exp_dir, cfg)
                    or not entry.resolve().is_relative_to(exp_resolved) or not cfg.resolve().is_relative_to(exp_resolved)):
                return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                              "next": f"missing or invalid entry/config for arm {aid}"}, 1)
            resolved_plan.append((aid, entry, cfg))
        for aid, entry, cfg in resolved_plan:
            proc = subprocess.run([sys.executable, str(entry), "--config", str(cfg)], cwd=str(args.repo_root),
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if proc.returncode != 0:
                return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                              "next": f"arm {aid} failed with exit {proc.returncode}"}, 1)
        return _emit({"ok": True, "state": "SUBMITTED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"status --experiment {exp_rel}"}, 0)
    train_py = Path(__file__).resolve().parent / "train.py"
    prepared = (spec.get("prepared") or (str(exp_dir / "prepared") if (exp_dir / "prepared").is_dir() else None))
    if not prepared or not Path(prepared).exists() or _is_reparse(Path(prepared)):
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "add contract block or run platforms/local/train.py --prepared <dir>"}, 1)
    proc = subprocess.run([sys.executable, str(train_py), "--prepared", str(prepared)], cwd=str(args.repo_root),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode == 0:
        return _emit({"ok": True, "state": "SUBMITTED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"status --experiment {exp_rel}"}, 0)
    return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None, "next": ""}, 1)


def _cmd_status(args, exp_dir: Path, arm_ids: list[str]) -> int:
    if args.remote:
        return _emit({"ok": False, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids},
                      "next": "local platform has no remote state; omit --remote"}, 1)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids},
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    states = [v["state"] for v in arms.values()]
    state = "UNKNOWN" if (not states or "UNKNOWN" in states) else ("PAUSED" if "PAUSED" in states else ("FAILED" if "FAILED" in states else "COMPLETE"))
    return _emit({"ok": True, "state": state, "arms": arms, "next": ""}, 0)


def _cmd_retrieve(args, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    dest = Path(args.destination)
    if _has_protected_path(dest):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": {}, "next": ""}, 2)
    c_arms = (spec.get("contract") or {}).get("arms") or {}
    arms: dict[str, dict[str, int]] = {}
    to_copy: list[tuple[Path, Path]] = []
    for aid in arm_ids:
        d = exp_dir / aid
        allowed = (set(c_arms[aid]["outputs"].values()) | {"completion.json", "output_manifest.json", "pause_receipt.json"}) if aid in c_arms else None
        files = []
        if d.is_dir() and _no_reparse_between(exp_dir, d):
            for f in d.rglob("*"):
                if f.is_file() and _no_reparse_between(d, f) and not _has_protected_path(f):
                    if allowed is not None and f.name not in allowed:
                        continue
                    files.append(f)
                    to_copy.append((f, Path(aid) / f.relative_to(d)))
        arms[aid] = {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": arms, "next": ""}, 0)
    if dest.exists() and any(dest.iterdir()):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                      "next": "destination must be new or empty"}, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent), prefix=".local-retrieve-") as tmp:
        staged = Path(tmp) / "out"
        staged.mkdir()
        staged_resolved = staged.resolve()
        for src, rel_dst in to_copy:
            dst = staged / rel_dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not _no_reparse_between(staged, dst) or not dst.resolve().is_relative_to(staged_resolved) or _has_protected_path(dst):
                return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                              "next": "unsafe target path inside staged retrieval"}, 1)
            shutil.copy2(src, dst)
        if dest.exists():
            dest.rmdir()
        try:
            os.rename(str(staged), str(dest))
        except OSError:
            return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                          "next": "destination claimed concurrently; retry with a fresh path"}, 1)
    return _emit({"ok": True, "state": "RETRIEVED", "root": str(dest.resolve()), "arms": arms, "next": ""}, 0)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = _JsonArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="verb", required=True)
    for name in ("submit", "status", "retrieve"):
        p = sub.add_parser(name)
        p.add_argument("--experiment", required=True)
        p.add_argument("--repo-root", type=Path, required=True)
        if name == "submit":
            p.add_argument("--execute", action="store_true")
            p.add_argument("--allow-idle-gpu", action="store_true")
        elif name == "status":
            p.add_argument("--remote", action="store_true")
            p.add_argument("--retrieved-root", type=Path)
        else:
            p.add_argument("--destination", type=Path, required=True)
            p.add_argument("--execute", action="store_true")
    try:
        args = ap.parse_args(argv)
        args.repo_root = args.repo_root.resolve()
        exp_rel, exp_dir, spec, arm_ids = _safe_experiment(args.repo_root, args.experiment)
        if args.verb == "submit":
            return _cmd_submit(args, exp_rel, exp_dir, spec, arm_ids)
        if args.verb == "status":
            return _cmd_status(args, exp_dir, arm_ids)
        return _cmd_retrieve(args, exp_dir, spec, arm_ids)
    except SystemExit as exc:
        if exc.code == 0:
            raise
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": "invalid_arguments"}, 2)
    except Exception as exc:
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": str(exc)}, 2)


if __name__ == "__main__":
    raise SystemExit(main())
