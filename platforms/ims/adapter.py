"""Thin IMS platform adapter implementing the subprocess JSON contract."""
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


def _count_arm_files(root: Path, arm_ids: list[str]) -> dict[str, dict[str, int]]:
    out = {}
    for aid in arm_ids:
        d = _find_arm_dir(root, aid, len(arm_ids))
        files = [f for f in d.rglob("*") if f.is_file() and _no_reparse_between(d, f)] if d.is_dir() and _no_reparse_between(root, d) else []
        out[aid] = {"files": len(files), "bytes": sum(f.stat().st_size for f in files)}
    return out


def _ims_submit_script(repo_root: Path) -> Path:
    local = repo_root / "platforms/ims/v4_submit/submit_from_windows.py"
    return local if local.is_file() else Path(__file__).resolve().parent / "v4_submit/submit_from_windows.py"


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


def _bound_ims_spec(repo_root: Path, exp_rel: str, exp_dir: Path, ims_spec_rel: str | None,
                    expected_job: str | None, require_tracked: bool = False) -> Path | None:
    if not ims_spec_rel or not isinstance(ims_spec_rel, str) or not expected_job:
        return None
    norm = ims_spec_rel.replace("\\", "/")
    parts = norm.split("/")
    if ":" in norm or not norm.startswith(exp_rel + "/") or any(p in {"", ".", ".."} for p in parts):
        return None
    p = repo_root / norm
    if not p.is_file() or not _no_reparse_between(exp_dir, p) or not p.resolve().is_relative_to(exp_dir.resolve()):
        return None
    if require_tracked:
        tr = subprocess.run(["git", "-C", str(repo_root), "ls-files", "--error-unmatch", "--", norm],
                            capture_output=True, text=True, check=False)
        if tr.returncode != 0:
            return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("run_id") != expected_job:
        return None
    return p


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
    submit_cfg = (spec.get("contract") or {}).get("submit") or {}
    ims_spec_rel = submit_cfg.get("ims_spec")
    job = submit_cfg.get("run_id") or spec.get("logical_run_id")
    # submit_from_windows.py has no dry-run flag; dry-run validates inputs and echoes the plan only.
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"CONFIRM_IMS -> submit --experiment {exp_rel} --execute"}, 0)
    st = subprocess.run(["git", "-C", str(args.repo_root), "status", "--porcelain"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    tracked_spec = subprocess.run(["git", "-C", str(args.repo_root), "ls-files", "--error-unmatch", "--", f"{exp_rel}/experiment.json"],
                                  capture_output=True, text=True, check=False).returncode == 0
    if st.returncode != 0 or st.stdout.strip() or not tracked_spec:
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "commit experiment.json and run --execute from a clean git worktree"}, 1)
    script = _ims_submit_script(args.repo_root)
    bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, ims_spec_rel, job, require_tracked=True)
    if not script.is_file() or bound is None:
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"provide committed contract.submit.ims_spec under {exp_rel}/ matching run_id"}, 1)
    proc = subprocess.run([sys.executable, str(script), "--repo", str(args.repo_root), "--spec", str(bound)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode == 0:
        return _emit({"ok": True, "state": "SUBMITTED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"status --experiment {exp_rel} --remote"}, 0)
    return _emit({"ok": False, "state": "RECONCILE", "job": job, "arms": arm_ids, "receipt": None,
                  "next": "reconcile IMS scheduler status before retry"}, 1)


def _parse_ims_remote_status(payload: object, arm_ids: list[str], job: str | None) -> tuple[str | None, dict[str, dict]]:
    status_map = {"RUNNING": "RUNNING", "QUEUED": "RUNNING", "RESUME_QUEUED": "RUNNING", "PAUSED": "PAUSED",
                  "COMPLETE": "COMPLETE", "COMPLETED": "COMPLETE", "FAILED": "FAILED", "ERROR": "FAILED"}
    if not isinstance(payload, dict):
        return None, {}
    top = str(payload.get("status", "")).upper()
    if top == "NOT_STAGED":
        return "UNKNOWN", {a: {"state": "UNKNOWN", "marker": f"ims:{job}", "reason": None} for a in arm_ids}
    if top in status_map:
        mapped = status_map[top]
        return mapped, {a: {"state": mapped, "marker": f"ims:{job}", "reason": None} for a in arm_ids}
    stages = payload.get("stages")
    if not isinstance(stages, dict) or not stages:
        return None, {}
    sub_st = str((payload.get("submission") or {}).get("status", "")).lower() if isinstance(payload.get("submission"), dict) else ""
    submitted = sub_st in {"submitted", "submitting", "resume_submitting"}
    req = payload.get("required_outputs")
    expected_stages = (set(req) | set(stages)) if isinstance(req, dict) else set(stages)
    known = {}
    for sname, srec in stages.items():
        raw = str((srec or {}).get("status", "")).upper() if isinstance(srec, dict) else ""
        if raw:
            known[sname] = status_map.get(raw, "UNKNOWN")
    vals = list(known.values())
    if "FAILED" in vals:
        folded = "FAILED"
    elif "PAUSED" in vals:
        folded = "PAUSED"
    elif "RUNNING" in vals:
        folded = "RUNNING"
    elif "UNKNOWN" in vals:
        folded = "UNKNOWN"
    elif len(known) == len(expected_stages) and vals and all(v == "COMPLETE" for v in vals):
        folded = "COMPLETE"
    elif submitted:
        folded = "RUNNING"
    else:
        folded = "UNKNOWN"
    arms = {a: {"state": known.get(a, folded), "marker": f"ims:{job}", "reason": None} for a in arm_ids}
    return folded, arms


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    if args.remote:
        submit_cfg = (spec.get("contract") or {}).get("submit") or {}
        job = submit_cfg.get("run_id") or spec.get("logical_run_id")
        unknown_arms = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
        script = _ims_submit_script(args.repo_root)
        bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, submit_cfg.get("ims_spec"), job)
        if not script.is_file() or bound is None:
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown_arms,
                          "next": f"set contract.submit.ims_spec under {exp_rel}/ for --remote status"}, 1)
        proc = subprocess.run([sys.executable, str(script), "--spec", str(bound), "--status"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try:
            payload = json.loads(proc.stdout) if proc.returncode == 0 else None
        except ValueError:
            payload = None
        mapped, arms = _parse_ims_remote_status(payload, arm_ids, job)
        if not mapped or mapped == "UNKNOWN":
            nxt = "IMS run is NOT_STAGED" if isinstance(payload, dict) and str(payload.get("status", "")).upper() == "NOT_STAGED" else "could not parse structured IMS remote status"
            return _emit({"ok": False, "state": "UNKNOWN", "arms": arms or unknown_arms, "next": nxt}, 1)
        return _emit({"ok": True, "state": mapped, "arms": arms, "next": ""}, 0)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids},
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    states = [v["state"] for v in arms.values()]
    state = "UNKNOWN" if (not states or "UNKNOWN" in states) else ("PAUSED" if "PAUSED" in states else ("FAILED" if "FAILED" in states else "COMPLETE"))
    return _emit({"ok": True, "state": state, "arms": arms, "next": ""}, 0)


def _cmd_retrieve(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    dest = Path(args.destination)
    if _has_protected_path(dest):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": {}, "next": ""}, 2)
    arms = {aid: {"files": 0, "bytes": 0} for aid in arm_ids}
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": arms,
                      "next": f"retrieve --experiment {exp_rel} --destination {dest} --execute"}, 0)
    if dest.exists() and any(dest.iterdir()):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                      "next": "destination must be new or empty"}, 1)
    submit_cfg = (spec.get("contract") or {}).get("submit") or {}
    job = submit_cfg.get("run_id") or spec.get("logical_run_id")
    script = _ims_submit_script(args.repo_root)
    bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, submit_cfg.get("ims_spec"), job)
    if not script.is_file() or bound is None:
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": ""}, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent), prefix=".ims-retrieve-") as tmp:
        staged = Path(tmp) / "out"
        proc = subprocess.run([sys.executable, str(script), "--spec", str(bound), "--retrieve-to", str(staged)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if proc.returncode != 0 or not staged.is_dir():
            return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": ""}, 1)
        for f in staged.rglob("*"):
            if _is_reparse(f) or (f.is_file() and _has_protected_path(f)):
                return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                              "next": "protected or symlinked file blocked before commit to destination"}, 1)
        arms = _count_arm_files(staged, arm_ids)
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
            return _cmd_status(args, exp_rel, exp_dir, spec, arm_ids)
        return _cmd_retrieve(args, exp_rel, exp_dir, spec, arm_ids)
    except SystemExit as exc:
        if exc.code == 0:
            raise
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": "invalid_arguments"}, 2)
    except Exception as exc:
        return _emit({"ok": False, "state": "BLOCKED", "next": "", "error": str(exc)}, 2)


if __name__ == "__main__":
    raise SystemExit(main())
