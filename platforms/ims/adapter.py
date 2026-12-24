"""Thin IMS platform adapter implementing the subprocess JSON contract."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import submit_latency
from adapter_core import SAFE_ID, _count_arm_files, _emit, _find_arm_dir, _has_protected_path, _is_reparse, _no_reparse_between, _read_arm_state, run_adapter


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

def _ims_submit_script(repo_root: Path) -> Path:
    local = repo_root / "platforms/ims/v4_submit/submit_from_windows.py"
    return local if local.is_file() else Path(__file__).resolve().parent / "v4_submit/submit_from_windows.py"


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
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if tr.returncode != 0:
            return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("run_id") != expected_job:
        return None
    return p


def _ims_target(spec: dict, exp_rel: str, exp_dir: Path) -> tuple[str | None, str | None]:
    """(repo-relative run spec, its run_id). A directory with serial_spec.json or run_spec.json submits through run_spec.json."""
    if "ims" not in spec:
        cfg = (spec.get("contract") or {}).get("submit") or {}
        return cfg.get("ims_spec"), cfg.get("run_id") or spec.get("logical_run_id")
    try:
        return f"{exp_rel}/run_spec.json", json.loads((exp_dir / "run_spec.json").read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError):
        return None, None


def _load_launcher():
    path = Path(__file__).resolve().parent / "v4_submit/launcher.py"
    sys.path.insert(0, str(path.parent))
    try:
        mod_spec = importlib.util.spec_from_file_location("ims_launcher_dry", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(path.parent))


def _cpu_gate(data: dict, cpu_test: bool) -> None:
    """A CPU test job needs the cpu runtime AND "cpu_test": true in its spec AND --cpu-test; any one missing is refused."""
    launcher = _load_launcher()
    is_cpu = data.get("runtime_id") == launcher.CPU_RUNTIME_ID
    if is_cpu != cpu_test or is_cpu != (data.get("cpu_test") is True):
        raise RuntimeError("a CPU test job needs the cpu runtime, cpu_test true in run_spec.json, and --cpu-test together")


def _filled_run_spec(repo_root: Path, run_spec: Path, cpu_test: bool = False) -> Path:
    """What submit_from_windows would freeze, written to a temp file and checked by the launcher; the repository is not touched."""
    base = repo_root if subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"], capture_output=True).returncode == 0 \
        else Path(__file__).resolve().parents[2]  # a repository with no commit yet: use this checkout's HEAD
    commit = subprocess.run(["git", "-C", str(base), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()
    digest = hashlib.sha256()
    with subprocess.Popen(["git", "-C", str(base), "archive", "--format=tar.gz", commit], stdout=subprocess.PIPE) as proc:
        for block in iter(lambda: proc.stdout.read(1 << 20), b""):
            digest.update(block)
    if proc.returncode:
        raise RuntimeError("git archive failed")
    data = json.loads(run_spec.read_text(encoding="utf-8"))
    _cpu_gate(data, cpu_test)
    contract = (repo_root / str((data.get("contract") or {}).get("path", ""))).resolve()
    if not contract.is_file() or not contract.is_relative_to(repo_root.resolve()):
        raise RuntimeError("contract.path is not a file inside the repository")
    data["source"] = {"commit": commit, "archive_sha256": digest.hexdigest()}
    data["contract"]["sha256"] = hashlib.sha256(contract.read_bytes()).hexdigest()
    launcher, base_dir = _load_launcher(), Path(__file__).resolve().parent / "v4_submit"
    launcher.validate_spec(data, launcher.load_json(base_dir / "dataset_registry.json"), launcher.with_builtin_runtimes(launcher.load_json(base_dir / "runtime_registry.json")))
    launcher.require_policy_worker(data, repo_root)
    out = Path(tempfile.mkdtemp(prefix="molgap-ims-dry-")) / "run_spec.json"
    out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _check_serial(repo_root: Path, serial: Path) -> None:
    data = json.loads(serial.read_text(encoding="utf-8"))
    if data.get("format") != "molgap-ims-family-serial-v1" or not data.get("items"):
        raise RuntimeError("not a serial spec")
    for item in data["items"]:
        recipe = (repo_root / item["recipe"]).resolve()
        if not recipe.is_file() or not recipe.is_relative_to(repo_root.resolve()) or hashlib.sha256(recipe.read_bytes()).hexdigest() != item["recipe_sha256"]:
            raise RuntimeError(f"recipe {item['recipe']} is missing or changed")


def _dry_artifact(repo_root: Path, exp_dir: Path, spec: dict, cpu_test: bool = False) -> Path:
    """The file the real submit would send: a serial chain is its serial_spec.json (recipe hashes checked), a run is its filled run_spec.json."""
    if spec["ims"]["kind"] == "serial":
        if cpu_test:
            raise RuntimeError("--cpu-test runs single-recipe jobs only")
        _check_serial(repo_root, exp_dir / "serial_spec.json")
        return exp_dir / "serial_spec.json"
    return _filled_run_spec(repo_root, exp_dir / "run_spec.json", cpu_test)


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    ims_spec_rel, job = _ims_target(spec, exp_rel, exp_dir)
    resume = getattr(args, "resume", False)
    cpu_test = bool(getattr(args, "cpu_test", False))
    blocked = lambda why: _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None, "next": why}, 1)
    if resume and not args.execute and "PAUSED" not in {_read_arm_state(_find_arm_dir(exp_dir, a, len(arm_ids)), args.repo_root)["state"] for a in arm_ids}:
        return blocked("no pause marker in this experiment: nothing to resume")
    # submit_from_windows.py has no dry-run flag; dry-run builds and checks the artifact locally and never contacts IMS.
    if not args.execute:
        extra = {}
        if "ims" in spec:
            try:
                extra["artifact"] = str(_dry_artifact(args.repo_root, exp_dir, spec, cpu_test))
            except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                return blocked(f"submit artifact rejected: {exc}")
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None, **extra,
                      "next": f"CONFIRM_IMS -> submit --experiment {exp_rel}{' --resume' if resume else ''} --execute"}, 0)
    script = _ims_submit_script(args.repo_root)
    bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, ims_spec_rel, job, require_tracked=True)
    if not script.is_file() or bound is None:  # submit_from_windows.py refuses a dirty tree when it packages
        return blocked(f"commit {ims_spec_rel or 'the IMS run spec'} under {exp_rel}/ and run --execute from a clean git worktree")
    try:
        _cpu_gate(json.loads(bound.read_text(encoding="utf-8")), cpu_test)
    except (RuntimeError, ValueError, OSError) as exc:
        return blocked(str(exc))
    cmd = [sys.executable, str(script), "--repo", str(args.repo_root), "--spec", str(bound)]
    if resume:  # the remote must really be paused before a resume is sent
        probe = subprocess.run([*cmd, "--status"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try:
            folded = _parse_ims_remote_status(json.loads(probe.stdout), arm_ids, job)[0] if probe.returncode == 0 else None
        except ValueError:
            folded = None
        if folded != "PAUSED":
            return blocked(f"remote IMS state is {folded or 'unreadable'}, not PAUSED")
        cmd.append("--resume")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode == 3:  # NOT_SENT: the script refused to package, nothing reached IMS
        return blocked(proc.stderr.strip()[-400:])
    if proc.returncode == 0:
        submit_latency.record("ims", exp_rel)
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
    if sub_st.endswith("_unknown"):  # an uncertain submission journal outranks stage folding
        folded = "UNKNOWN"
    elif "FAILED" in vals:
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
        ims_spec_rel, job = _ims_target(spec, exp_rel, exp_dir)
        unknown_arms = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
        script = _ims_submit_script(args.repo_root)
        bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, ims_spec_rel, job)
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
        if mapped != "UNKNOWN":
            submit_latency.mark_started("ims", exp_rel)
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
    ims_spec_rel, job = _ims_target(spec, exp_rel, exp_dir)
    script = _ims_submit_script(args.repo_root)
    bound = _bound_ims_spec(args.repo_root, exp_rel, exp_dir, ims_spec_rel, job)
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
    return run_adapter(__doc__, _cmd_submit, _cmd_status, _cmd_retrieve, argv, layout=_ims_layout)

if __name__ == "__main__":
    raise SystemExit(main())
