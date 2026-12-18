"""Thin local GPU/CPU platform adapter implementing the subprocess JSON contract."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_core import _emit, _find_arm_dir, _has_protected_path, _is_reparse, _no_reparse_between, _read_arm_state, run_adapter


def _run_root(spec: dict) -> Path:
    """Where a run writes: <artifact_root>/runs/<logical_run_id>/<attempt_id>, the folder the other platforms use; never inside the git checkout."""
    mp = spec.get("machine_profile")
    try:
        art = Path(json.loads(Path(mp).read_text(encoding="utf-8"))["artifact_root"]) if isinstance(mp, str) and Path(mp).is_file() else None
    except (OSError, ValueError, KeyError):
        art = None
    return (art or Path("D:/molgap-artifacts")) / "runs" / str(spec.get("logical_run_id") or "run") / str(spec.get("attempt_id") or "v1")


def _jobs(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> tuple[list[tuple[str, list[str]]] | None, str]:
    """(label suffix, command) per queued job, or (None, why). One job for the experiment entry, one per arm for a contract."""
    c_arms = (spec.get("contract") or {}).get("arms")
    if not c_arms:
        entry = ((spec.get("platform") or {}).get("local") or {}).get("entry")
        if not entry or (args.execute and not (args.repo_root / entry).is_file()):
            return None, "add platform.local.entry (an existing script) or a contract block"
        return [("", ["python", entry, "--root", str(_run_root(spec))])], ""
    exp_resolved, jobs = exp_dir.resolve(), []
    for aid in arm_ids:
        entry, cfg = args.repo_root / c_arms[aid]["entry"], args.repo_root / c_arms[aid]["config"]
        if args.execute and (not entry.is_file() or not cfg.is_file() or not _no_reparse_between(exp_dir, entry) or not _no_reparse_between(exp_dir, cfg)
                or not entry.resolve().is_relative_to(exp_resolved) or not cfg.resolve().is_relative_to(exp_resolved)):
            return None, f"missing or invalid entry/config for arm {aid}"
        jobs.append((f"-{aid}", ["python", str(entry), "--config", str(cfg)]))
    return jobs, ""


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    """Queue the experiment in the local scheduler (platforms/local/local_sched.py); nothing runs in the foreground.

    --dry-run writes the job files into a throwaway scheduler directory (never the real queue, never a daemon)."""
    job = spec.get("logical_run_id")
    blocked = lambda why: _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None, "next": why}, 1)  # noqa: E731
    jobs, why = _jobs(args, exp_rel, exp_dir, spec, arm_ids)
    if jobs is None:
        return blocked(why)
    if args.resume and not any(_read_arm_state(_find_arm_dir(base, a, len(arm_ids)), args.repo_root)["state"] == "PAUSED"
                               for a in arm_ids for base in (exp_dir, _run_root(spec))):
        return blocked(f"no paused arm under {exp_rel}; submit without --resume")
    loc = (spec.get("platform") or {}).get("local") or {}
    gpu = (loc.get("accelerator") or ("gpu" if loc.get("gpu") else "cpu")).lower() != "cpu"
    label, cpus, ram = exp_dir.name, int(loc.get("cpus") or 1), loc.get("ram_gb")
    # The scripts continue from their own checkpoints when rerun, so the resume command is the original command.
    if args.execute:
        ids = []
        for suffix, cmd in jobs:
            flags = ["--label", label + suffix, "--cpus", str(cpus), "--cwd", str(args.repo_root)] + (["--gpu"] if gpu else []) + (["--ram-gb", str(ram)] if ram else [])
            flags += ["--resume-cmd", shlex.join(c.replace("\\", "/") if i else "python" for i, c in enumerate(cmd))] + (["--after", ids[-1]] if ids else [])
            proc = subprocess.run([sys.executable, str(Path(__file__).with_name("local_sched.py")), "submit", *flags, "--", *cmd],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if proc.returncode != 0 or not proc.stdout.strip():
                return blocked(f"scheduler submit failed: {proc.stderr.strip()[-200:]}")
            ids.append(proc.stdout.strip().splitlines()[-1])
        return _emit({"ok": True, "state": "SUBMITTED", "job": job, "arms": arm_ids, "receipt": None, "jobs": ids, "next": f"status --experiment {exp_rel}"}, 0)
    import local_sched as ls  # imported here: the scheduler module reads its queue directory when imported
    ls.ROOT = Path(tempfile.mkdtemp(prefix="molgap-dryrun-sched-"))
    (ls.ROOT / "jobs").mkdir()
    paths: list[Path] = []
    for suffix, cmd in jobs:
        ns = argparse.Namespace(label=label + suffix, cwd=str(args.repo_root), env=[], gpu=gpu, gpu_mib=None, cpus=cpus, ram_gb=ram, priority=5,
                                after=[], not_before=None, max_wall_min=None, retries=0, est_min=None, resume_cmd=None, resume_ckpt=None)
        j = ls.new_job(ns, cmd)
        j["after"] = [p.stem for p in paths[-1:]]
        if args.resume:
            j["resume"] = {"cmd": j["cmd"]}
        ls.put(ls.jp(j["id"]), j)
        paths.append(ls.jp(j["id"]))
    return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None, "artifact": str(paths[0].resolve()),
                  "next": f"submit --experiment {exp_rel} --execute" + (" --resume" if args.resume else "")}, 0)


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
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


def _cmd_retrieve(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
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
    return run_adapter(__doc__, _cmd_submit, _cmd_status, _cmd_retrieve, argv)

if __name__ == "__main__":
    raise SystemExit(main())
