"""Thin local GPU/CPU platform adapter implementing the subprocess JSON contract."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import _JsonArgumentParser, _emit, _find_arm_dir, _has_protected_path, _is_reparse, _no_reparse_between, _read_arm_state, _safe_experiment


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
    # The prepared-only launch never worked (train.py also needs --repo-root, --data-root, --output): say so, do not fake it.
    return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                  "next": "add a contract block, or run platforms/local/train.py --prepared P --repo-root . --data-root <data-root> --output O"}, 1)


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
