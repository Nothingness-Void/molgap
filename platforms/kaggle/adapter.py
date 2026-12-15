"""Thin Kaggle platform adapter implementing the subprocess JSON contract."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import SAFE_ID, _JsonArgumentParser, _count_arm_files, _emit, _find_arm_dir, _fold, _git_clean_head, _has_protected_path, _is_reparse, _read_arm_state, _safe_experiment

SUBMIT_OK_STATUSES = {"SUBMITTED", "ALREADY_PUSHED", "PUSHED", "SUBMISSION_BOUND", "COMPLETE"}


def _resolve_kaggle_kernel(spec: dict, exp_dir: Path, arm_ids: list[str]) -> tuple[str | None, str | None]:
    submit_cfg = (spec.get("contract") or {}).get("submit") or {}
    exp_owner, exp_slug = submit_cfg.get("owner"), submit_cfg.get("slug")
    if exp_owner and exp_slug:
        return str(exp_owner), str(exp_slug)
    lrid = spec.get("logical_run_id")
    attempt = spec.get("attempt_id") or "v1"
    if isinstance(lrid, str) and SAFE_ID.fullmatch(lrid) and isinstance(attempt, str) and SAFE_ID.fullmatch(attempt):
        art_root = Path("D:/molgap-artifacts")
        mp = spec.get("machine_profile")
        if isinstance(mp, str) and Path(mp).is_file() and not _is_reparse(Path(mp)) and not _has_protected_path(Path(mp)):
            try:
                cand_art = Path(json.loads(Path(mp).read_text(encoding="utf-8")).get("artifact_root") or art_root)
                if not _is_reparse(cand_art):
                    art_root = cand_art
            except (OSError, ValueError):
                pass
        run_dir = art_root / "runs" / lrid / attempt
        probes = (
            (run_dir / "operations/launch_receipt.json", lambda d: (d.get("canonical_platform_reference") or {}).get("value")),
            (run_dir / "operations/submission_state.json", lambda d: d.get("kernel") or (d.get("submission") or {}).get("kernel")),
            (run_dir / "inputs/workflow_plan.json", lambda d: d.get("kernel")),
            (run_dir / "prepared/kernel/kernel-metadata.json", lambda d: d.get("id")),
            (exp_dir / "audit_closure" / f"roles_{arm_ids[0]}.json", lambda d: d.get("run_reference") or ((d.get("context") or {}).get("run_reference"))),
        )
        for p, getter in probes:
            if p.is_file() and not _is_reparse(p):
                try:
                    raw = getter(json.loads(p.read_text(encoding="utf-8")))
                except (OSError, ValueError, AttributeError):
                    raw = None
                if isinstance(raw, str) and "/" in raw:
                    o, s = raw.split("/", 1)
                    if (SAFE_ID.fullmatch(o) and SAFE_ID.fullmatch(s)
                            and (not exp_owner or o == str(exp_owner))
                            and (not exp_slug or s == str(exp_slug))):
                        return o, s
    owner = exp_owner or (spec.get("authority") or {}).get("account")
    slug = exp_slug or lrid
    return (str(owner) if owner else None), (str(slug) if slug else None)


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    submit_cfg = (spec.get("contract") or {}).get("submit") or {}
    owner, slug = _resolve_kaggle_kernel(spec, exp_dir, arm_ids)
    job = f"{owner}/{slug}" if owner and slug else None
    if len(arm_ids) != 2 and not (len(arm_ids) == 1 and args.allow_idle_gpu):
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "pass --allow-idle-gpu for single-arm Kaggle submit"}, 1)
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"submit --experiment {exp_rel} --execute"}, 0)
    if not job:
        return _emit({"ok": False, "state": "BLOCKED", "job": None, "arms": arm_ids, "receipt": None,
                      "next": "set contract.submit owner and slug"}, 1)
    head = _git_clean_head(args.repo_root)
    tracked_spec = subprocess.run(["git", "-C", str(args.repo_root), "ls-files", "--error-unmatch", "--", f"{exp_rel}/experiment.json"],
                                  capture_output=True, text=True, check=False).returncode == 0
    if head is None or not tracked_spec:
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "commit experiment.json and run --execute from a clean git worktree"}, 1)
    stage_dir = submit_cfg.get("stage_dir")
    if not stage_dir:
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "set contract.submit.stage_dir"}, 1)
    receipt_file = Path(stage_dir) / "build_receipt.json"
    if not receipt_file.is_file() or _is_reparse(Path(stage_dir)) or _is_reparse(receipt_file):
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "stage bundle before submit --execute"}, 1)
    br = json.loads(receipt_file.read_text(encoding="utf-8"))
    br_arms = {a.get("arm_id"): a for a in (br.get("arms") or []) if isinstance(a, dict)}
    c_arms = (spec.get("contract") or {}).get("arms") or {}
    embedded = set(br.get("embedded_files") or []) if isinstance(br.get("embedded_files"), list) else set()
    entries_match = all(
        (not c_arms) or (
            br_arms.get(aid, {}).get("entry") == c_arms.get(aid, {}).get("entry")
            and (
                br_arms.get(aid, {})["config"] == c_arms.get(aid, {}).get("config")
                if "config" in br_arms.get(aid, {})
                else c_arms.get(aid, {}).get("config") in embedded
            )
        )
        for aid in arm_ids
    )
    if (br.get("source_dirty") is not False or br.get("source_commit") != head
            or set(br_arms) != set(arm_ids) or br.get("kernel") != job or not entries_match):
        return _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "staged build_receipt.json does not match committed experiment/arms/entries/job"}, 1)
    ops = Path(__file__).resolve().parent / "experiment_ops.py"
    proc = subprocess.run([sys.executable, str(ops), "submit", "--stage-dir", str(stage_dir), "--execute"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    try:
        out = json.loads(proc.stdout)
        if not isinstance(out, dict):
            out = None
    except ValueError:
        out = None
    if out is None:
        return _emit({"ok": False, "state": "RECONCILE", "job": job, "arms": arm_ids, "receipt": None,
                      "next": "submitter output malformed after launch; reconcile Kaggle journal before retry"}, 1)
    status = str(out.get("status", "")).upper()
    out_job = out.get("kernel") or job
    if proc.returncode == 0 and status in SUBMIT_OK_STATUSES:
        return _emit({"ok": True, "state": "SUBMITTED", "job": out_job, "arms": arm_ids, "receipt": None,
                      "next": f"status --experiment {exp_rel} --remote"}, 0)
    if status == "BLOCKED":
        return _emit({"ok": False, "state": "BLOCKED", "job": out_job, "arms": arm_ids, "receipt": None, "next": ""}, 1)
    return _emit({"ok": False, "state": "RECONCILE", "job": out_job, "arms": arm_ids, "receipt": None,
                  "next": "uncertain post-launch status; reconcile Kaggle journal before retry"}, 1)


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    if args.remote:
        owner, slug = _resolve_kaggle_kernel(spec, exp_dir, arm_ids)
        unknown_arms = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
        if not (owner and slug):
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown_arms,
                          "next": "set contract.submit owner/slug for --remote status"}, 1)
        retriever = Path(__file__).resolve().parent / "retrieve_family_outputs.py"
        # Invoking retrieve_family_outputs.py with --kernel and no --destination is strictly status-only.
        proc = subprocess.run([sys.executable, str(retriever), "--kernel", f"{owner}/{slug}"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try:
            payload = json.loads(proc.stdout) if proc.returncode == 0 else None
        except ValueError:
            payload = None
        smap = {"RUNNING": "RUNNING", "QUEUED": "RUNNING", "COMPLETE": "COMPLETE", "COMPLETED": "COMPLETE",
                "ERROR": "FAILED", "FAILED": "FAILED", "CANCEL_ACKNOWLEDGED": "PAUSED", "CANCELLED": "PAUSED"}
        mapped = (smap.get(str(payload.get("scheduler_status") or "").upper())
                  or smap.get(str(payload.get("status") or "").upper())) if isinstance(payload, dict) else None
        if not mapped:
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown_arms,
                          "next": "could not parse structured Kaggle remote status"}, 1)
        arms = {a: {"state": mapped, "marker": f"kaggle:{owner}/{slug}", "reason": None} for a in arm_ids}
        return _emit({"ok": True, "state": mapped, "arms": arms, "next": ""}, 0)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids},
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    state = _fold(arms)
    nxt = f"retrieve --experiment {exp_rel}" if state in {"COMPLETE", "PAUSED"} else ""
    return _emit({"ok": True, "state": state, "arms": arms, "next": nxt}, 0)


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
    owner, slug = _resolve_kaggle_kernel(spec, exp_dir, arm_ids)
    if not (owner and slug):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": ""}, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent), prefix=".kaggle-retrieve-") as tmp:
        staged = Path(tmp) / "out"
        ops = Path(__file__).resolve().parent / "experiment_ops.py"
        stage = ((spec.get("contract") or {}).get("submit") or {}).get("stage_dir")
        pin = ["--stage-dir", str(stage)] if stage and (Path(stage) / "push_receipt.json").is_file() else ["--kernel", f"{owner}/{slug}"]
        proc = subprocess.run([sys.executable, str(ops), "retrieve", *pin, "--destination", str(staged)],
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
