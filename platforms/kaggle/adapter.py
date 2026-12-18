"""Thin Kaggle platform adapter implementing the subprocess JSON contract.

submit takes the pair file <experiment>/pair.json (or submit.pair) for platforms/kaggle/pair.py (see its --help). Without one the adapter writes it
and the arm files from the config (lanes.py): a dry run writes them to a temp folder and prints "artifact"; --execute writes them into the
experiment and stops until they are committed. It then dry-runs the pair, checks that the kernel and arms match, and pushes once.
--resume pushes the next version of the same kernel (pair.py --new-push). A dry run needs a local pause marker; --execute reads Kaggle itself: the kernel must have finished,
its latest output is fetched to a temporary folder, and at least one arm must report paused there.
--cpu-test (a config that says cpu_test true, and only that) pushes with no accelerator; the push is read back and a wrong setting is RECONCILE.
retrieve downloads that pair's pushed outputs (without a pair, owner/slug's latest) and reports the run folder as its root;
status --remote reads the kernel state; status --retrieved-root reads each arm's markers, else the kernel's own verdict (status.json)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lanes
import submit_latency
from adapter_core import SAFE_ID, _count_arm_files, _emit, _find_arm_dir, _fold, _git_clean_head, _has_protected_path, _is_reparse, _read_arm_state, run_adapter

SUBMIT_OK_STATUSES = {"SUBMITTED", "ALREADY_PUSHED", "PUSHED", "SUBMISSION_BOUND", "COMPLETE"}


def _kernel_verdict(base: Path) -> tuple[Path, dict]:
    """A retrieved pair run keeps the kernel's own per-arm verdict in <run>/status.json beside <run>/<arm>/; accept the run folder or its parent."""
    hits = [p for p in (base / "status.json", *sorted(base.glob("*/status.json"))) if p.is_file() and not _is_reparse(p)]
    if len(hits) != 1:
        return base, {}
    try:
        verdict = json.loads(hits[0].read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        verdict = None
    return hits[0].parent, verdict if isinstance(verdict, dict) else {}


def _resolve_kaggle_kernel(spec: dict, exp_dir: Path, arm_ids: list[str]) -> tuple[str | None, str | None]:
    exp_owner, exp_slug = lanes.stated_ids(spec)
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


def _run_json(command: list[str]):
    proc = subprocess.run([sys.executable, *command], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        out = None
    return proc, out if isinstance(out, dict) else None


def _check_pair(path: Path, repo_root: Path) -> None:
    import pair  # heavy import, and only a dry run needs it
    pair.load(Namespace(pair=path, repo_root=repo_root))


def _remote_resume_problem(owner: str, slug: str, arm_ids: list[str]) -> str | None:
    """Why a resume cannot go on, or None when Kaggle says the kernel finished with a paused arm (state first, then its latest output in a temp folder)."""
    def call(*more):
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "kernel_download.py"), "--kernel", f"{owner}/{slug}", *more],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try:
            return json.loads(proc.stdout) if proc.returncode == 0 else None
        except ValueError:
            return None
    info = call()
    state = str((info or {}).get("scheduler_status") or "").upper()
    if not state:
        return "could not read the kernel's state on Kaggle"
    if state in {"RUNNING", "QUEUED"}:
        return f"{owner}/{slug} is {state}: wait until it finishes"
    with tempfile.TemporaryDirectory(prefix="kaggle-resume-") as tmp:
        if call("--destination", str(Path(tmp) / "out"), "--summarize") is None:
            return "could not retrieve the kernel's latest output to read its arm verdicts"
        rows = [_kernel_verdict(Path(tmp) / "out")[1].get(a) for a in arm_ids]
    if not all(isinstance(r, dict) for r in rows):
        return "the kernel's output has no verdict for this experiment's arms"
    if any(r.get("paused") for r in rows):
        return None
    return "nothing to resume: every arm is complete" if all(r.get("complete") for r in rows) else "an arm failed (it did not pause): a resume would not continue it"


def _kernel_is_absent(owner: str, slug: str) -> bool:
    """True only when Kaggle itself says this kernel does not exist (a lost first push left no kernel, so a new push is safe)."""
    from molgap.common.kaggle import connect_kaggle, kernel_source
    from molgap.kaggle_credentials import resolve_owner_credentials
    return kernel_source(connect_kaggle(resolve_owner_credentials(owner, None, profile_path=None, key_dir=None)), f"{owner}/{slug}") is None


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    sub = spec.get("submit") or (spec.get("contract") or {}).get("submit") or {}
    owner, slug = _resolve_kaggle_kernel(spec, exp_dir, arm_ids)
    job = f"{owner}/{slug}" if owner and slug else None
    reply = lambda ok, state, nxt="", out_job=job, **more: _emit(  # noqa: E731
        {"ok": ok, "state": state, "job": out_job, "arms": arm_ids, "receipt": None, "next": nxt, **more}, 0 if ok else 1)
    cpu = bool(getattr(args, "cpu_test", False))
    if cpu != (spec.get("cpu_test") is True):  # a real experiment is never pushed as a CPU test, and a CPU test never as a real one
        return reply(False, "BLOCKED", "--cpu-test and the config's top-level cpu_test true must go together")
    if not (args.repo_root / (sub.get("pair") or f"{exp_rel}/pair.json")).is_file() and len(arm_ids) != 2 and not (len(arm_ids) == 1 and (args.allow_idle_gpu or cpu)):
        return reply(False, "BLOCKED", "pass --allow-idle-gpu for single-arm Kaggle submit")
    if args.resume and args.execute and job:
        if problem := _remote_resume_problem(owner, slug, arm_ids):
            return reply(False, "BLOCKED", problem)
    elif args.resume and not any(_read_arm_state(_find_arm_dir(exp_dir, a, len(arm_ids)), args.repo_root)["state"] == "PAUSED" for a in arm_ids):
        return reply(False, "BLOCKED", "no paused arm (pause marker) in this experiment: nothing to resume")
    if not job:
        return reply(False, "BLOCKED", "set submit owner and slug (or kaggle.kernel) in experiment.json")
    pair_rel = sub.get("pair") or f"{exp_rel}/pair{'_resume' if args.resume else ''}.json"
    made = not (args.repo_root / pair_rel).is_file()
    if not args.execute or made:
        out_dir = exp_dir
        if not args.execute:  # a fixed folder per checkout and experiment, so a rerun gives the same answer
            out_dir = Path(tempfile.gettempdir()) / f"kaggle-pair-{hashlib.sha1(str(args.repo_root).encode()).hexdigest()[:8]}-{exp_dir.name}"
            shutil.rmtree(out_dir, ignore_errors=True)
        try:
            path = lanes.build(spec, exp_dir, arm_ids, args.repo_root, out_dir, owner, slug, args.resume) if made else args.repo_root / pair_rel
            _check_pair(path, args.repo_root)
        except Exception as exc:  # noqa: BLE001 - any failure is a blocked submit, not a crash
            return reply(False, "BLOCKED", f"no valid pair file: {exc}")
        if not args.execute:
            return reply(True, "DRY_RUN", f"submit --experiment {exp_rel} --execute" + (" --cpu-test" if cpu else ""), artifact=str(path))
        return reply(False, "BLOCKED", f"pair and arm files written under {exp_rel}; commit them, then rerun", artifact=str(path))
    tracked = subprocess.run(["git", "-C", str(args.repo_root), "ls-files", "--error-unmatch", "--", f"{exp_rel}/experiment.json", pair_rel],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", check=False).returncode == 0
    if _git_clean_head(args.repo_root) is None or not tracked:
        return reply(False, "BLOCKED", "commit experiment.json and the pair file and run --execute from a clean git worktree")
    command = [str(Path(__file__).resolve().parent / "pair.py"), "push", str(args.repo_root / pair_rel), "--repo-root", str(args.repo_root),
               *(["--allow-idle-gpu"] if args.allow_idle_gpu else []), *(["--cpu"] if cpu else []), *(["--new-push"] if args.resume else [])]
    _, plan = _run_json(command)  # a dry run: it stages at HEAD and verifies; nothing is pushed
    if plan is None or plan.get("status") != "DRY_RUN":
        return reply(False, "BLOCKED", str((plan or {}).get("reason") or "the pair could not be staged"))
    if plan.get("kernel") != job or not set(arm_ids) <= set(plan.get("arms", ())):
        return reply(False, "BLOCKED", "the pair file does not match this experiment's kernel and arms")
    proc, out = _run_json([*command, "--execute"])
    if out is not None and str(out.get("status")) == "PUSH_STATE_UNKNOWN" and not args.resume and _kernel_is_absent(owner, slug):
        proc, out = _run_json([*command, "--execute", "--new-push"])  # an earlier push was lost and Kaggle lists no such kernel
    if out is None:
        tail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])[:400]
        return reply(False, "RECONCILE", f"submitter output malformed after launch; reconcile Kaggle journal before retry. Last lines: {tail}")
    status, out_job = str(out.get("status", "")).upper(), out.get("kernel") or job
    push = out.get("push") or {}
    receipt = str(Path(out["stage_dir"]) / "push_receipt.json") if out.get("stage_dir") and (push or status == "ALREADY_PUSHED") else None
    cpu_settings = push.get("kernel_settings")
    if proc.returncode == 0 and status in SUBMIT_OK_STATUSES:
        submit_latency.record("kaggle", exp_rel)
        return reply(True, "SUBMITTED", f"status --experiment {exp_rel} --remote", out_job,
                     receipt=receipt, cpu_settings=cpu_settings)
    if status == "BLOCKED":
        return reply(False, "BLOCKED", str(out.get("reason") or out.get("error") or ""), out_job)
    note = (out.get("push") or {}).get("next_action") if (out.get("push") or {}).get("settings_ok") is False else None
    return reply(False, "RECONCILE", note or f"uncertain post-launch status ({status}: {out.get('reason') or out.get('error') or '-'}); reconcile Kaggle journal before retry", out_job,
                 receipt=receipt, cpu_settings=cpu_settings)


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    if args.remote:
        owner, slug = _resolve_kaggle_kernel(spec, exp_dir, arm_ids)
        unknown_arms = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
        if not (owner and slug):
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown_arms,
                          "next": "set contract.submit owner/slug for --remote status"}, 1)
        retriever = Path(__file__).resolve().parent / "kernel_download.py"  # --kernel without --destination is strictly status-only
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
        if mapped != "UNKNOWN":
            submit_latency.mark_started("kaggle", exp_rel)  # a status query is the first sign of training; the log notes its source
        arms = {a: {"state": mapped, "marker": f"kaggle:{owner}/{slug}", "reason": None} for a in arm_ids}
        return _emit({"ok": True, "state": mapped, "arms": arms, "next": ""}, 0)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids},
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    base, verdict = _kernel_verdict(base) if args.retrieved_root else (base, {})
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    for aid, row in arms.items():
        v = verdict.get(aid)
        if row["state"] == "UNKNOWN" and row["marker"] is None and isinstance(v, dict):  # a staged arm keeps its markers one folder down
            arms[aid] = {"state": "COMPLETE" if v.get("complete") else "PAUSED" if v.get("paused") else "FAILED", "marker": str(base / "status.json"), "reason": None}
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
        here = Path(__file__).resolve().parent
        pair = (spec.get("submit") or (spec.get("contract") or {}).get("submit") or {}).get("pair") or f"{exp_rel}/pair.json"
        pair = pair if (args.repo_root / pair).is_file() else None  # no committed pair file: the kernel's own latest output, as before
        pin = ([str(here / "pair.py"), "retrieve", str(args.repo_root / pair), "--repo-root", str(args.repo_root)] if pair
               else [str(here / "kernel_download.py"), "--kernel", f"{owner}/{slug}", "--summarize"])
        proc = subprocess.run([sys.executable, *pin, "--destination", str(staged)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if proc.returncode != 0 or not staged.is_dir():
            return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": ""}, 1)
        for f in staged.rglob("*"):
            if _is_reparse(f) or (f.is_file() and _has_protected_path(f)):
                return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                              "next": "protected or symlinked file blocked before commit to destination"}, 1)
        arms = _count_arm_files(_kernel_verdict(staged)[0], arm_ids)
        if dest.exists():
            dest.rmdir()
        try:
            os.rename(str(staged), str(dest))
        except OSError:
            return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms,
                          "next": "destination claimed concurrently; retry with a fresh path"}, 1)
    return _emit({"ok": True, "state": "RETRIEVED", "root": str(_kernel_verdict(dest)[0].resolve()), "arms": arms, "next": ""}, 0)


def main(argv=None) -> int:
    return run_adapter(__doc__, _cmd_submit, _cmd_status, _cmd_retrieve, argv)

if __name__ == "__main__":
    raise SystemExit(main())
