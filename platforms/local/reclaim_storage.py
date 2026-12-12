"""Automatic local storage reclamation for closed MolGap experiments and host caches.

Default mode is read-only dry-run. Pass `--execute` to write a durable retirement
receipt and remove eligible disposable files (proof archives, determinism copies,
optimizer resume checkpoints, intermediate pass snapshots, and ephemeral smoke/verify
subdirectories inside closed experiments).

Protected files are NEVER removed: selected/best/EMA weights, predictions, decision
docs, JSON evidence/metrics, `source.tar.gz`, git-tracked files, symlinks/junction
targets, open items in `CURRENT_STATE.md`, and anything referenced by active worktrees.

Examples:
  platforms/local/reclaim_storage.py --auto-closed
  platforms/local/reclaim_storage.py --auto-closed --include-host-caches --execute
  platforms/local/reclaim_storage.py --experiment experiments/pcqm_rank4_rand_smiles_100k_20261204 --execute
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time

REPO_DEFAULT = Path(__file__).resolve().parents[2]
PROFILE_DEFAULT = Path("D:/molgap-machine-profile.json")
REPARSE_FLAG = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

PROOF_NAMES = frozenset({
    "native_proofs.zip",
    "actual_resume_proofs.zip",
    "resume_proof.zip",
    "resume_proofs.zip",
    "repeat-a.pt",
    "repeat-b.pt",
    "resumed.pt",
    "resumed-first.pt",
    "fill-enabled.pt",
})
CKPT_NAMES = frozenset({"last_checkpoint.pt", "checkpoint.pt", "latest_training.pt", "last.pt"})
KEEP_TOKENS = (
    "selected_model", "best_model", "best_development", "ema",
    "prediction", "_oof", "oof_", "oof.", "tail_holdout", "official_valid",
)
EPHEMERAL_DIR_PREFIXES = (
    "verify_work", "smoke", "pre_pi_fix", "frozen_init_rehearsal",
    "rehearsal", "resume_dataset", "interrupted-", "scratch",
    "source_roundtrip", "mirror-dev",
)
EPHEMERAL_DIR_SUFFIXES = ("-roundtrip", "-error-output")
SCANNED_ARTIFACT_CONTAINERS = ("retrieved", "runs", "reconciliation", "acceptance", "recovery")
NEVER_TOUCH_TOP_DIRS = frozenset({
    "molgap-vault", "tier1-retirement", "retirement", "papers", "handoffs",
    "initializations", "tail_holdout", "official_eval", "source-packages",
    "local_preparation_failures", "operations", "co_scientist_runs",
})


def _is_reparse(path: Path) -> bool:
    try:
        info = os.lstat(path)
        return bool(getattr(info, "st_file_attributes", 0) & REPARSE_FLAG) or os.path.islink(path)
    except OSError:
        return False


def _norm_slug(name: str) -> str:
    slug = Path(name).name.strip().lower().replace("_", "-")
    for prefix in ("local-pcqm-", "pcqm-", "t-local-pcqm-", "t-pcqm-", "t-"):
        if slug.startswith(prefix):
            slug = slug[len(prefix):]
    return slug


def _is_ckpt(low: str) -> bool:
    return (
        low in CKPT_NAMES
        or low.endswith("__checkpoint.pt")
        or (low.startswith("checkpoint_pass") and low.endswith(".pt"))
        or (("snapshot_pass" in low) and low.endswith(".pt"))
    )


def _is_ephemeral_part(part_low: str) -> bool:
    return any(part_low.startswith(p) for p in EPHEMERAL_DIR_PREFIXES) or any(
        part_low.endswith(s) for s in EPHEMERAL_DIR_SUFFIXES
    )


def _is_protected_file(low: str) -> bool:
    if low == "source.tar.gz":
        return True
    return any(tok in low for tok in KEEP_TOKENS)


def _resolve_artifact_root(profile: Path | None, artifact_root: Path | None) -> Path:
    if artifact_root is not None:
        return artifact_root.resolve()
    if profile is not None and profile.is_file():
        try:
            data = json.loads(profile.read_text(encoding="utf-8"))
            if data.get("artifact_root"):
                return Path(data["artifact_root"]).resolve()
        except (OSError, ValueError):
            pass
    return Path("D:/molgap-artifacts").resolve()


def _free_gb(path: Path) -> float:
    probe = path.resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return round(shutil.disk_usage(probe).free / (1 << 30), 3)


def _active_worktree_guards(repo_root: Path, top_dir_names: set[str]) -> set[str]:
    """Return lowercase tokens and referenced artifact dir names from active worktrees."""
    guards: set[str] = set()
    if not (repo_root / ".git").exists():  # no git, so no worktrees to guard
        return guards
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
            text=True, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL, timeout=15,
        )
    except Exception as exc:  # fail closed: no worktree list means no guards, so nothing may be deleted
        raise RuntimeError(f"cannot list git worktrees: {exc}") from exc
    wt_paths: list[tuple[Path, str]] = []
    cur_path, cur_branch = None, ""
    for line in out.splitlines() + [""]:
        if line.startswith("worktree "):
            cur_path = Path(line[9:].strip())
        elif line.startswith("branch "):
            cur_branch = line[7:].strip().removeprefix("refs/heads/")
        elif not line.strip() and cur_path is not None:
            if cur_branch not in ("molgap-desktop", "archive", "main", "master", ""):
                wt_paths.append((cur_path, cur_branch))
                guards.add(_norm_slug(cur_path.name))
                guards.add(_norm_slug(cur_branch.split("/")[-1]))
            cur_path, cur_branch = None, ""
    # Scan only .py files a worktree added or modified since it left molgap-desktop (committed, uncommitted or untracked).
    def git_lines(wt_path: Path, *args: str) -> list[str] | None:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(wt_path), *args],
                text=True, encoding="utf-8", errors="replace", stderr=subprocess.DEVNULL, timeout=10,
            )
        except Exception as exc:
            raise RuntimeError(f"git {args[0]} failed in {wt_path}: {exc}") from exc
        return [ln for ln in out.split("\0") if ln]

    def scan(wt_path: Path) -> set[str]:
        found: set[str] = set()
        if not wt_path.is_dir():
            return found
        # Exact superset of original scan: every .py differing from molgap-desktop (A/M/T) plus untracked .py.
        changed = git_lines(wt_path, "diff", "-z", "--name-only", "--no-renames", "--diff-filter=AMT", "molgap-desktop", "--", "*.py") or []
        changed += git_lines(wt_path, "ls-files", "-z", "--others", "--exclude-standard", "--", "*.py") or []
        for rel in dict.fromkeys(changed):
            if not rel.endswith(".py"):
                continue
            fp = wt_path / rel
            try:
                if fp.is_file() and fp.stat().st_size < 500_000:
                    text = fp.read_text(encoding="utf-8", errors="ignore").lower()
                    found.update(_norm_slug(d) for d in top_dir_names if len(d) >= 8 and d.lower() in text)
            except OSError:
                continue
        return found

    with ThreadPoolExecutor(max_workers=len(wt_paths) or 1) as pool:
        for found in pool.map(scan, [wt for wt, _ in wt_paths]):
            guards |= found
    return {g for g in guards if len(g) >= 5}


def _open_state_guards(repo_root: Path) -> set[str]:
    """Protect open/pending/inconclusive experiments mentioned in CURRENT_STATE.md."""
    guards: set[str] = set()
    state = repo_root / "CURRENT_STATE.md"
    if not state.is_file():
        return guards
    text = state.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        low = line.lower()
        if any(k in low for k in ("pending", "inconclusive", "stays archived", "missing", "width screen")):
            for slug in re.findall(r"[a-z0-9][a-z0-9_-]{6,}", low):
                norm = _norm_slug(slug)
                if len(norm) >= 6:
                    guards.add(norm)
    return guards


def _closed_experiment_slugs(repo_root: Path) -> set[str]:
    """Collect normalized slugs of finalized/closed trajectories from RML index."""
    idx = repo_root / "research_memory/derived/trajectory_index.json"
    if not idx.is_file():
        return set()
    try:
        rows = json.loads(idx.read_text(encoding="utf-8")).get("trajectories", [])
    except (OSError, ValueError):
        return set()
    closed: set[str] = set()
    for row in rows:
        outcome = str(row.get("outcome", "")).upper()
        rec_path = str(row.get("record_path", ""))
        if "rml_finalized" not in rec_path:
            continue
        if outcome in {"ACTIVE", "INCONCLUSIVE", ""}:
            continue
        if row.get("trajectory_id"):  # not family_id: a family also holds unresolved sibling runs
            closed.add(_norm_slug(str(row["trajectory_id"])))
        dec = row.get("decision_ref")
        if dec:
            parts = Path(str(dec)).parts
            if len(parts) >= 2 and parts[0] == "experiments":
                closed.add(_norm_slug(parts[1]))
    return {s for s in closed if len(s) >= 6}


def _slug_matches(dir_name: str, slugs: set[str]) -> bool:
    norm = _norm_slug(dir_name)
    for s in slugs:
        if norm == s or norm.startswith(s + "-"):
            return True
    return False


def _walk_entries(root):
    """Like ``os.walk(root, followlinks=False)`` minus reparse dirs, yielding (dir, [(name, lstat)]).

    scandir hands over each entry's lstat data without another syscall per file.
    """
    try:
        with os.scandir(root) as scan:
            entries = list(scan)
    except OSError:
        return
    files, dirs = [], []
    for entry in entries:
        try:
            st = entry.stat(follow_symlinks=False)
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            st, is_dir = None, False
        (dirs if is_dir else files).append((entry, st))
    yield os.fspath(root), [(entry.name, st) for entry, st in files]
    for entry, st in dirs:
        if st is None or entry.is_symlink() or (getattr(st, "st_file_attributes", 0) & REPARSE_FLAG):
            continue
        yield from _walk_entries(entry.path)


def _dir_newest_mtime(root: Path) -> float:
    try:
        newest = os.lstat(root).st_mtime
    except OSError:
        return 0.0
    for _, files in _walk_entries(root):
        newest = max([newest, *(st.st_mtime for _, st in files if st is not None)])
    return newest


def _collect_disposable_in_dir(
    root: Path,
    *,
    category_prefix: str,
    tracked: set[str] | None = None,
) -> list[tuple[str, Path, int]]:
    items: list[tuple[str, Path, int]] = []
    if not root.is_dir() or _is_reparse(root):
        return items
    for dp, files in _walk_entries(root):
        rel_parts = [p.lower() for p in Path(dp).relative_to(root).parts]
        in_ephemeral = any(_is_ephemeral_part(part) for part in rel_parts)
        in_snapshots = "snapshots" in rel_parts
        in_profiler = "profiles" in rel_parts or "profile_qualification" in rel_parts
        for fn, st in files:
            if st is None or getattr(st, "st_file_attributes", 0) & REPARSE_FLAG or stat.S_ISLNK(st.st_mode):
                continue
            p = Path(dp) / fn
            if tracked is not None and os.path.normcase(os.path.normpath(str(p))) in tracked:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            low = fn.lower()
            if _is_protected_file(low):
                continue
            if low in PROOF_NAMES:
                items.append((f"{category_prefix}_proofs", p, st.st_size))
            elif _is_ckpt(low):
                items.append((f"{category_prefix}_checkpoints", p, st.st_size))
            elif in_snapshots and low.startswith("pass_") and low.endswith(".pt"):
                items.append((f"{category_prefix}_snapshots", p, st.st_size))
            elif low.startswith("train_shard_") and low.endswith(".pt"):
                items.append((f"{category_prefix}_copied_shards", p, st.st_size))
            elif in_profiler and low == "trace.json" and st.st_size >= 20 * 1024 * 1024:
                items.append((f"{category_prefix}_profiler_traces", p, st.st_size))
            elif in_ephemeral and not low.endswith((".json", ".md", ".txt", ".csv")):
                items.append((f"{category_prefix}_ephemeral", p, st.st_size))
    return items


def _collect_host_caches() -> list[tuple[str, Path, int]]:
    items: list[tuple[str, Path, int]] = []
    # 1. Stale Codex runtime backups (.previous-*) — never touch active codex-primary-runtime.
    codex_rt = Path.home() / ".cache" / "codex-runtimes"
    if codex_rt.is_dir() and not _is_reparse(codex_rt):
        for child in codex_rt.iterdir():
            if child.is_dir() and child.name.startswith("codex-primary-runtime.previous-") and not _is_reparse(child):
                for dp, dns, fns in os.walk(child, topdown=True, followlinks=False):
                    dns[:] = [d for d in dns if not _is_reparse(Path(dp) / d)]
                    for fn in fns:
                        p = Path(dp) / fn
                        if not _is_reparse(p):
                            try:
                                st = os.lstat(p)
                                if stat.S_ISREG(st.st_mode):
                                    items.append(("host_codex_old_runtime", p, st.st_size))
                            except OSError:
                                pass
    return items


def plan_reclamation(
    repo_root: Path,
    artifact_root: Path,
    *,
    experiments: list[str] = (),
    auto_closed: bool = False,
    include_host_caches: bool = False,
    min_age_hours: float = 24.0,
) -> dict:
    top_dirs = {
        d.name for d in artifact_root.iterdir()
        if d.is_dir() and not _is_reparse(d)
    } if artifact_root.is_dir() else set()
    guards = _active_worktree_guards(repo_root, top_dirs) | _open_state_guards(repo_root)
    now = time.time()
    cutoff = now - max(0.0, min_age_hours) * 3600.0

    target_slugs: set[str] = set()
    if experiments:
        for exp in experiments:
            target_slugs.add(_norm_slug(exp))
    if auto_closed:
        target_slugs |= _closed_experiment_slugs(repo_root)

    # Remove explicitly guarded slugs when running --auto-closed.
    explicit_slugs = {_norm_slug(e) for e in experiments}
    effective_guards = guards - explicit_slugs

    candidates: dict[str, tuple[str, Path, int]] = {}
    scanned_dirs: list[str] = []
    skipped_guarded: list[str] = []

    def consider_dir(d: Path, prefix: str, enforce_age: bool) -> None:
        if not d.is_dir() or _is_reparse(d):
            return
        if _slug_matches(d.name, effective_guards):
            skipped_guarded.append(str(d))
            return
        if not _slug_matches(d.name, target_slugs):
            return
        if enforce_age and _dir_newest_mtime(d) > cutoff:
            skipped_guarded.append(f"{d} (recent)")
            return
        scanned_dirs.append(str(d))
        for cat, p, sz in _collect_disposable_in_dir(d, category_prefix=prefix):
            candidates.setdefault(str(p), (cat, p, sz))

    enforce_age = not bool(experiments)
    if artifact_root.is_dir() and target_slugs:
        for entry in sorted(artifact_root.iterdir()):
            if not entry.is_dir() or _is_reparse(entry):
                continue
            if entry.name in NEVER_TOUCH_TOP_DIRS:
                continue
            if entry.name in SCANNED_ARTIFACT_CONTAINERS:
                for sub in sorted(entry.iterdir()):
                    consider_dir(sub, entry.name, enforce_age=enforce_age)
            else:
                consider_dir(entry, "closed_exp", enforce_age=enforce_age)

    if include_host_caches:
        for cat, p, sz in _collect_host_caches():
            candidates.setdefault(str(p), (cat, p, sz))

    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for cat, _, sz in candidates.values():
        by_cat[cat][0] += 1
        by_cat[cat][1] += sz

    return {
        "candidates": list(candidates.values()),
        "summary_by_category": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(by_cat.items())},
        "planned_files": len(candidates),
        "planned_bytes": sum(sz for _, _, sz in candidates.values()),
        "scanned_dirs": scanned_dirs,
        "skipped_guarded": skipped_guarded[:32],
    }


def run_reclamation(
    repo_root: Path,
    *,
    profile: Path | None = PROFILE_DEFAULT,
    artifact_root: Path | None = None,
    experiments: list[str] = (),
    auto_closed: bool = False,
    include_host_caches: bool = False,
    min_age_hours: float | None = None,
    min_free_gb: float = 25.0,
    execute: bool = False,
    reason: str = "manual",
) -> dict:
    art_root = _resolve_artifact_root(profile, artifact_root)
    age = 0.0 if (min_age_hours is None and experiments) else (24.0 if min_age_hours is None else min_age_hours)
    plan = plan_reclamation(
        repo_root, art_root,
        experiments=list(experiments), auto_closed=auto_closed,
        include_host_caches=include_host_caches, min_age_hours=age,
    )
    free_before = _free_gb(art_root)
    tier1_report = None
    if profile is not None and profile.is_file() and artifact_root is None:
        try:
            sys.path.insert(0, str(repo_root / "src"))
            from molgap.local_storage import clean_tier1_storage
            tier1_report = clean_tier1_storage(profile, repo_root, execute=execute, reason=f"reclaim-{reason}")
        except Exception as exc:
            tier1_report = {"status": "SKIPPED", "detail": str(exc)[:200]}

    report = {
        "format": "molgap-auto-reclaim-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "DRY_RUN",
        "executed": False,
        "reason": reason,
        "artifact_root": str(art_root),
        "planned_files": plan["planned_files"],
        "planned_bytes": plan["planned_bytes"],
        "summary_by_category": plan["summary_by_category"],
        "scanned_dirs_count": len(plan["scanned_dirs"]),
        "skipped_guarded_count": len(plan["skipped_guarded"]),
        "free_gb_before": free_before,
        "free_gb_after": free_before,
        "low_disk_warning": free_before < min_free_gb,
        "tier1_status": (tier1_report or {}).get("status"),
        "receipt": None,
    }
    if not execute or plan["planned_files"] == 0:
        if execute and plan["planned_files"] == 0:
            report["status"] = "CLEAN"
            report["executed"] = True
        return report

    receipt_dir = art_root / "tier1-retirement"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    label = re.sub(r"[^a-z0-9_-]", "-", reason.lower())[:32] or "manual"
    receipt_path = receipt_dir / f"reclaim-{label}-{stamp}.json"
    receipt = {
        **report,
        "status": "PENDING",
        "receipt": str(receipt_path),
        "sample_paths": [str(p) for _, p, _ in plan["candidates"][:25]],
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")

    removed_files, removed_bytes, errors = 0, 0, []
    touched_parents: set[Path] = set()
    for _, p, sz in plan["candidates"]:
        if _is_reparse(p):
            continue
        try:
            os.chmod(p, stat.S_IWRITE)
            p.unlink()
            removed_files += 1
            removed_bytes += sz
            touched_parents.add(p.parent)
        except OSError as exc:
            errors.append({"path": str(p), "error": str(exc)})

    for parent in sorted(touched_parents, key=lambda d: len(d.parts), reverse=True):
        cur = parent
        while cur != art_root and cur.parent != cur and not _is_reparse(cur):
            try:
                if cur.is_dir() and not any(cur.iterdir()):
                    cur.rmdir()
                    cur = cur.parent
                else:
                    break
            except OSError:
                break

    free_after = _free_gb(art_root)
    report.update(
        status="REMOVED" if not errors else "PARTIAL",
        executed=True,
        removed_files=removed_files,
        removed_bytes=removed_bytes,
        error_count=len(errors),
        free_gb_after=free_after,
        low_disk_warning=free_after < min_free_gb,
        receipt=str(receipt_path),
    )
    receipt_path.write_text(json.dumps({**receipt, **report, "errors_sample": errors[:10]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=REPO_DEFAULT)
    ap.add_argument("--profile", type=Path, default=PROFILE_DEFAULT)
    ap.add_argument("--artifact-root", type=Path, default=None, help="Override artifact root (for isolated tests)")
    ap.add_argument("--experiment", action="append", default=[], help="Closed experiment dir/name to reclaim (repeatable)")
    ap.add_argument("--auto-closed", action="store_true", help="Auto-discover finalized closed experiments from RML index")
    ap.add_argument("--include-host-caches", action="store_true", help="Also prune stale Codex runtime backups on host")
    ap.add_argument("--min-age-hours", type=float, default=None, help="Skip recently modified dirs (default 24h for --auto-closed, 0h for --experiment)")
    ap.add_argument("--min-free-gb", type=float, default=25.0, help="Emit low_disk_warning when free GiB is below threshold")
    ap.add_argument("--execute", action="store_true", help="Actually delete eligible files after writing a retirement receipt")
    ap.add_argument("--fail-on-low-disk", action="store_true", help="Exit 2 if free space stays below --min-free-gb")
    ap.add_argument("--reason", default="manual")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if not args.experiment and not args.auto_closed and not args.include_host_caches:
        args.auto_closed = True

    res = run_reclamation(
        args.repo_root.resolve(),
        profile=args.profile if args.artifact_root is None else None,
        artifact_root=args.artifact_root,
        experiments=args.experiment,
        auto_closed=args.auto_closed,
        include_host_caches=args.include_host_caches,
        min_age_hours=args.min_age_hours,
        min_free_gb=args.min_free_gb,
        execute=args.execute,
        reason=args.reason,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif not args.quiet:
        gib = (res.get("removed_bytes", res["planned_bytes"]) or 0) / (1 << 30)
        print(f"[reclaim:{res['status']}] files={res.get('removed_files', res['planned_files'])} "
              f"size={gib:.2f} GiB free={res['free_gb_after']:.2f} GiB"
              + (" [LOW DISK WARNING]" if res["low_disk_warning"] else ""))
        for cat, meta in res["summary_by_category"].items():
            print(f"  - {cat}: {meta['bytes']/(1<<30):.2f} GiB ({meta['files']} files)")
        if res.get("receipt"):
            print(f"  receipt: {res['receipt']}")
    if args.fail_on_low_disk and res["low_disk_warning"]:
        return 2
    return 0 if res["status"] in {"DRY_RUN", "REMOVED", "CLEAN"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
