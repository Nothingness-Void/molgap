"""Closeout helpers: read-only recheck guard and the evidence import chain. No scientific authority."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess


def _git(root, *args, check=True):
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8")
    if check and done.returncode:
        raise ValueError(f"git {' '.join(args[:2])} failed: {done.stderr.strip()}")
    return done.stdout.strip()


@contextmanager
def readonly_guard(repo_root):
    """Run a recheck, then delete the files it created under experiments/ (it never edits or removes old ones).

    The strict recheck publishes immutable qualification files before it can fail; their
    pointers must stay repo-local, so the writes are made and then undone, not redirected.
    """
    base = Path(repo_root).resolve() / "experiments"
    stat = lambda: {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in base.rglob("*") if p.is_file()}
    before, report = stat(), {"created": [], "changed_existing": []}
    try:
        yield report
    finally:
        after = stat()
        report["changed_existing"] = sorted(p.relative_to(base.parent).as_posix() for p in before if after.get(p) != before[p])
        for path in sorted(set(after) - set(before)):
            report["created"].append(path.relative_to(base.parent).as_posix())
            path.unlink()
        for directory in sorted((p for p in base.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            if not any(directory.iterdir()):
                directory.rmdir()  # only empty folders, which the run may have left


def closeout(repo_root, source: str, experiment: str, *, target: str = "molgap-desktop", execute: bool = False) -> dict:
    """Import one closed experiment's canonical evidence from `source` into the checked-out `target`.

    Takes experiments/<experiment> and the policies the source branch added, never code. With execute:
    import, terminal-rebuild (which also refreshes the vault), RML frozen check, then stage (no commit).
    """
    root = Path(repo_root).resolve()
    folder = f"experiments/{experiment}"
    if _git(root, "rev-parse", "--abbrev-ref", "HEAD") != target:
        raise ValueError(f"the checkout must be on {target}")
    paths = _git(root, "diff", "--name-only", "--diff-filter=AM", f"{target}...{source}", "--",
                 folder, "research_memory/policies").splitlines()
    blob = lambda ref, path: _git(root, "rev-parse", "--verify", "-q", f"{ref}:{path}", check=False)
    rows = [{"path": p, "status": "same" if blob(source, p) == blob("HEAD", p) else
             "new" if not blob("HEAD", p) else "differs"} for p in paths]
    receipts = [p for p in paths if p.endswith("rml_finalized/finalization.json")]
    outside = sorted({pointer for r in receipts for pointer in json.loads(_git(root, "show", f"{source}:{r}"))
                      .get("input_artifact_hashes", {}) if not pointer.startswith(("external:", folder + "/"))
                      and pointer not in paths and not blob("HEAD", pointer)})
    result = {"status": "DRY_RUN", "source": source, "target": target, "paths": rows, "blockers":
              ["no finalization receipt among the imported paths"] * (not receipts)
              + [f"bound but outside the import and absent on {target}: {p}" for p in outside]}
    if not execute or result["blockers"]:
        return result
    dirty = _git(root, "status", "--porcelain", "--", *paths)
    if dirty:
        raise ValueError("imported paths have local changes:\n" + dirty)
    _git(root, "checkout", source, "--", *paths)
    from .research_memory.compiler import frozen_differences
    from .research_memory.pipeline import recover_terminal_derived
    trajectories = [Path(r).parent.parent / "trajectory.json" for r in receipts if "qualification_revisions" not in r]
    handoffs = recover_terminal_derived(root, [p.as_posix() for p in trajectories])
    stale = frozen_differences(root)
    _git(root, "add", "--", *paths, "research_memory/derived")
    ok = all(h["pipeline_status"] == "COMPLETE" for h in handoffs) and not stale
    return {**result, "status": "IMPORTED_STAGED" if ok else "FAILED", "stale_derived": stale,
            "vault_refresh": sorted({h.get("vault_refresh", "none") for h in handoffs}),
            "pipeline": sorted({h["pipeline_status"] for h in handoffs}),
            "next": f"commit: Import {experiment} evidence from {source} ({_git(root, 'rev-parse', '--short=9', source)})"}
