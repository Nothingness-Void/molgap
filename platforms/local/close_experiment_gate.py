"""Single closure gate: an experiment is not accepted until every gate passes.

Gates: (1) evidence + measured metadata, (2) finalized RML + `check --frozen`,
(3) git/branch/worktree/CURRENT_STATE, (4) Obsidian vault completeness,
(5) documentation navigation test + infra budget.
Exit 0 only if all pass; exit 1 prints each failing gate with a fix hint.

Examples:
  close_experiment_gate.py --experiment experiments/pcqm_demol_full_scale_bf16_ims_20261130 --refresh-vault
  close_experiment_gate.py --experiment experiments/<q> --verdict STOP --require-archived --branch codex/exp/<q>
  close_experiment_gate.py --experiment experiments/<q> --report-budget-only --json
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from molgap.closure_prep import is_cpu_test  # noqa: E402
VAULT = Path(os.environ.get("MOLGAP_VAULT_ROOT") or "D:/molgap-artifacts/molgap-vault")
ARTIFACTS = VAULT.parent
REQUIRED = ("batch_size", "passes", "precision", "platform", "wall_hours", "verdict")


def run(cmd, repo, env=None, timeout=600):
    done = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, errors="replace", encoding="utf-8",
                          timeout=timeout, env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})
    return done.returncode, (done.stdout + done.stderr).rstrip()


def git(repo, *args):
    return run(["git", "-C", str(repo), *args], repo)


def resolve(repo, exp):
    sys.path.insert(0, str(VAULT / "_scripts"))
    from experiment_ingest import load_experiments
    return next((r for r in load_experiments(exp.parent.parent, ARTIFACTS) if r["experiment"] == exp.name), None)


def manual_layout(exp):
    """U13: a hand-queued experiment has no train_config.json; its records are rml*/rml_finalized and rml_closure."""
    ids = []
    for path in (exp / "rml_closure/terminal.json", *sorted(exp.glob("rml*/rml_finalized/trajectory.json"), reverse=True)):
        try:
            tid = json.loads(path.read_text(encoding="utf-8")).get("trajectory_id")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(tid, str) and tid not in ids:
            ids.append(tid)
    return {"trajectory_ids": ids, "trajectory_id": ids[0], "sha": None, "checkpoint": None, "verdict": None, "manual": True} if ids else None


def gate_evidence(a, repo, exp, meta):
    miss = []
    if not (exp / "decision.md").is_file():
        miss.append("decision.md")
    if not list((exp / "evidence").glob("*.json")) and not (exp / "rml_closure").is_dir():
        miss.append("evidence/*.json")
    if meta is None:
        return miss + ["train_config.json/run_spec.json/evidence/tail_eval.json (nothing to resolve)"], "write the experiment evidence files"
    if meta.get("manual"):  # the scheduler layout keeps its numbers in evidence/ and the closure records, not train_config.json
        return miss, "write decision.md and evidence/*.json (or rml_closure/)"
    if a.verdict and meta["verdict"] and a.verdict != meta["verdict"]:
        miss.append(f"verdict mismatch: --verdict {a.verdict} vs recorded {meta['verdict']}")
    need = list(REQUIRED) + (["checkpoint_sha256"] if meta["sha"] or meta["checkpoint"] else [])
    meta = {**meta, "verdict": meta["verdict"] or a.verdict, "checkpoint_sha256": meta["sha"]}
    miss += [f"{k} is null" for k in need if meta.get(k) in (None, "")]
    hint = "fill the missing field in train_config.json, run_spec.json or terminal.json costs (never edit archived files for the verdict)"
    return miss, ("rerun with --verdict KEEP|STOP|INCONCLUSIVE: the recorded evidence has no verdict; " if "verdict is null" in miss else "") + hint


def gate_rml(a, repo, exp, meta):
    miss = []
    tid = (meta or {}).get("trajectory_id")
    rows = json.loads((repo / "research_memory/derived/trajectory_index.json").read_text(encoding="utf-8"))["trajectories"]
    wanted = (meta or {}).get("trajectory_ids") or [tid]  # a hand-queued experiment may hold several; the indexed one counts
    row = next((r for t in wanted if t for r in rows if r["trajectory_id"] == t), None)
    if row is None:
        miss.append(f"no finalized trajectory in trajectory_index.json for {tid!r} (terminal.json missing?)")
    elif not (repo / row["record_path"]).is_file() or "rml_finalized" not in row["record_path"]:
        miss.append(f"trajectory record is not a finalized rml_finalized file: {row['record_path']}")
    code, out = run([sys.executable, "platforms/local/run.py", "--module", "molgap.research_memory", "--", "check", "--frozen"], repo)
    if code:
        miss.append("research_memory check --frozen exit %d: %s" % (code, out[-300:]))
    return miss, "run accept_run.py --closure-input, then `rml terminal-pipeline`/`legacy-terminal` and `rml rebuild`"


def gate_git(a, repo, exp, meta):
    miss = []
    _, status = git(repo, "status", "--porcelain")
    dirty = [l for l in status.splitlines() if not any(l[3:].startswith(p) for p in a.allow_dirty_paths)]
    if dirty:
        miss.append(f"{len(dirty)} uncommitted path(s), first: {dirty[0]}")
    if a.require_merged or a.require_archived:
        rel = exp.relative_to(repo).as_posix()
        _, commit = git(repo, "log", "-1", "--format=%H", "--", rel)
        target, flag = (a.target_branch, a.require_merged) if a.require_merged else ("archive", a.require_archived)
        if not commit or git(repo, "merge-base", "--is-ancestor", commit, target)[0]:
            miss.append(f"commit {commit[:9] or '(none)'} of {rel} is not reachable from {target}")
        if a.require_merged and not is_cpu_test(exp):  # a route test is not project state
            state = (repo / "CURRENT_STATE.md").read_text(encoding="utf-8", errors="replace")
            keys = [exp.name, (meta or {}).get("trajectory_id") or exp.name]
            if not any(k in state for k in keys):
                miss.append(f"CURRENT_STATE.md does not mention {exp.name} or its trajectory")
        if a.branch:
            _, wts = git(repo, "worktree", "list", "--porcelain")
            if f"branch refs/heads/{a.branch}" in wts.splitlines():
                miss.append(f"a worktree still checks out {a.branch}")
    return miss, "commit, merge to molgap-desktop (KEEP) or archive (STOP), update CURRENT_STATE.md, `git worktree remove` the experiment worktree"


def gate_vault(a, repo, exp, meta):
    miss, env = [], {"MOLGAP_REPO_ROOT": str(repo), "MOLGAP_VAULT_ROOT": str(VAULT)}
    if a.refresh_vault:
        code, out = run([sys.executable, str(VAULT / "_scripts/refresh_vault.py")], repo, env, timeout=400)
        if code:
            miss.append("refresh_vault.py failed: " + out[-300:])
    cmd = [sys.executable, str(VAULT / "_scripts/validate_vault.py"), "--strict-recent"]
    for m in a.model_id:
        cmd += ["--require-model", m]
    code, out = run(cmd, repo, env)
    if code:
        miss.append("validate_vault.py: " + out[-700:])
    return miss, "rerun with --refresh-vault; fix the field list that validate_vault.py printed at its source (evidence files), never in the card"


def gate_nav(a, repo, exp, meta):
    miss = []
    code, out = run([sys.executable, "-m", "pytest", "tests/test_documentation_navigation.py", "-q"], repo)
    if code:
        miss.append("test_documentation_navigation.py failed: " + out[-300:])
    code, out = run([sys.executable, "platforms/local/infra_budget.py"], repo)
    if code and not a.report_budget_only:
        miss.append("infra_budget.py over budget: " + out.splitlines()[-1])
    elif code:
        print("budget (report only): " + out.splitlines()[-1], file=sys.stderr)
    return miss, "fix navigation docs; lower infra or get user approval for the cap (never edit INFRA_BUDGET.json yourself)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="experiments/<q> directory")
    ap.add_argument("--model-id", action="append", default=[], help="vault model card id or checkpoint sha (repeatable)")
    ap.add_argument("--verdict", choices=("KEEP", "STOP", "INCONCLUSIVE"), help="must equal the recorded verdict")
    ap.add_argument("--repo-root", default=str(REPO))
    ap.add_argument("--refresh-vault", action="store_true", help="rebuild the vault before validating")
    ap.add_argument("--require-merged", action="store_true", help="default for KEEP; KEEP: commit on molgap-desktop and CURRENT_STATE.md names it")
    ap.add_argument("--require-archived", action="store_true", help="default for STOP; STOP: commit reachable from archive")
    ap.add_argument("--branch", help="experiment branch whose worktree must be gone")
    ap.add_argument("--target-branch", default="molgap-desktop", help="branch a KEEP closure must be reachable from")
    ap.add_argument("--allow-dirty-paths", nargs="*", default=[], help="path prefixes ignored by the clean-tree check")
    ap.add_argument("--report-budget-only", action="store_true", help="report infra_budget.py but do not fail on it")
    ap.add_argument("--no-reclaim", action="store_true", help="skip automatic post-closure storage reclamation")
    ap.add_argument("--json", action="store_true", help="print the structured result only")
    a = ap.parse_args(argv)
    repo = Path(a.repo_root).resolve()
    exp = (repo / a.experiment).resolve() if not Path(a.experiment).is_absolute() else Path(a.experiment)
    meta = (resolve(repo, exp) or manual_layout(exp)) if exp.is_dir() else None
    if meta and meta["sha"] and not a.model_id:
        a.model_id = [meta["sha"]]
    verdict = (meta or {}).get("verdict") or a.verdict  # the bare command checks what the verdict requires
    if not (a.require_merged or a.require_archived):
        a.require_merged, a.require_archived = verdict == "KEEP", verdict == "STOP"
    results = []
    for name, fn in (("evidence_metadata", gate_evidence), ("rml_terminal", gate_rml), ("git_branch_worktree", gate_git),
                     ("obsidian_vault", gate_vault), ("navigation_budget", gate_nav)):
        miss, hint = fn(a, repo, exp, meta) if exp.is_dir() else (["experiment directory not found"], "pass an existing experiments/<q>")
        results.append({"gate": name, "ok": not miss, "failures": miss, "fix": None if not miss else hint})
    ok = all(r["ok"] for r in results)
    reclaim = None
    if ok and not a.no_reclaim and os.environ.get("MOLGAP_CLOSURE_RECLAIM") != "0":
        script = repo / "platforms/local/reclaim_storage.py"
        if script.is_file():
            try:
                rc, out = run([sys.executable, str(script), "--repo-root", str(repo),
                               "--experiment", exp.name, "--execute", "--reason", "closure-gate", "--json"], repo, timeout=180)
                reclaim = json.loads(out) if rc == 0 and out.strip().startswith("{") else {"status": "FAILED", "detail": out[-200:]}
            except Exception as exc:
                reclaim = {"status": "FAILED", "detail": str(exc)[:200]}
    if a.json:
        print(json.dumps({"experiment": exp.name, "ok": ok, "gates": results, "reclaim": reclaim}, ensure_ascii=False, indent=1))
    else:
        for r in results:
            print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['gate']}")
            for f in r["failures"]:
                print(f"    - {f}")
            if r["fix"]:
                print(f"    fix: {r['fix']}")
        if reclaim:
            gib = (reclaim.get("removed_bytes") or 0) / (1 << 30)
            print(f"[RECLAIM:{reclaim.get('status')}] {gib:.2f} GiB freed; free={reclaim.get('free_gb_after')} GiB")
            if reclaim.get("low_disk_warning"):
                print("[WARN] low_disk: run `platforms/local/reclaim_storage.py --auto-closed --include-host-caches --execute`")
        print("CLOSURE GATE " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
