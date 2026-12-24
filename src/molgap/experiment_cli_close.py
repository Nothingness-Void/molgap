"""Close and reindex a finished experiment from real repository state, and the push allowlist."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

from .common.spec import require
from .closure_prep import current_state_missing, needs_trajectory
from .experiment_cli_parser import _DEFAULT_RECEIPT
from .experiment_cli_platform import (
    _EPHEMERAL_PREFIXES, _EPHEMERAL_SUFFIXES, _VERDICT_OUTCOMES, _confined_file, _exp_rel, _is_exp_ref, _is_safe, _load_validated_spec, _rml_env, _rml_is_finalized, _run_adapter, fold_job_state)


_RECLAIM_OK = frozenset({"CLEAN", "REMOVED", "OK"})


CLOSURE_FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".pkl", ".parquet")  # weights and arrays stay on the owner branch


def _hand_queued_spec(repo: Path, exp_rel: str) -> dict | None:
    """A small experiment may hold only decision.md. A scheduler-queued one has no experiment.json: decision.md plus RML records (rml*/trajectory.json, finalized or not; rml_closure/terminal.json). A pair experiment is also this layout: pair.json, no experiment.json."""
    exp = repo / exp_rel
    if (exp / "experiment.json").exists() or not (exp / "decision.md").is_file(): return None
    ids = []
    for path in (exp / "rml_closure/terminal.json", *sorted(exp.glob("rml*/rml_finalized/trajectory.json"), reverse=True), *sorted(exp.glob("rml*/trajectory.json"), reverse=True)):
        try: tid = json.loads(path.read_text(encoding="utf-8")).get("trajectory_id")
        except (OSError, ValueError, AttributeError): continue
        if isinstance(tid, str) and tid not in ids: ids.append(tid)
    small = not ids and not (exp / "rml_closure").is_dir() and not any(exp.rglob("trajectory.json"))
    if small: return {"trajectory_id": None, "trajectory_ids": [], "arms": [], "hand_queued": True, "small": True}
    return {"trajectory_id": ids[0], "trajectory_ids": ids, "arms": [], "hand_queued": True} if ids else None


def _git(repo: Path, *args: str, input: str | None = None):
    import subprocess
    # Replace refs would make ancestry, diffs and the pushed objects disagree.
    return subprocess.run(["git", "-C", str(repo), *args], input=input, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}, check=False)


def _gitx(repo: Path, *args: str) -> str:
    proc = _git(repo, *args)
    if proc.returncode: raise RuntimeError(f"git {' '.join(args[:3])} failed: {proc.stderr.strip()[-200:]}")
    return proc.stdout


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    code = _git(repo, "merge-base", "--is-ancestor", ancestor, descendant).returncode
    if code > 1: raise RuntimeError(f"git merge-base --is-ancestor {ancestor} {descendant} failed")
    return code == 0


def _git_path(repo: Path, name: str) -> Path:
    path = Path(_gitx(repo, "rev-parse", "--git-path", name).strip())
    return path if path.is_absolute() else repo / path


def _stop(state: str, next_: str, **extra) -> tuple[dict, int]:
    return {"ok": False, "state": state, "next": next_, **extra}, 1


def _disposable(path: Path) -> bool:
    import tempfile
    resolved, temp = path.resolve(), Path(tempfile.gettempdir()).resolve()
    low = [p.lower() for p in resolved.parts]
    if any((a, b) in {("source-packages", "runtime-cache"), (".cache", "codex-runtimes")} for a, b in zip(low, low[1:])): return True
    own = resolved.parts[len(temp.parts) if resolved.is_relative_to(temp) else 1:]
    return any(p.lower().startswith(_EPHEMERAL_PREFIXES) or p.lower().endswith(_EPHEMERAL_SUFFIXES) for p in own)


def _verified_a2_allow_dirty_paths(repo_root: Path, baseline_receipt: Path) -> list[str]:
    """Receipt paths whose live file still matches the recorded digest; edited files are not excused."""
    from .research_memory.paths import file_digest
    try: data = json.loads(Path(baseline_receipt).read_text(encoding="utf-8"))
    except (OSError, ValueError): return []
    recorded, root, kept = (data.get("a2_dirty_paths") if isinstance(data, dict) else None), repo_root.resolve(), []
    for rel, meta in (recorded.items() if isinstance(recorded, dict) else ()):
        path = root / rel if isinstance(rel, str) and not Path(rel).anchor and ".." not in Path(rel).parts else None
        if (path and isinstance(meta, dict) and _is_safe(path) and path.is_file() and path.resolve().is_relative_to(root)
                and file_digest(path) == meta.get("sha256")):
            kept.append(path.resolve().relative_to(root).as_posix())
    return kept


def _raw_entries(text: str) -> list[tuple[str, str, str, str]]:
    tokens, rows = text.split("\0")[:-1], []
    require((not text or text.endswith("\x00")) and (not len(tokens) % 2), "truncated diff output")
    for meta, path in zip(tokens[::2], tokens[1::2]):
        n, fields = len(meta) - len(meta.lstrip(":")), meta.lstrip(":").split()
        require(n and len(fields) == 2 * n + 3 and path, f"unreadable diff record {meta!r}")
        rows.append((fields[-1], fields[n], fields[2 * n + 1], path))
    return rows


def validate_push_allowlist(repo_root: Path, exp_rel: str, target_branch: str, remote: str = "origin",
                            max_bytes: int | None = None, *, base_ref: str | None = None, head_ref: str = "HEAD",
                            endpoint_end: str | None = None) -> list[str]:
    """Violations in the endpoint diff and in every outgoing commit; anything unreadable fails closed."""
    base = base_ref or f"{remote}/{target_branch}"
    span, raw = f"{base}..{head_ref}", ("-z", "--raw", "--no-renames", "--no-abbrev")

    def run(*args):
        proc = _git(repo_root, *args)
        if proc.returncode:
            raise ValueError(f"cannot diff {span}: {proc.stderr.strip()}")
        return proc.stdout
    try:
        entries = _raw_entries(run("diff", *raw, base, endpoint_end or head_ref))
        for flag, extra in (("--no-merges", ("--root",)), ("--merges", ("-c",))):
            for oid in run("rev-list", flag, span).split():
                entries += _raw_entries(run("diff-tree", "-r", *extra, "--no-commit-id", *raw, oid))
    except ValueError as exc:
        return [str(exc) if str(exc).startswith("cannot diff") else f"cannot diff {span}: {exc}"]
    violations, objects = [], {}
    for status, mode, oid, path in entries:
        if path not in ("CURRENT_STATE.md", _INDEX) and not path.startswith((f"{exp_rel}/", "research_memory/")):
            violations.append(f"outside allowlist: {path}")
        if path.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES):
            violations.append(f"forbidden suffix: {path}")
        if mode == "160000":
            violations.append(f"submodule: {path}")
        elif not status.startswith("D") and oid.strip("0"):
            objects.setdefault(oid, path)
    if objects:
        proc = _git(repo_root, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)", input="".join(f"{o}\n" for o in objects))
        lines = proc.stdout.splitlines()
        if proc.returncode or len(lines) != len(objects):
            return [f"cannot diff {span}: object inspection failed"]
        for (oid, path), line in zip(objects.items(), lines):
            kind = line.split()
            limit = (32 * 1024 * 1024 if path == "research_memory/derived/replay_pool.json" else 2 * 1024 * 1024) if max_bytes is None else max_bytes
            if len(kind) != 3 or kind[0] != oid or kind[1] != "blob" or not kind[2].isdigit():
                violations.append(f"unreadable object: {path}")
            elif int(kind[2]) > limit:
                violations.append(f"over {limit} bytes: {path}")
    return list(dict.fromkeys(violations))


def _rml_inputs_blocker(args, exp_rel: str, spec: dict, verdict: str) -> str | None:
    name, loaded = exp_rel.split("/")[1], []
    for path in (args.trajectory, args.terminal):
        try: data = json.loads(path.read_text(encoding="utf-8")) if path and _is_safe(path) else None
        except (OSError, ValueError): data = None
        if not isinstance(data, dict): return "RML is not finalized: pass --trajectory and --terminal (existing JSON object files) for terminal-pipeline"
        loaded.append(data)
    traj, term = loaded
    sub = lambda d: d["decision"] if isinstance(d.get("decision"), dict) else {}
    refs = lambda d: [r for r in (d.get("decision_ref"), sub(d).get("decision_ref")) if r is not None]
    outcomes = lambda d: [o for o in (d.get("outcome"), d.get("v5_outcome"), sub(d).get("outcome")) if o is not None]
    tid = traj.get("trajectory_id")
    if not isinstance(tid, str) or not tid or term.get("trajectory_id") != tid or (spec.get("trajectory_id") and spec["trajectory_id"] != tid):
        return "--trajectory and --terminal must carry the same non-empty trajectory_id (the spec's, when it has one)"
    if not (any(_is_exp_ref(r, exp_rel) for r in refs(traj)) or traj.get("experiment_id") == name) or any(
            not _is_exp_ref(r, exp_rel) for d in loaded for r in refs(d)) or term.get("experiment_id", name) != name:
        return f"the terminal inputs do not belong to {exp_rel}"
    allowed = _VERDICT_OUTCOMES[verdict]
    if any(not isinstance(o, str) for d in loaded for o in outcomes(d)) or not any(o in allowed for o in outcomes(term)) or any(
            o != "ACTIVE" and o not in allowed for o in outcomes(traj)):
        return f"the terminal inputs declare an outcome that does not fit verdict {verdict}"
    return None


def _arms_and_weights(args, exp_rel: str, adapter: Path, spec: dict, root: Path):
    from .common.spec import DEFAULT_CONTRACT_OUTPUTS, FINAL_WEIGHT_EXTS, FINAL_WEIGHT_TOKENS
    if spec.get("hand_queued"):  # no arms or adapter: the scheduler kept the weights; a retrieved pair run says per arm whether the kernel paused
        paused = [a for a, v in _pair_status(args.retrieved_root).items() if isinstance(v, dict) and v.get("paused") and not v.get("complete")]
        return _stop("BLOCKED", "a pair arm is paused: resume it (pair.py push), retrieve again, then rerun close", arms=paused) if paused else None
    raw = spec.get("arms")
    ids = [a.get("arm_id") if isinstance(a, dict) else None for a in raw] if isinstance(raw, list) else []
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        return _stop("BLOCKED", "experiment.json arms must be a non-empty list of unique arm_id strings")
    status, code = _run_adapter(adapter, "status", root, exp_rel, ["--retrieved-root", str(args.retrieved_root)] if args.retrieved_root else [])
    if code != 0 or status.get("ok") is not True: return _stop("BLOCKED", "adapter status failed; resolve status before close", detail=status)
    reported = dict(status.get("arms") if isinstance(status.get("arms"), dict) else {})
    missing_m = lambda i: isinstance(reported.get(i), dict) and reported[i].get("state") == "UNKNOWN" and reported[i].get("marker") is None
    if args.retrieved_root and any(missing_m(i) for i in ids):
        fb, fb_code = _run_adapter(adapter, "status", root, exp_rel, [])
        if fb_code == 0 and fb.get("ok") is True and isinstance(fb.get("arms"), dict):
            for i in ids:
                if missing_m(i) and i in fb["arms"]: reported[i] = fb["arms"][i]
    states = {a: (s.get("state") if isinstance(s, dict) else s) for a, s in ((i, reported.get(i, "UNKNOWN")) for i in ids)}
    if fold_job_state(states) != "TERMINAL": return _stop("BLOCKED", "every arm must be COMPLETE or FAILED: resume or wait, then rerun close", arms=states)
    contract, unprotected, unexplained = (spec.get("contract") or {}).get("arms") or {}, [], []
    for aid in ids:
        base = args.retrieved_root or (root / exp_rel)
        out = next((d for d in (base / aid, base / "experiment" / aid) if _is_safe(d) and d.is_dir()), base if (args.retrieved_root and len(ids) == 1) else base / aid)
        declared = {**DEFAULT_CONTRACT_OUTPUTS, **(contract.get(aid, {}).get("outputs") or {})}
        folders = [out, *sorted(d for d in out.iterdir() if d.is_dir() and _is_safe(d))] if _is_safe(out) and out.is_dir() else []  # a staged arm keeps its files one folder down
        weight = next(filter(None, (_confined_file(f, declared["final_weight"]) for f in folders)), None)
        named = any(any(t in n for t in FINAL_WEIGHT_TOKENS) and n.endswith(FINAL_WEIGHT_EXTS) and "prediction" not in n and "oof" not in n
                    for f in folders for n in (p.name.lower() for p in f.iterdir() if p.is_file() and not p.is_symlink()))
        record = spec.get("cpu_test") is True and any(_confined_file(f, "completion.json") for f in folders)  # a route test's 8 weights are not worth keeping: its completion.json digest is the record
        if not folders or not record and (_disposable(weight.parent if weight else out) or not (weight if aid in contract else named)): unprotected.append(aid)
        if states[aid] == "FAILED" and not any(_confined_file(f, n) for f in folders for n in ("completion.json", declared["metrics"])): unexplained.append(aid)
    if unprotected: return _stop("BLOCKED", "retrieve the final weight (selected_model/best_model/ema) outside cleanup scopes before close: cleanup could delete the run's only weights; none was found for the arms listed (a cpu_test arm needs only its completion.json)", arms=unprotected)
    if unexplained: return _stop("BLOCKED", "FAILED arms need retrieved failure evidence (completion.json or the metrics log)", arms=unexplained)
    return None


def _close_preconditions(args, exp_rel: str, adapter: Path, spec: dict, spec_root: Path):
    blocked = _arms_and_weights(args, exp_rel, adapter, spec, spec_root)
    if blocked and "retrieve the final weight" in blocked[0]["next"] and _rml_is_finalized(args.repo_root, exp_rel, spec, args.verdict):
        blocked[0]["next"] = f"RML already finalized this experiment (not an open run); weights are absent here. Do not retrieve again; check the rest with close_experiment_gate.py --experiment {exp_rel} --verdict {args.verdict} --no-reclaim"
    if blocked: return blocked
    if spec.get("small") and not (args.trajectory or args.terminal) and needs_trajectory(spec_root / exp_rel):
        return _stop("BLOCKED", "a full-scale run or recommended-model change needs its trajectory.json before close")
    name = exp_rel.split("/")[1]
    state_root = spec_root if (spec_root / "CURRENT_STATE.md").is_file() else args.repo_root
    if args.verdict == "KEEP" and current_state_missing(state_root, spec_root / exp_rel, (name, spec.get("trajectory_id"))):
        return _stop("BLOCKED", f"CURRENT_STATE.md must mention {name} or its trajectory id (a small run is exempt once a JSON file in the experiment states its train_rows)")
    blocker = None if _rml_is_finalized(args.repo_root, exp_rel, spec, args.verdict) else _rml_inputs_blocker(args, exp_rel, spec, args.verdict)
    return _stop("BLOCKED", blocker) if blocker else None


def _branch_worktree(repo: Path, branch: str | None) -> str | None:
    for block in _gitx(repo, "worktree", "list", "--porcelain", "-z").split("\0\0"):
        lines = [l for l in block.split("\0") if l]
        if branch and lines and f"branch refs/heads/{branch}" in lines:
            if Path(lines[0][len("worktree "):]).resolve() == repo.resolve(): raise RuntimeError("--branch is checked out in --repo-root itself")
            return lines[0][len("worktree "):]
    return None


def _status_entries(repo: Path, *paths: str) -> list[tuple[str, str]]:
    tokens, i, out = _gitx(repo, "status", "--porcelain", "-z", "--untracked-files=all", *(("--", *paths) if paths else ())).split("\0"), 0, []
    while i < len(tokens) and tokens[i]:
        xy, path = tokens[i][:2], tokens[i][3:]
        out.append((xy, path))
        if "R" in xy or "C" in xy: out.append((xy, tokens[i + 1]))
        i += 2 if "R" in xy or "C" in xy else 1
    return out


def _repo_guards_blocker(repo: Path, exp_rel: str, branch: str | None, allow_derived: bool):
    allowed = (f"{exp_rel}/", "research_memory/derived/") if allow_derived else (f"{exp_rel}/",)
    unrelated = [p for p in _gitx(repo, "diff", "--cached", "-z", "--name-only", "--no-renames").split("\0") if p and p not in ("CURRENT_STATE.md", _INDEX) and not p.startswith(allowed)]
    if unrelated: return _stop("BLOCKED", "unstage unrelated files before running close", staged=unrelated)
    rml_dirty = [p for _, p in _status_entries(repo, "research_memory") if not (allow_derived and p.startswith("research_memory/derived/"))]
    if rml_dirty: return _stop("BLOCKED", "clear unrelated uncommitted research_memory changes before running close", files=rml_dirty)
    wt = _branch_worktree(repo, branch)
    leftovers = [l for l in _gitx(Path(wt), "status", "--ignored", "--porcelain", "-z").split("\0") if l] if wt else []
    return _stop("BLOCKED", "inspect and clear files in worktree before retrying close", worktree=wt, files=leftovers) if leftovers else None


def _close_git_state(repo: Path, exp_rel: str, target: str, branch: str | None) -> dict:
    commit = _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()
    state = {"dirty": [p for _, p in _status_entries(repo, exp_rel, "research_memory/derived", "CURRENT_STATE.md", _INDEX)],
             "unmerged": bool(commit and not _is_ancestor(repo, commit, target)) or bool(branch and not _is_ancestor(repo, branch, target)),
             "worktree": _branch_worktree(repo, branch)}
    return {**state, "done": not any(state.values())}


def _quote(value) -> str:
    import shlex
    text = str(value)
    return shlex.quote(text) if sys.platform != "win32" else text if re.fullmatch(r"[A-Za-z0-9_@%+=:,./\\-]+", text) else "'" + text.replace("'", "''") + "'"


# W6: one command lists every experiment folder in experiments/README.md, so nobody edits the index by hand.
HEADING = "## Additional experiment records"


ENTRY_FILES = ("decision.md", "README.md", "protocol.md")


def _missing_index_entries(repo: Path) -> dict[str, str]:
    """Experiment folder -> entry file, for each folder the index does not name; folders with no entry file are skipped."""
    if not (repo / _INDEX).is_file(): return {}
    index = (repo / _INDEX).read_text(encoding="utf-8")
    found = {}
    for folder in sorted((repo / "experiments").iterdir()):
        entry = next((n for n in ENTRY_FILES if (folder / n).is_file()), None)
        if folder.is_dir() and not folder.name.startswith("_") and entry and not re.search(rf"(?<![\w/.-]){re.escape(folder.name)}/", index):
            found[folder.name] = entry
    return found


def _reindex(repo: Path, write: bool) -> list[str]:
    """Add the missing folders to the sorted bullet list under HEADING; return what was (or would be) added."""
    missing = _missing_index_entries(repo)
    if missing and write:
        path = repo / "experiments/README.md"
        lines = path.read_text(encoding="utf-8").split("\n")
        start = next(i for i, line in enumerate(lines) if line.strip() == HEADING) + 1
        while lines[start].strip() == "":
            start += 1
        end = start
        while end < len(lines) and lines[end].startswith("- ["):
            end += 1
        added = [f"- [{name}]({name}/{entry})" for name, entry in missing.items()]
        lines[start:end] = sorted({*lines[start:end], *added}, key=lambda line: line.split("](")[0])
        path.write_text("\n".join(lines), encoding="utf-8", newline="")
    return sorted(missing)


_INDEX = "experiments/README.md"  # the close commit may touch this one file beside the experiment, RML and state


def _decision_drift(repo: Path, exp_rel: str) -> list[str]:
    """W5: inputs a published record hashed (decision.md, protocol, closure) that changed since, or a missing preregistered record. LF/CRLF-safe."""
    from .research_memory.paths import verify_bound_artifact
    drift = []
    for fin in sorted((repo / exp_rel).glob("**/rml_finalized/finalization.json")):
        try: rec = json.loads(fin.read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        for rel, digest in sorted((rec.get("input_artifact_hashes") or {}).items()):
            try: verify_bound_artifact(repo, rel, digest)
            except ValueError: drift.append(rel)
        if rec.get("prospective_ref") and not (repo / rec["prospective_ref"]).is_file(): drift.append(rec["prospective_ref"])
    return sorted(set(drift))


def _path_references(repo: Path, victim: Path | None, exp_rel: str) -> list[str]:
    """U10: scripts and configs in every checkout (also untracked) that spell the absolute path of the worktree about to be removed."""
    if victim is None: return []
    spell = str(victim.resolve())
    needles = {spell, spell.replace("\\", "/"), spell.replace("\\", "\\\\")}
    skip = (f":(exclude){exp_rel}", ":(exclude)research_memory", ":(exclude,glob)**/evidence/**", ":(exclude,glob)**/rml*/**")
    found = []
    for line in _gitx(repo, "worktree", "list", "--porcelain").splitlines():
        if not line.startswith("worktree ") or Path(line[9:]).resolve() == victim.resolve(): continue
        out = _git(Path(line[9:]), "grep", "-l", "-I", "-F", "-i", "--untracked", *[x for n in sorted(needles) for x in ("-e", n)], "--", *skip)
        found += [f"{line[9:]}: {name}" for name in out.stdout.splitlines()]
    return found


def _worktree_in_use(victim: Path) -> list[str]:
    """Queued or running local jobs, and live processes, that start from the worktree about to be removed."""
    spell = str(victim.resolve()).replace("\\", "/").lower()
    def names(parts): return any(spell + "/" in str(p).replace("\\", "/").lower() + "/" for p in parts)
    found = []
    for file in Path(os.environ.get("MOLGAP_SCHED_DIR", "D:/molgap-artifacts/sched")).glob("jobs/*.json"):
        try: job = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if job.get("state") in ("QUEUED", "RUNNING") and names([job.get("cwd"), *(job.get("cmd") or [])]): found.append(f"job {file.stem}")
    try: import psutil
    except ImportError: return found
    mine = {os.getpid(), *(p.pid for p in psutil.Process().parents())}  # close itself may be launched with paths inside it
    return found + [f"process {p.pid}" for p in psutil.process_iter(["cmdline"]) if p.pid not in mine and names(p.info["cmdline"] or [])]


def _pair_status(run: Path | None) -> dict:
    try: return json.loads((run / "status.json").read_text(encoding="utf-8")).get("status") or {}
    except (OSError, ValueError, AttributeError, TypeError): return {}


def _pair_run_folder(base: Path | None) -> Path | None:
    """U4: `pair.py retrieve --destination D` keeps <run>/status.json (per-arm verdicts) beside <run>/<arm>/; accept D or the run folder."""
    def verdict(path):
        try: return isinstance(json.loads(path.read_text(encoding="utf-8")).get("status"), dict)
        except (OSError, ValueError, AttributeError): return False
    hits = [p.parent for p in sorted(base.glob("*/status.json")) if verdict(p)] if base and base.is_dir() and not verdict(base / "status.json") else []
    return hits[0] if len(hits) == 1 else base


def _cmd_close(args) -> tuple[dict, int]:
    locks: list[Path] = []
    args.retrieved_root = _pair_run_folder(args.retrieved_root)
    try:
        if args.execute:
            lock = _git_path(args.repo_root, "molgap_close.lock")
            try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); locks.append(lock)
            except FileExistsError: return _stop("BLOCKED", "another close is already running (or left molgap_close.lock inside the git dir)")
        return _close_run(args, locks)
    except (RuntimeError, ValueError) as exc:
        return _stop("BLOCKED", "git, adapter, spec or RML inspection failed; fix the repository state and rerun close", detail=str(exc))
    finally:
        for lock in reversed(locks): lock.unlink(missing_ok=True)


def _in_git_op(repo: Path) -> bool:
    names = ("MERGE_HEAD", "REBASE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG", "rebase-merge", "rebase-apply", "sequencer")
    paths = _gitx(repo, "rev-parse", *[x for n in names for x in ("--git-path", n)]).splitlines()  # one process, not eight
    return any((repo / p).exists() for p in paths) or bool(_gitx(repo, "ls-files", "-u").strip())


def _close_run(args, locks: list[Path] | None = None) -> tuple[dict, int]:
    import subprocess
    repo, verdict, locks = args.repo_root, args.verdict, ([] if locks is None else locks)
    home = getattr(args, "target_branch", "molgap-desktop")
    target = home if verdict == "KEEP" else "archive"
    if (verdict == "INCONCLUSIVE" and args.route != "archive") or (verdict == "KEEP" and args.route):
        return _stop("BLOCKED", "INCONCLUSIVE closes only with an explicit --route archive; KEEP takes no --route")
    if _in_git_op(repo):
        return _stop("BLOCKED", "finish or abort the in-progress git operation before running close")
    slim_arch = target == "archive" and _git(repo, "cat-file", "-e", "archive:ARCHIVE_INDEX.md").returncode == 0 and _git(repo, "cat-file", "-e", "archive:research_memory/derived/trajectory_index.json").returncode != 0
    work_branch = home if slim_arch else target
    if _gitx(repo, "branch", "--show-current").strip() != work_branch:
        return _stop("BLOCKED", f"git switch {work_branch} in --repo-root, then rerun close")
    arch_wt = None
    if slim_arch and (args.push or not args.execute):  # registering alone does not touch archive
        aw = _branch_worktree(repo, "archive")
        if not aw or not Path(aw).is_dir(): return _stop("BLOCKED", "checkout archive in a separate worktree before closing STOP/INCONCLUSIVE")
        arch_wt = Path(aw)
        if args.execute:
            alock = _git_path(arch_wt, "molgap_close.lock")
            try: os.close(os.open(alock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); locks.append(alock)
            except FileExistsError: return _stop("BLOCKED", "another close is already running in the archive worktree")
        if _in_git_op(arch_wt) or _status_entries(arch_wt): return _stop("BLOCKED", "clean the archive worktree before running close", worktree=aw)
    exp_rel, spec_root, branch = _exp_rel(args.experiment), repo, args.branch
    if branch:
        if branch == target or branch == work_branch or _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").returncode:
            return _stop("BLOCKED", f"--branch must be an existing branch other than {target}")
        if all(_git(repo, "cat-file", "-e", f"{branch}:{exp_rel}/{n}").returncode for n in ("experiment.json", "decision.md")):
            return _stop("BLOCKED", f"branch {branch} does not hold {exp_rel}/experiment.json")
        if not _is_ancestor(repo, branch, target):
            if not _gitx(repo, "diff", "--name-only", f"{target}...{branch}", "--", exp_rel).strip():
                return _stop("BLOCKED", f"branch {branch} changes nothing under {exp_rel}")
            wt = _branch_worktree(repo, branch)
            if wt: spec_root = Path(wt)
            elif not (repo / exp_rel / "experiment.json").is_file() or _git(repo, "diff", "--quiet", target, branch, "--", f"{exp_rel}/experiment.json").returncode:
                return _stop("BLOCKED", f"checkout {branch} in a worktree (or update {target}) so close can validate the branch spec")
    if slim_arch and not (repo / exp_rel / "experiment.json").is_file() and not _hand_queued_spec(repo, exp_rel):
        return _stop("BLOCKED", f"import {exp_rel} into {home} first (import-closure --apply) before closing STOP/INCONCLUSIVE")
    spec = _hand_queued_spec(spec_root, exp_rel)
    if spec: adapter = None
    else:
        _, exp_rel, adapter = _load_validated_spec(spec_root, args.experiment)
        spec = json.loads((spec_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    if args.trajectory or args.terminal: spec.pop("small", None)  # terminal inputs were given: publish them
    blocked = _close_preconditions(args, exp_rel, adapter, spec, spec_root)
    rml_done = False if blocked else _rml_is_finalized(repo, exp_rel, spec, verdict)
    allow_derived = rml_done and any("rml_finalized" in Path(p).parts for _, p in _status_entries(repo, exp_rel))
    blocked = blocked or _repo_guards_blocker(repo, exp_rel, branch, allow_derived)
    if blocked: return blocked
    refs, drift = _path_references(repo, Path(wt) if (wt := _branch_worktree(repo, branch)) else None, exp_rel), _decision_drift(repo, exp_rel) if rml_done else []
    if refs: return _stop("BLOCKED", "another checkout still names this worktree by absolute path (U10); repoint those files before close removes it", referenced_by=refs)
    if drift: return _stop("BLOCKED", "decision or input files changed after RML published their hashes (W5); restore them, or republish with rml terminal-pipeline, then rerun close", changed=drift)
    head, allow, marker_path = _gitx(repo, "rev-parse", "--verify", "HEAD").strip(), _verified_a2_allow_dirty_paths(repo, args.baseline_receipt), _git_path(repo, "molgap_close_gate.json")
    opts = (("--experiment", exp_rel), ("--verdict", verdict), ("--route", args.route), ("--branch", branch), ("--retrieved-root", args.retrieved_root),
            ("--trajectory", args.trajectory), ("--terminal", args.terminal), ("--remote", None if args.remote == "origin" else args.remote), ("--target-branch", None if home == "molgap-desktop" else home),
            ("--baseline-receipt", None if args.baseline_receipt == _DEFAULT_RECEIPT else args.baseline_receipt), ("--repo-root", None if repo == Path.cwd() else repo))
    argv = ["close", *[str(x) for flag, value in opts if value for x in (flag, value)], "--execute", *(["--push"] if args.push else [])]
    again = {"next": " ".join(_quote(x) for x in argv), "next_argv": argv}
    try: store = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError): store = {}
    store = store if isinstance(store, dict) else {}
    git_state, marker = _close_git_state(repo, exp_rel, target, branch), store.get(exp_rel) if isinstance(store.get(exp_rel), dict) else {}
    clean = all(xy[0] in " ?" and p in set(allow) for xy, p in _status_entries(repo))
    cached = rml_done and git_state["done"] and clean and marker.get("commit") == head and marker.get("verdict") == verdict and marker.get("reclaim_ok") is True
    def push_violations(head, ahead, arch_ahead) -> list[str]:
        violations = [] if ahead == "0" else validate_push_allowlist(repo, exp_rel, work_branch, args.remote, head_ref=head)
        if arch_wt:
            if arch_ahead != "0": violations += validate_push_allowlist(repo, exp_rel, "archive", args.remote, head_ref="archive")
            for ref in [r for r in (branch, _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()) if r and not _is_ancestor(repo, r, "archive")]:
                violations += [f"forbidden suffix: {p}" for p in _gitx(repo, "ls-tree", "-r", "--name-only", "-z", ref, "--", exp_rel).split("\0") if p and p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES)]
            violations += [f"forbidden suffix: {p}" for p in git_state["dirty"] if p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES)]
        elif branch and not _is_ancestor(repo, branch, target):
            preview = _git(repo, "merge-tree", "--write-tree", head, branch)
            violations += (validate_push_allowlist(repo, exp_rel, target, args.remote, base_ref=head, head_ref=branch, endpoint_end=preview.stdout.splitlines()[0].strip())
                           if preview.returncode == 0 and preview.stdout.splitlines() else
                           [f"merge conflict with {branch}" if preview.returncode == 1 else f"cannot preview merge {head}..{branch}"])
            touched = {p for p in _gitx(repo, "diff", "--name-only", "-z", f"{head}...{branch}").split("\0") if p}
            violations += [f"uncommitted path overlaps {branch}: {p}" for p in git_state["dirty"] if p in touched]
        return list(dict.fromkeys(violations))

    if not args.execute:
        ahead = _git(repo, "rev-list", "--count", f"{args.remote}/{work_branch}..{head}").stdout.strip()
        arch_ahead = _git(repo, "rev-list", "--count", f"{args.remote}/archive..archive").stdout.strip() if arch_wt else "0"
        waiting = [n for n, done in (("rml_terminal", rml_done), ("git", git_state["done"]), ("gate", cached), ("push", rml_done and git_state["done"] and ahead == "0" and arch_ahead == "0")) if not done]
        violations = push_violations(head, ahead, arch_ahead)
        shown = violations if len(violations) <= 50 else [*violations[:50], f"... (+{len(violations) - 50} more)"]
        steps = {"retrieved": True, "published": rml_done, "frozen": rml_done, "refreshed": exp_rel.split("/")[1] not in _missing_index_entries(repo), "merged": git_state["done"], "cleaned": cached}  # fixed order, each from real state
        return {"ok": not violations, "state": "DRY_RUN", "verdict": verdict, "target_branch": target, "pending": waiting, "steps": steps, "violations": shown, **again}, 1 if violations else 0
    skipped, ran = [], []
    if rml_done: skipped.append("rml_terminal")
    else:
        env = _rml_env(repo, **({"MOLGAP_CLOSURE_CLEAN_TIER1": "0"} if verdict == "INCONCLUSIVE" else {}))
        proc = subprocess.run([sys.executable, "-m", "molgap.research_memory", "--repo-root", str(repo), "terminal-pipeline", "--trajectory", str(args.trajectory), "--terminal", str(args.terminal)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False)
        if proc.returncode or not _rml_is_finalized(repo, exp_rel, spec, verdict):
            return _stop("RML_FAILED", "fix the terminal-pipeline error, then rerun close", detail=(proc.stdout + proc.stderr)[-400:])
        ran.append("rml_terminal")
        drift = _decision_drift(repo, exp_rel)
        if drift: return _stop("BLOCKED", "decision or input files differ from the hashes RML just published (W5); fix them and rerun close", changed=drift)
    vault, unindexed = None, (repo / exp_rel).is_dir() and exp_rel.split("/")[1] in _missing_index_entries(repo)
    if "rml_terminal" in ran or unindexed:  # step 4: index and vault, from the primary checkout (U12), before the merge
        from .research_memory.pipeline import refresh_vault
        _reindex(repo, True) if unindexed else None
        vault = refresh_vault(repo)  # never raises; its status is reported
        ran.append("refresh"); git_state = _close_git_state(repo, exp_rel, target, branch)
    if git_state["done"]: skipped.append("git")
    else:
        blocked = _repo_guards_blocker(repo, exp_rel, branch, allow_derived or ("rml_terminal" in ran))
        if blocked: return blocked
        wt = git_state["worktree"]
        if git_state["dirty"]:
            scope = (exp_rel, "research_memory/derived", "CURRENT_STATE.md", _INDEX)
            paths = [p for p in scope if (repo / p).exists() or any(d == p or d.startswith(p + "/") for d in git_state["dirty"])]
            for step in (("add", "--", *paths), ("commit", "-m", f"Close {exp_rel} ({verdict})", "--", *paths)):
                done = _git(repo, *step)
                if done.returncode: return _stop("BLOCKED", "commit the closure files by hand, then rerun close", detail=(done.stdout + done.stderr)[-400:])
    if not args.push:  # registered: merge/archive and push wait for the separate, explicit --push
        more = [*argv, "--push"]
        return {"ok": True, "state": "REGISTERED", "verdict": verdict, "target_branch": target, "steps_skipped": skipped, "steps_run": ran, "vault": vault,
                "next": " ".join(_quote(x) for x in more), "next_argv": more, "next_needs_user_yes": "--push merges or archives and pushes"}, 0
    if not git_state["done"]:
        wt = git_state["worktree"]
        now, git_state = _gitx(repo, "rev-parse", "--verify", "HEAD").strip(), _close_git_state(repo, exp_rel, target, branch)  # after the commit above
        early = push_violations(now, _git(repo, "rev-list", "--count", f"{args.remote}/{work_branch}..{now}").stdout.strip(),
                                _git(repo, "rev-list", "--count", f"{args.remote}/archive..archive").stdout.strip() if arch_wt else "0")
        early = [v for v in early if not v.startswith(("merge conflict with", "cannot preview merge"))]  # the merge below reports those itself
        if early: return _stop("PUSH_BLOCKED", "nothing was merged or removed; out-of-allowlist changes require explicit PUSH_OK", violations=early[:50])
        if wt and (busy := _worktree_in_use(Path(wt))):
            return _stop("BLOCKED", "a queued or running job still uses this worktree; let it finish before close removes it", used_by=busy)
        if slim_arch:
            for ref in [r for r in (branch, _gitx(repo, "log", "-1", "--format=%H", "--", exp_rel).strip()) if r]:
                if _is_ancestor(repo, ref, "archive"): continue
                if _in_git_op(arch_wt) or _status_entries(arch_wt): return _stop("BLOCKED", "archive worktree changed unexpectedly; clean it before retrying close")
                if any(p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES) for p in _gitx(arch_wt, "ls-tree", "-r", "--name-only", "-z", ref, "--", exp_rel).split("\0") if p):
                    return _stop("BLOCKED", f"forbidden weight/array suffix under {exp_rel} on {ref}")
                if _git(arch_wt, "merge", "--no-commit", "-s", "ours", ref).returncode or not _git_path(arch_wt, "MERGE_HEAD").exists():
                    if _git_path(arch_wt, "MERGE_HEAD").exists(): _git(arch_wt, "merge", "--abort")
                    return _stop("BLOCKED", f"archive merge failed for {ref}; inspect archive worktree")
                if _git(arch_wt, "cat-file", "-e", f"{ref}:{exp_rel}").returncode == 0 and _git(arch_wt, "checkout", ref, "--", exp_rel).returncode:
                    _git(arch_wt, "merge", "--abort"); return _stop("BLOCKED", f"archive checkout failed for {exp_rel}")
                if _git(arch_wt, "commit", "--no-edit", "-m", f"archive: record {exp_rel} ({verdict})").returncode:
                    _git(arch_wt, "merge", "--abort"); return _stop("BLOCKED", "archive commit failed; inspect archive worktree")
        elif branch and not _is_ancestor(repo, branch, target) and _git(repo, "merge", "--no-edit", branch).returncode:
            if not _git_path(repo, "MERGE_HEAD").exists(): return _stop("BLOCKED", "git merge failed without starting a merge; inspect the repository")
            _git(repo, "merge", "--abort")
            return _stop("MERGE_CONFLICT", "resolve merge conflict manually")
        if wt:
            removed = _git(repo, "worktree", "remove", wt)
            if removed.returncode: return _stop("BLOCKED", "git worktree remove failed; inspect the worktree", detail=removed.stderr.strip())
        if not _close_git_state(repo, exp_rel, target, branch)["done"]:
            return _stop("BLOCKED", "git state is still not closed after the commit and merge step; inspect it and rerun close")
        ran.append("git"); head = _gitx(repo, "rev-parse", "--verify", "HEAD").strip()
    spec = _hand_queued_spec(repo, exp_rel)
    if spec: adapter = None
    else:
        _, _, adapter = _load_validated_spec(repo, args.experiment)
        spec = json.loads((repo / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    if verdict == "KEEP" and current_state_missing(repo, repo / exp_rel, (exp_rel.split("/")[1], spec.get("trajectory_id"))):
        return _stop("BLOCKED", f"CURRENT_STATE.md on {target} must mention {exp_rel.split('/')[1]} or its trajectory id (a small run is exempt once a JSON file in the experiment states its train_rows)")
    blocked = _arms_and_weights(args, exp_rel, adapter, spec, repo)
    if blocked: return blocked
    reclaim, low = None, {}
    if cached:
        skipped.append("gate"); low = {"low_disk_warning": True} if marker.get("low_disk_warning") else {}
    else:
        gate_py = repo / "platforms/local/close_experiment_gate.py"
        if not gate_py.is_file() and (repo / ".git").exists(): gate_py = Path(__file__).resolve().parents[2] / "platforms/local/close_experiment_gate.py"
        gate = subprocess.run([sys.executable, str(gate_py), "--experiment", exp_rel, "--verdict", verdict,
                               "--require-merged" if verdict == "KEEP" else "--require-archived", *(["--branch", branch] if branch else []), "--target-branch", home,
                               *(["--no-reclaim"] if verdict == "INCONCLUSIVE" else []), *(["--allow-dirty-paths", *allow] if allow else []),
                               "--repo-root", str(repo), "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        try: data = json.loads(gate.stdout)
        except ValueError: data = None
        passed, reclaim = isinstance(data, dict) and data.get("ok") is True, data.get("reclaim") if isinstance(data, dict) else None
        low = {"low_disk_warning": True} if isinstance(reclaim, dict) and reclaim.get("low_disk_warning") else {}
        reclaim_ok = isinstance(reclaim, dict) and str(reclaim.get("status", "")).upper() in _RECLAIM_OK
        expected = (repo / "platforms/local/reclaim_storage.py").is_file() and os.environ.get("MOLGAP_CLOSURE_RECLAIM") != "0"
        unreclaimed = verdict == "INCONCLUSIVE" or spec.get("small")  # their checkpoints may still be needed
        if passed and ((reclaim is not None) if unreclaimed else (not reclaim_ok if reclaim is not None else expected)):
            return _stop("CLOSED_RECLAIM_FAILED", "platforms/local/reclaim_storage.py --auto-closed --include-host-caches --execute", reclaim=reclaim, steps_run=[*ran, "gate"], steps_skipped=skipped, **low)
        if gate.returncode or not passed:
            return _stop("GATE_FAILED", "fix failing closure gates and rerun close", reclaim=reclaim, gates=data.get("gates") if isinstance(data, dict) else gate.stderr[-400:], **low)
        if reclaim_ok or (unreclaimed and reclaim is None):
            store[exp_rel] = {"commit": head, "verdict": verdict, "reclaim_ok": True, "low_disk_warning": bool(low)}
            marker_path.write_text(json.dumps(store), encoding="utf-8")
        ran.append("gate")
    push_urls = _git(repo, "remote", "get-url", "--push", "--all", args.remote)
    urls = [u.strip() for u in push_urls.stdout.splitlines() if u.strip()]
    if push_urls.returncode or len(urls) != 1 or _git(repo, "ls-remote", "--get-url", urls[0]).stdout.strip() != urls[0]:
        return _stop("PUSH_BLOCKED", f"{args.remote} must resolve to one unrewritten push URL", steps_skipped=skipped, steps_run=ran, **low)
    pending = lambda: _stop("PUSH_PENDING", again["next"], next_argv=argv, steps_skipped=skipped, steps_run=ran, **low)
    plan, targets = [], [(work_branch, head), *(([( "archive", _gitx(arch_wt, "rev-parse", "--verify", "HEAD").strip())] if arch_wt else []))]
    for br, tip in targets:
        listed = _git(repo, "ls-remote", "--heads", urls[0], f"refs/heads/{br}")
        if listed.returncode: return pending()
        rsha = listed.stdout.split()[0] if listed.stdout.strip() else ""
        if not rsha: return _stop("PUSH_BLOCKED", f"remote branch {br} does not exist on {args.remote}", steps_skipped=skipped, steps_run=ran, **low)
        if rsha != tip:
            if _git(repo, "cat-file", "-e", f"{rsha}^{{commit}}").returncode or not _is_ancestor(repo, rsha, tip): return pending()
            violations = validate_push_allowlist(repo, exp_rel, br, args.remote, base_ref=rsha, head_ref=tip)
            if violations: return _stop("PUSH_BLOCKED", "out-of-allowlist changes require explicit PUSH_OK", violations=(violations if len(violations) <= 50 else [*violations[:50], f"... (+{len(violations) - 50} more)"]), **low)
            plan.append((br, tip, rsha))
    if not plan: skipped.append("push")
    else:
        leases = [f"--force-with-lease=refs/heads/{br}:{rsha}" for br, _, rsha in plan]
        specs = [f"{tip}:refs/heads/{br}" for br, tip, _ in plan]
        atomic = ["--atomic"] if len(plan) > 1 else []
        if _git(repo, "-c", "push.followTags=false", "push", "--no-follow-tags", *atomic, *leases, args.remote, *specs).returncode:
            return pending()
        ran.append("push")
    return {"ok": True, "state": "CLOSED", "verdict": verdict, "target_branch": target, "steps_skipped": skipped, "steps_run": ran, "reclaim": reclaim, "vault": vault, "next": "", **low}, 0


def _cmd_import_closure(args) -> tuple[dict, int]:
    import re, subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(args.repo_root), *a], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout.split(chr(10))
    scope = ("--", "experiments/" + args.experiment, "research_memory/policies", "audit_closure/decision.md")  # last: old root pointer
    changed = lambda *dots: {p for p in git("diff", "--name-only", "--diff-filter=ACMR", *dots, *scope) if p}
    # Changed on the source branch and still different here.
    paths = sorted(p for p in changed(f"HEAD...{args.source_branch}") & changed("HEAD", args.source_branch) if not p.lower().endswith(CLOSURE_FORBIDDEN_SUFFIXES))
    # Policies: only this experiment's own (its files name the policy id); never the whole directory.
    own = lambda p: not p.startswith("research_memory/policies/") or subprocess.run(["git", "-C", str(args.repo_root), "grep", "-qF",
        re.sub(r"\.\d+\.json$", "", p.rsplit("/", 1)[1]), args.source_branch, "--", "experiments/" + args.experiment]).returncode == 0
    paths = [p for p in paths if own(p)]
    base = git("merge-base", "HEAD", args.source_branch)[0]
    both = sorted(set(paths) & changed(base, "HEAD"))  # also edited here since the fork: never overwritten
    allow, path_set = set(_verified_a2_allow_dirty_paths(args.repo_root, args.baseline_receipt)), set(paths)
    dirty = [f"{xy} {p}" for xy, p in _status_entries(args.repo_root) if not (xy[0] in " ?" and p in allow and p not in path_set)]
    result = {"parent": git("branch", "--show-current")[0], "source": args.source_branch, "paths": paths, "applied": args.apply,
              "checks": {"worktree_clean": not dirty, "dirty": dirty, "changed_on_both_sides": both}}
    if args.apply and (dirty or both): result.update(applied=False, status="BLOCKED"); return result, 1
    if args.apply and paths:
        from .research_memory.compiler import frozen_differences
        from .research_memory.pipeline import recover_terminal_derived
        git("checkout", args.source_branch, "--", *paths)
        arms = sorted({p.split("/rml_finalized/")[0] for p in paths if "/rml_finalized/" in p})
        result["rebuild"] = [(r["pipeline_status"], r.get("vault_refresh")) for r in recover_terminal_derived(args.repo_root, arms)]
        result["frozen_differences"] = frozen_differences(args.repo_root)
    return result, 1 if result.get("frozen_differences") or any(s != "COMPLETE" for s, _ in result.get("rebuild", [])) else 0


def _cmd_reindex(args) -> tuple[dict, int]:
    added = _reindex(args.repo_root, args.execute)
    if args.rml and args.execute:
        from .research_memory.compiler import rebuild_research_memory
        from .research_memory.pipeline import refresh_vault
        rebuild_research_memory(args.repo_root)
        return {"ok": True, "state": "REINDEXED", "added": added, "vault": refresh_vault(args.repo_root), "next": ""}, 0
    return {"ok": True, "state": "REINDEXED" if args.execute else "DRY_RUN", "added": added, "next": "" if args.execute or not added else "rerun with --execute"}, 0
