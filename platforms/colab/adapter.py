"""Thin Colab platform adapter implementing the subprocess JSON contract.

Dry-run and local status run in the caller's Python with no network. Remote verbs re-exec this file
(hidden ``_bridge`` verb) under the colab-monitor plugin's own Python, which owns the Colab client.
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shlex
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
ACCELERATORS = ("CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1")
PLUGIN_SERVER = Path(__file__).resolve().parents[2] / ".agents/plugins/colab-monitor/server"
FAIL_MARKERS = ("FAILED.json", "failure.json")
PAUSE_MARKERS = ("PAUSED.json", "pause_receipt.json")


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


def _fold(arms: dict[str, dict]) -> str:
    states = [v["state"] for v in arms.values()]
    if not states or "UNKNOWN" in states:
        return "UNKNOWN"
    for target in ("RUNNING", "PAUSED"):
        if target in states:
            return target
    return "FAILED" if "FAILED" in states else ("COMPLETE" if all(s == "COMPLETE" for s in states) else "UNKNOWN")


def _git_clean_head(repo_root: Path) -> str | None:
    st = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if st.returncode != 0 or st.stdout.strip():
        return None
    hd = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    return hd.stdout.strip() if hd.returncode == 0 and hd.stdout.strip() else None


# --- Colab specifics -------------------------------------------------------------------------

def _colab_cfg(spec: dict, exp_rel: str, job: str) -> dict:
    sub = (spec.get("contract") or {}).get("submit") or {}
    accel = str(sub.get("accelerator") or "").upper()
    if sub.get("accelerator") and accel not in ACCELERATORS:
        raise ValueError(f"accelerator must be one of {ACCELERATORS}: {accel!r}")
    if not accel:  # platform.accelerator is free text on other platforms; only trust a known value
        accel = str((spec.get("platform") or {}).get("accelerator") or "").upper()
        accel = accel if accel in ACCELERATORS else "T4"
    remote_root = str(sub.get("remote_root") or f"/content/molgap_runs/{job}")
    if (not remote_root.startswith("/content/") or "\\" in remote_root or ":" in remote_root
            or posixpath.normpath(remote_root) != remote_root or ".." in remote_root.split("/")):
        raise ValueError(f"remote_root must be a clean POSIX path under /content: {remote_root!r}")
    notebook = sub.get("notebook")
    if notebook is not None:
        nparts = str(notebook).split("/")
        if ("\\" in str(notebook) or ":" in str(notebook) or not str(notebook).startswith(exp_rel + "/")
                or any(p in {"", ".", ".."} for p in nparts)):
            raise ValueError(f"notebook must be strictly inside {exp_rel}/")
    packages = sub.get("packages") or []
    if not isinstance(packages, list) or not all(isinstance(p, str) and p.strip() for p in packages):
        raise ValueError("packages must be a list of non-empty strings")
    for key in ("high_mem", "auto_stop", "stop_after_retrieve"):
        if key in sub and not isinstance(sub[key], bool):
            raise ValueError(f"{key} must be a boolean")
    timeout = sub.get("timeout", 1800)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    lor = sub.get("local_output_root")
    if lor is not None:
        if not isinstance(lor, str) or not lor.strip() or not Path(lor).is_absolute():
            raise ValueError("local_output_root must be a non-empty absolute path")
        if _has_protected_path(Path(lor)):
            raise ValueError("local_output_root has protected markers or reparse points")
    return {"accelerator": accel, "high_mem": bool(sub.get("high_mem", False)), "account": str(sub.get("account") or ""),
            "session": str(sub.get("session") or f"molgap-{job}"[:60]), "remote_root": remote_root,
            "notebook": str(notebook) if notebook else None, "packages": [p.strip() for p in packages],
            "timeout": timeout, "auto_stop": bool(sub.get("auto_stop", True)),
            "stop_after_retrieve": bool(sub.get("stop_after_retrieve", True)), "local_output_root": lor}


def _plugin_python() -> list[str]:
    for rel in ("Scripts/python.exe", "bin/python"):
        cand = PLUGIN_SERVER / ".venv" / rel
        if cand.is_file():
            return [str(cand)]
    return ["uv", "--directory", str(PLUGIN_SERVER), "run", "python"]


def _bridge(op: str, payload: dict) -> dict:
    """Run one remote operation under the plugin Python; always returns a dict with ``ok``."""
    try:
        proc = subprocess.run([*_plugin_python(), str(Path(__file__).resolve()), "_bridge", op],
                              input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False, timeout=payload.get("timeout", 600) * 4 + 900)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"bridge launch failed: {exc}"}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        out = json.loads(lines[-1]) if lines else None
    except ValueError:
        out = None
    if not isinstance(out, dict):
        return {"ok": False, "error": f"bridge output malformed (rc={proc.returncode}): {proc.stderr[-300:]}"}
    return out


def _run_bridge_op(op: str, payload: dict) -> dict:  # executes inside the plugin Python only
    sys.path.insert(0, str(PLUGIN_SERVER))
    import auth_adapter
    from colab_engine import ColabEngine
    import settings as plugin_settings
    engine = ColabEngine(get_credentials=auth_adapter.load_credentials_silent, get_data_dir=plugin_settings.get_data_dir,
                         load_settings=plugin_settings.load_settings, save_settings=plugin_settings.save_settings,
                         get_credentials_for_account=auth_adapter.load_credentials_for_account)
    acct, sess, root = payload.get("account", ""), payload.get("session", ""), payload.get("remote_root", "")
    if op == "status":  # strictly read-only: never creates a runtime
        synced, assignments = engine.sync_sessions(account=acct)
        out = {"ok": True, "active": sess in synced, "assignments": len(assignments), "markers": {}, "marker_errors": [], "ccu": None}
        try:
            creds, _, _ = auth_adapter.load_credentials_for_account(acct)
            from google.auth.transport.requests import AuthorizedSession
            raw = auth_adapter.fetch_raw_ccu_info(AuthorizedSession(creds), timeout=6.0)
            out["ccu"] = {"balance": round(float(raw.get("currentBalance", 0.0)), 2),
                          "rate_hourly": round(float(raw.get("consumptionRateHourly", 0.0)), 2)}
        except Exception as exc:
            out["ccu_error"] = str(exc)[:200]
        if out["active"]:
            for rel in ["", *payload.get("arms", []), *[f"experiment/{a}" for a in payload.get("arms", [])]]:
                try:
                    res = engine.list_files(path=f"{root}/{rel}".rstrip("/"), session=sess, account=acct)
                    out["markers"][rel or "."] = [e["name"] for e in res.get("entries", []) if e.get("type") == "file"]
                except Exception as exc:
                    if "404" not in str(exc) and "not found" not in str(exc).lower() and "No such" not in str(exc):
                        out["marker_errors"].append(rel or ".")
        return out
    if op == "stop":
        engine.stop_runtime(sess, account=acct)
        return {"ok": True, "stopped": True}
    if op == "retrieve":
        res = engine.download_file(root, local_path=payload["staging"], session=sess, account=acct)
        return {"ok": bool(res.get("ok")), "local_path": res.get("local_path")}
    # submit: create, run, optionally download BEFORE shutdown, always stop in finally when auto_stop
    out = {"ok": False, "results": [], "downloaded": False, "stopped": False}
    try:
        engine.create_runtime(accelerator=payload["accelerator"], name=sess, high_mem=payload["high_mem"],
                              packages=payload["packages"], account=acct)
        engine.upload_file(payload["local_dir"], f"{root}/{payload['exp_rel']}", session=sess, auto_create=False, account=acct)
        if payload.get("notebook"):
            res = engine.run_notebook(payload["notebook"], session=sess, auto_create=False, in_place=False,
                                      timeout=payload["timeout"], account=acct)
            out["results"].append({"arm": None, "ok": bool(res.get("ok"))})
        else:
            for arm in payload["arms"]:
                cmd = f"python {shlex.quote(arm['entry'])} --config {shlex.quote(arm['config'])}"
                res = engine.run_shell(cmd, session=sess, auto_create=False, timeout=payload["timeout"], cwd=root, account=acct)
                out["results"].append({"arm": arm["arm_id"], "ok": bool(res.get("ok"))})
        if payload.get("staging"):
            dl_res = engine.download_file(root, local_path=payload["staging"], session=sess, account=acct)
            out["downloaded"] = bool(dl_res.get("ok"))
        out["ok"] = all(r["ok"] for r in out["results"])
    except Exception as exc:
        out["error"] = str(exc)[:300]
    finally:
        if payload.get("auto_stop"):
            try:
                engine.stop_runtime(sess, account=acct)
                out["stopped"] = True
            except Exception as exc:
                out["stop_error"] = str(exc)[:200]
    return out


def _validate_tree(staged: Path) -> bool:
    if _is_reparse(staged) or not staged.is_dir():
        return False
    base = staged.resolve()
    for f in staged.rglob("*"):
        if _is_reparse(f) or (f.is_file() and _has_protected_path(f)) or not f.resolve().is_relative_to(base):
            return False
    return True


def _receipt(job: str, payload: dict) -> str | None:
    root = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts"))
    if not root.is_dir() or _is_reparse(root) or _has_protected_path(root):
        return None
    path = root / "colab_receipts" / f"{job}.json"
    if not SAFE_ID.fullmatch(job) or not _no_reparse_between(root, path.parent):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse(path.parent) or _is_reparse(path):
        return None
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return str(path)


def _commit_staged(staged: Path, dest: Path) -> bool:
    if not _validate_tree(staged):
        return False
    try:
        if dest.exists():
            dest.rmdir()
        os.rename(str(staged), str(dest))
    except OSError:
        return False
    return True


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    job = exp_dir.name
    cfg = _colab_cfg(spec, exp_rel, job)
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"CONFIRM_COLAB -> submit --experiment {exp_rel} --execute"}, 0)
    blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None, "next": msg}, 1)
    if _git_clean_head(args.repo_root) is None or subprocess.run(
            ["git", "-C", str(args.repo_root), "ls-files", "--error-unmatch", "--", f"{exp_rel}/experiment.json"],
            capture_output=True, text=True, check=False).returncode != 0:
        return blocked("commit experiment.json and run --execute from a clean git worktree")
    arms = []
    c_arms = (spec.get("contract") or {}).get("arms") or {}
    for aid in arm_ids:
        entry, conf = (c_arms.get(aid) or {}).get("entry"), (c_arms.get(aid) or {}).get("config")
        if not cfg["notebook"] and not (entry and conf):
            return blocked(f"contract.arms.{aid} needs entry and config, or set contract.submit.notebook")
        arms.append({"arm_id": aid, "entry": entry, "config": conf})
    paths = [args.repo_root / a[k] for a in arms for k in ("entry", "config") if a[k]]
    if cfg["notebook"]:
        paths.append(args.repo_root / cfg["notebook"])
    if not all(p.is_file() and _no_reparse_between(args.repo_root, p) for p in paths) or not _no_reparse_between(args.repo_root, exp_dir):
        return blocked("entry/config/notebook must exist inside the experiment with no symlinks/junctions")
    ls = subprocess.run(["git", "-C", str(args.repo_root), "ls-files", "-z", "--", exp_rel],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    tracked = [t for t in ls.stdout.split("\0") if t]
    if ls.returncode != 0 or not tracked or not all(
            (args.repo_root / t).is_file() and _no_reparse_between(args.repo_root, args.repo_root / t)
            and not _has_protected_path(args.repo_root / t) for t in tracked):
        return blocked("tracked experiment files must be regular, non-protected files with no symlinks/junctions")
    lor = Path(cfg["local_output_root"]) if cfg["local_output_root"] else None
    if lor and lor.exists() and any(lor.iterdir()):
        return blocked("local_output_root must be new or empty")
    staging = None
    if lor:
        lor.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=str(lor.parent), prefix=".colab-submit-")) / "out"
    clean = Path(tempfile.mkdtemp(prefix=".colab-upload-"))
    try:
        for t in tracked:  # upload only verified git-tracked files, never ignored or untracked leftovers
            (clean / t).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.repo_root / t, clean / t)
        out = _bridge("submit", {**cfg, "arms": arms, "local_dir": str(clean / exp_rel), "exp_rel": exp_rel,
                                "staging": str(staging) if staging else None,
                                "notebook": str(clean / cfg["notebook"]) if cfg["notebook"] else None})
    finally:
        shutil.rmtree(clean, ignore_errors=True)
    if cfg["auto_stop"] and not out.get("stopped"):  # parent-side fallback if the bridge died before its finally
        out["stopped"] = bool(_bridge("stop", {"account": cfg["account"], "session": cfg["session"], "timeout": 60}).get("stopped"))
        out["fallback_stop"] = out["stopped"]
    committed = None
    if staging is not None:
        if out.get("downloaded") and staging.is_dir():
            committed = _commit_staged(staging, lor)
        shutil.rmtree(staging.parent, ignore_errors=True)
    receipt = _receipt(job, {"job": job, "bridge": out, "remote_root": cfg["remote_root"], "session": cfg["session"]})
    nxt = f"status --experiment {exp_rel} --remote"
    unstopped = cfg["auto_stop"] and not out.get("stopped")
    if unstopped:
        nxt = f"STOP RUNTIME {cfg['session']} NOW (auto_stop not confirmed); then " + nxt
    if unstopped or not out.get("ok") or (staging is not None and committed is not True):
        state = "RECONCILE" if unstopped or not out.get("results") else "FAILED"
        return _emit({"ok": False, "state": state, "job": job, "arms": arm_ids, "receipt": receipt, "next": nxt}, 1)
    if cfg["auto_stop"] and not committed:
        nxt = f"runtime {cfg['session']} stopped; outputs are lost unless local_output_root is set"
    return _emit({"ok": True, "state": "COMPLETE" if out.get("results") else "SUBMITTED", "job": job, "arms": arm_ids,
                  "receipt": receipt, "next": nxt if cfg["auto_stop"] and not committed else ""}, 0)


def _remote_arm_states(cfg: dict, arm_ids: list[str], out: dict) -> dict[str, dict]:
    arms = {}
    for aid in arm_ids:
        names = set(out["markers"].get(aid, [])) | set(out["markers"].get(f"experiment/{aid}", []))
        if len(arm_ids) == 1:
            names |= set(out["markers"].get(".", []))
        if names & set(FAIL_MARKERS):
            st, mk = "FAILED", next(n for n in FAIL_MARKERS if n in names)
        elif "completion.json" in names:
            st, mk = "COMPLETE", "completion.json"
        elif names & set(PAUSE_MARKERS):
            st, mk = "PAUSED", next(n for n in PAUSE_MARKERS if n in names)
        else:
            st, mk = "RUNNING", None
        arms[aid] = {"state": st, "marker": f"colab:{cfg['session']}/{mk}" if mk else f"colab:{cfg['session']}", "reason": None}
    return arms


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    unknown = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
    if args.remote:
        cfg = _colab_cfg(spec, exp_rel, exp_dir.name)
        out = _bridge("status", {"account": cfg["account"], "session": cfg["session"], "remote_root": cfg["remote_root"],
                                 "arms": arm_ids, "timeout": 120})
        if not out.get("ok"):
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown, "next": f"remote status failed: {out.get('error', '')}"[:300]}, 1)
        ccu = out.get("ccu") or {}
        burn = f"CU balance {ccu.get('balance')}, burn {ccu['rate_hourly']:.2f}/hr" if ccu.get("rate_hourly") is not None else "CU unknown"
        if not out.get("active"):
            return _emit({"ok": True, "state": "UNKNOWN", "arms": unknown,
                          "next": f"no active runtime named {cfg['session']} ({out.get('assignments', 0)} other assignments; {burn})"}, 0)
        if out.get("marker_errors") and not out.get("markers"):
            return _emit({"ok": True, "state": "UNKNOWN", "arms": unknown,
                          "next": f"runtime {cfg['session']} is active but its files could not be listed; {burn}"}, 0)
        arms = _remote_arm_states(cfg, arm_ids, out)
        state = _fold(arms)
        return _emit({"ok": True, "state": state, "arms": arms,
                      "next": burn + (f"; retrieve --experiment {exp_rel}" if state in {"COMPLETE", "PAUSED"} else "")}, 0)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown,
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    state = _fold(arms)
    return _emit({"ok": True, "state": state, "arms": arms,
                  "next": f"retrieve --experiment {exp_rel}" if state in {"COMPLETE", "PAUSED"} else ""}, 0)


def _cmd_retrieve(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    dest = Path(args.destination)
    if _has_protected_path(dest):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": {}, "next": ""}, 2)
    arms = {aid: {"files": 0, "bytes": 0} for aid in arm_ids}
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": arms,
                      "next": f"retrieve --experiment {exp_rel} --destination {dest} --execute"}, 0)
    base_blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": msg}, 1)
    if dest.exists() and any(dest.iterdir()):
        return base_blocked("destination must be new or empty")
    cfg = _colab_cfg(spec, exp_rel, exp_dir.name)
    warn = f"; runtime {cfg['session']} may still be running: stop it manually or retry retrieve" if cfg["stop_after_retrieve"] else ""
    blocked = lambda msg: base_blocked(msg + warn)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent), prefix=".colab-retrieve-") as tmp:
        staged = Path(tmp) / "out"
        out = _bridge("retrieve", {"account": cfg["account"], "session": cfg["session"], "remote_root": cfg["remote_root"],
                                   "staging": str(staged), "timeout": cfg["timeout"]})
        if not out.get("ok") or not staged.is_dir():
            return blocked(f"download failed: {out.get('error', '')}"[:300])
        if not _validate_tree(staged):
            return blocked("protected or symlinked file blocked before commit to destination")
        arms = _count_arm_files(staged, arm_ids)
        if not _commit_staged(staged, dest):
            return blocked("destination claimed concurrently; retry with a fresh path")
    note = ""
    if cfg["stop_after_retrieve"]:
        stop = _bridge("stop", {"account": cfg["account"], "session": cfg["session"], "timeout": 120})
        if not stop.get("stopped"):
            note = f"RETRIEVED but runtime {cfg['session']} not stopped; stop it to end CU burn"
    return _emit({"ok": True, "state": "RETRIEVED", "root": str(dest.resolve()), "arms": arms, "next": note}, 0)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "_bridge":  # internal: runs under the plugin Python
        real_stdout, sys.stdout = sys.stdout, sys.stderr
        try:
            res = _run_bridge_op(argv[1], json.loads(sys.stdin.read()))
        except Exception as exc:
            res = {"ok": False, "error": str(exc)[:300]}
        sys.stdout = real_stdout
        return _emit(res, 0)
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
