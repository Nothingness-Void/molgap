"""Thin Colab platform adapter implementing the subprocess JSON contract.

Dry-run and local status run in the caller's Python with no network. Remote verbs re-exec this file
(hidden ``_bridge`` verb) under the colab-monitor plugin's own Python, which owns the Colab client.

Long jobs (submit --detach, status, retrieve --keep-running|--wait, stop) read experiments/<q>/colab_job.json, one --arm per call:
  format "molgap-colab-job-spec-v1"; members {arm: {config, session, account (plugin id or "auto"), remote_root}};
  entry   command run with cwd remote_root; {arm} {gpu} {config} {remote_root} are filled in; no other {..} or <..> may remain
  gpu {preferred, fallback[], forbidden[], high_mem}; packages[]; budget_cu {per_member_cap}: the account must hold at least that
  inputs_outward[] {name, local, bytes?, sha256?, remote}: local files sent in 16 MiB pieces, sha256 checked on the VM (--input NAME=PATH sets a built file)
  setup[] shell commands after the upload; verify[] {path, sha256} checked after setup; remote paths start with /content/ ({remote_root} allowed)
  outputs[] paths below remote_root pulled by retrieve ({arm} allowed; required: no outputs, no run); resume_files[] sent by --resume-from DIR
The entry runs in a background wrapper; <remote_root>/.job/ holds job.log and exit_code. Exit 0 plus completion.json is COMPLETE, 2 or PAUSED.json is PAUSED,
anything else or FAILED.json is FAILED. Only a local `retrieve --wait HOURS` (or a later retrieve/stop) ends the runtime: an unpolled finished VM keeps burning CU.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import SAFE_ID, _count_arm_files, _emit, _find_arm_dir, _fold, _git_clean_head, _has_protected_path, _is_reparse, _no_reparse_between, _read_arm_state, run_adapter

ACCELERATORS = ("CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1")
PLUGIN_REL = ".agents/plugins/colab-monitor/server"
PLUGIN_SERVER = Path(__file__).resolve().parents[2] / PLUGIN_REL
if not PLUGIN_SERVER.is_dir():  # the plugin is untracked: a worktree uses the main checkout's copy
    _common = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, encoding="utf-8", check=False).stdout.strip()
    PLUGIN_SERVER = Path(_common).parent / PLUGIN_REL if _common else PLUGIN_SERVER
FAIL_MARKERS = ("FAILED.json", "failure.json")
PAUSE_MARKERS = ("PAUSED.json", "pause_receipt.json")
MARKERS = ("completion.json", *FAIL_MARKERS, *PAUSE_MARKERS)
PART = 16 * 1024 * 1024  # largest piece sent or fetched in one call (the plugin's direct-upload limit is 20 MB)
WAIT_POLL = 300
VM_SRC = (Path(__file__).parent / "vm_helper.py").read_text(encoding="utf-8")


# --- Colab specifics -------------------------------------------------------------------------

def _safe_rel(rel) -> bool:
    """A plain relative POSIX path: no backslash, drive colon, leading slash, empty or .. part."""
    return isinstance(rel, str) and bool(rel) and not ("\\" in rel or ":" in rel or rel.startswith("/")) and not {"", "..", "."} & set(rel.split("/"))


def _merge_tree(staged: Path, dest: Path, rels: list[str]) -> bool:
    """Move pulled files from staged into dest; refuse unsafe paths and any junction/symlink in dest or below it, before and while writing."""
    base = dest.resolve()
    targets = [dest / r for r in rels]
    if not all(_safe_rel(r) for r in rels) or not all(t.resolve().is_relative_to(base) and _no_reparse_between(dest, t) for t in targets):
        return False
    for rel, target in zip(rels, targets):
        target.parent.mkdir(parents=True, exist_ok=True)
        if not _no_reparse_between(dest, target.parent) or not target.parent.resolve().is_relative_to(base):
            return False
        os.replace(staged / rel, target)
    return True


def _clean_remote(path, what: str) -> str:
    if (not isinstance(path, str) or not path.startswith("/content/") or "\\" in path or ":" in path or re.search(r"[{}<>]", path)
            or posixpath.normpath(path) != path or ".." in path.split("/")):
        raise ValueError(f"{what} must be a clean POSIX path under /content: {path!r}")
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _overrides(cfg: dict, args) -> dict:
    """--gpu / --account / --session win over the spec; ids must be safe because they name receipts and sessions."""
    gpu = (getattr(args, "gpu", None) or "").upper()
    if gpu and gpu not in ACCELERATORS:
        raise ValueError(f"--gpu must be one of {ACCELERATORS}: {gpu!r}")
    for key in ("account", "session"):
        val = getattr(args, key, None) or cfg[key]
        if val not in ("", "auto") and not SAFE_ID.fullmatch(val):
            raise ValueError(f"{key} must be a registered id (letters, digits, . _ -): {val!r}")
        cfg[key] = val
    cfg["accelerator"] = gpu or cfg["accelerator"]
    return cfg


def _colab_cfg(spec: dict, exp_rel: str, job: str, args=None) -> dict:
    sub = (spec.get("contract") or {}).get("submit") or {}
    accel = str(sub.get("accelerator") or "").upper()
    if sub.get("accelerator") and accel not in ACCELERATORS:
        raise ValueError(f"accelerator must be one of {ACCELERATORS}: {accel!r}")
    if not accel:  # platform.accelerator is free text on other platforms; only trust a known value
        accel = str((spec.get("platform") or {}).get("accelerator") or "").upper()
        accel = accel if accel in ACCELERATORS else "T4"
    remote_root = _clean_remote(str(sub.get("remote_root") or f"/content/molgap_runs/{job}"), "remote_root")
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
    return _overrides({"accelerator": accel, "high_mem": bool(sub.get("high_mem", False)), "account": str(sub.get("account") or ""),
                       "session": str(sub.get("session") or f"molgap-{job}"[:60]), "remote_root": remote_root,
                       "notebook": str(notebook) if notebook else None, "packages": [p.strip() for p in packages],
                       "timeout": timeout, "auto_stop": bool(sub.get("auto_stop", True)),
                       "stop_after_retrieve": bool(sub.get("stop_after_retrieve", True)), "local_output_root": lor}, args)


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
                              errors="replace", check=False, timeout=payload.get("bridge_timeout") or payload.get("timeout", 600) * 4 + 900)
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


def pick_account(rows: list[dict]) -> dict | None:
    """Best readable account: no running instance first, then the most CU left."""
    ok = [r for r in rows if not r.get("error") and r.get("balance") is not None]
    return min(ok, key=lambda r: (bool(r["active"]), -r["balance"]), default=None)


def _scan_accounts(engine, auth_adapter, plugin_settings) -> list[dict]:  # plugin Python only; read-only, never prints a token
    from google.auth.transport.requests import AuthorizedSession
    rows = []
    for a in plugin_settings.list_registered_accounts(plugin_settings.load_settings()):
        row = {"id": a["id"], "label": a["label"], "balance": None, "rate_hourly": None, "gpus": [], "active": [], "error": None}
        try:
            creds, err, _ = auth_adapter.load_credentials_for_account(a["id"])
            if creds is None:
                raise RuntimeError(err or "no credentials")
            raw = auth_adapter.fetch_raw_ccu_info(AuthorizedSession(creds), timeout=6.0)
            row.update(balance=round(float(raw.get("currentBalance", 0.0)), 2), rate_hourly=round(float(raw.get("consumptionRateHourly", 0.0)), 2),
                       gpus=list(raw.get("eligibleGpus") or []))
            synced, assignments = engine.sync_sessions(account=a["id"])
            names = {s.endpoint: n for n, s in synced.items()}
            row["active"] = [{"name": names.get(x.endpoint, "web-" + x.endpoint[-5:]), "accelerator": x.accelerator.value} for x in assignments]
        except Exception as exc:
            row["error"] = str(exc)[:200]
        rows.append(row)
    return rows


def _vm(engine, p: dict, fn: str, **kw):
    """Call one function of vm_helper.py on the VM and return its JSON result."""
    code = f"{VM_SRC}\nprint('@@VM@@' + json.dumps({fn}(**json.loads({json.dumps(kw)!r}))))"
    res = engine.run_code(code=code, session=p["session"], auto_create=False, timeout=1800, account=p["account"])
    line = next((ln for ln in reversed(str(res.get("stdout", "")).splitlines()) if ln.startswith("@@VM@@")), None)
    if not res.get("ok") or line is None:
        raise RuntimeError(f"vm {fn} failed: {str(res.get('errors') or res.get('stdout'))[:200]}")
    return json.loads(line[6:])


def _put_file(engine, p: dict, local: Path, remote: str, digest: str) -> str:
    """Send a file in PART pieces (a lost link resumes at the first missing piece), join it on the VM, check sha256 there."""
    if _vm(engine, p, "sha", path=remote) == digest:
        return "present"
    parts, size = remote + ".parts", local.stat().st_size
    for _ in range(2):
        have = _vm(engine, p, "ls", path=parts)
        with local.open("rb") as f:
            for i in range(max(1, -(-size // PART))):
                block = f.read(PART)
                if have.get(f"{i:05d}") != len(block):
                    engine.upload_bytes(f"{i:05d}", block, remote_dir=parts, session=p["session"], account=p["account"])
        if _vm(engine, p, "assemble", parts_dir=parts, dest=remote, digest=digest)["ok"]:
            return "sent"
    raise RuntimeError(f"sha256 mismatch on the VM after upload: {remote}")


def _get_file(engine, p: dict, remote: str, local: Path, nbytes: int) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    if nbytes <= PART:
        engine.download_file(remote, local_path=str(local), session=p["session"], account=p["account"])
        return
    parts = remote + ".dl"
    count = _vm(engine, p, "split", path=remote, parts_dir=parts, size=PART)
    with tempfile.TemporaryDirectory(dir=str(local.parent)) as td, local.open("wb") as out:
        for i in range(count):
            piece = Path(td) / f"{i:05d}"
            engine.download_file(f"{parts}/{i:05d}", local_path=str(piece), session=p["session"], account=p["account"])
            out.write(piece.read_bytes())
    _vm(engine, p, "rmtree", path=parts)


def _start(engine, p: dict) -> dict:
    """Detached start: create or reuse the runtime, stage code and inputs (sha256 checked on the VM), launch the entry, return."""
    root, out = p["remote_root"], {"ok": False, "created": False, "stopped": False, "staged": {}}
    try:
        synced, _ = engine.sync_sessions(account=p["account"])
        if p["session"] in synced:
            if not p["resume"]:
                raise RuntimeError("a runtime with this session already exists: use --resume to reuse it, or stop it first")
        else:
            out["created"] = True
            engine.create_runtime(accelerator=p["accelerator"], name=p["session"], high_mem=p["high_mem"], packages=p["packages"], account=p["account"])
        if _vm(engine, p, "probe", root=root)["running"]:
            raise RuntimeError("the entry is still running on this runtime")
        engine.upload_file(p["local_dir"], f"{root}/{p['exp_rel']}", session=p["session"], auto_create=False, account=p["account"])
        for it in p["inputs"]:
            out["staged"][it["name"]] = _put_file(engine, p, Path(it["local"]), it["remote"], it["sha256"])
        for cmd in p["setup"]:
            if not engine.run_shell(cmd, session=p["session"], auto_create=False, timeout=p["timeout"], cwd=root, account=p["account"]).get("ok"):
                raise RuntimeError(f"setup command failed: {cmd[:100]}")
        for v in p["verify"]:
            if _vm(engine, p, "sha", path=v["path"]) != v["sha256"]:
                raise RuntimeError(f"sha256 mismatch on the VM: {v['path']}")
        out.update(_vm(engine, p, "launch", root=root, cmd=p["entry"]))
    except Exception as exc:
        out["error"] = str(exc)[:300]
    if not out["ok"] and out["created"] and p["auto_stop"]:  # a start that failed (even inside create_runtime) must not leave a VM burning CU
        try:
            if p["session"] in engine.sync_sessions(account=p["account"])[0]:
                engine.stop_runtime(p["session"], account=p["account"])
            out["stopped"] = True
        except Exception as exc:
            out["stop_error"] = str(exc)[:200]
    return out


def _pull(engine, p: dict) -> dict:
    """Fetch the named outputs into p['staging'], skipping files the destination already holds with the same sha256."""
    root, dest, stage = p["remote_root"], Path(p["dest"]), Path(p["staging"])
    out = {"ok": True, "probe": _vm(engine, p, "probe", root=root, dirs=p["dirs"]), "got": [], "skipped": 0, "torn": [], "missing": []}
    files = _vm(engine, p, "manifest", root=root, rels=p["rels"])
    if bad := next((m["rel"] for m in files if not _safe_rel(m["rel"]) or not (stage / m["rel"]).resolve().is_relative_to(stage.resolve())), None):
        return {**out, "ok": False, "error": f"unsafe remote path refused: {bad!r}"}
    have = {m["rel"] for m in files}  # a declared output counts as present when it is a file or holds one
    out["missing"] = [o for o in p.get("outputs", []) if not any(r == o or r.startswith(o + "/") for r in have)]
    for m in files:
        here = dest / m["rel"]
        if here.is_file() and here.stat().st_size == m["bytes"] and _sha256(here) == m["sha"]:
            out["skipped"] += 1
            continue
        for attempt in (0, 1):  # a file rewritten mid-pull fails its sha256: look again once
            _get_file(engine, p, f"{root}/{m['rel']}", stage / m["rel"], m["bytes"])
            if m["rel"].endswith(".log") or _sha256(stage / m["rel"]) == m["sha"]:  # a log grows while it is read
                out["got"].append(m["rel"])
                break
            (stage / m["rel"]).unlink()
            if attempt == 0:
                m = _vm(engine, p, "manifest", root=root, rels=[m["rel"]])[0]
        else:
            out["torn"].append(m["rel"])
    return out


def _run_bridge_op(op: str, payload: dict) -> dict:  # executes inside the plugin Python only
    sys.path.insert(0, str(PLUGIN_SERVER))
    import auth_adapter
    from colab_engine import ColabEngine
    import settings as plugin_settings
    getattr(auth_adapter, "sync_accounts_from_keyring", lambda: None)()  # newer plugins re-find every keyring account
    engine = ColabEngine(get_credentials=auth_adapter.load_credentials_silent, get_data_dir=plugin_settings.get_data_dir,
                         load_settings=plugin_settings.load_settings, save_settings=plugin_settings.save_settings,
                         get_credentials_for_account=auth_adapter.load_credentials_for_account)
    acct, sess, root = payload.get("account", ""), payload.get("session", ""), payload.get("remote_root", "")
    if op == "accounts":  # strictly read-only; the A100 rate is the dearer of the catalog's two A100 rates
        import pricing
        a100 = pricing.load_bundled_pricing().get("models", {}).get("A100", {})
        rates = [a100[k] for k in ("rate_standard", "rate_high_mem") if a100.get(k)]
        return {"ok": True, "accounts": _scan_accounts(engine, auth_adapter, plugin_settings), "a100_cu_per_hour": max(rates, default=None)}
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
        if out["active"] and payload.get("probe"):
            out["probe"] = _vm(engine, payload, "probe", root=root, dirs=payload["dirs"])
        elif out["active"]:
            for rel in ["", *payload.get("arms", []), *[f"experiment/{a}" for a in payload.get("arms", [])]]:
                try:
                    res = engine.list_files(path=f"{root}/{rel}".rstrip("/"), session=sess, account=acct)
                    out["markers"][rel or "."] = [e["name"] for e in res.get("entries", []) if e.get("type") == "file"]
                except Exception as exc:
                    if "404" not in str(exc) and "not found" not in str(exc).lower() and "No such" not in str(exc):
                        out["marker_errors"].append(rel or ".")
        return out
    if op in ("start", "pull"):
        return {"start": _start, "pull": _pull}[op](engine, payload)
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


def _receipt_path(session: str) -> Path | None:  # keyed by session so two jobs on two accounts never share a receipt
    root = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts"))
    path = root / "colab_receipts" / f"{session}.json"
    if not root.is_dir() or _is_reparse(root) or _has_protected_path(root) or not SAFE_ID.fullmatch(session) or not _no_reparse_between(root, path.parent):
        return None
    return path


def _bind_account(cfg: dict) -> dict:
    """An account named in the contract is used as written; blank or "auto" follows the account recorded in the session's receipt."""
    if cfg["account"] in ("", "auto"):
        cfg["account"] = _receipt_account(cfg["session"])
    return cfg


def _receipt_account(session: str) -> str:
    path = _receipt_path(session)
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("account") or "") if path and path.is_file() else ""
    except (OSError, ValueError):
        return ""


def _receipt(session: str, payload: dict) -> str | None:
    path = _receipt_path(session)
    if path is None:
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


# --- long detached jobs: colab_job.json ---------------------------------------------------------
# The job file replaces experiment.json's contract block (strict spec validation only applies to documents with schema_version or
# contract, so a v1 scientific experiment.json can stay as it is). It names the members (arms), inputs to stage, the entry and the outputs.

def _load_job(exp_dir: Path) -> dict | None:
    path = exp_dir / "colab_job.json"
    if not path.is_file() or _is_reparse(path):
        return None
    job = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(job, dict) or job.get("format") != "molgap-colab-job-spec-v1" or not isinstance(job.get("members"), dict):
        raise ValueError("colab_job.json: expected format molgap-colab-job-spec-v1 with a members object")
    return job


def _fmt(text: str, **kw) -> str:
    for key, val in kw.items():
        text = text.replace("{" + key + "}", val)
    return text


def _job_cfg(job: dict, job_name: str, arm_ids: list[str], args) -> dict:
    arm = getattr(args, "arm", None) or (arm_ids[0] if len(arm_ids) == 1 else None)
    member = job["members"].get(arm)
    if not isinstance(member, dict):
        raise ValueError(f"--arm must be one of {sorted(job['members'])}")
    g = job.get("gpu") or {}
    cfg = _overrides({"arm": arm, "account": str(member.get("account") or ""), "session": str(member.get("session") or f"molgap-{job_name}-{arm}"[:60]),
                      "remote_root": _clean_remote(member.get("remote_root") or f"/content/molgap_runs/{job_name}/{arm}", "remote_root"),
                      "accelerator": "", "high_mem": bool(g.get("high_mem", False)), "packages": list(job.get("packages") or []),
                      "auto_stop": bool(job.get("auto_stop", True)), "timeout": int(job.get("setup_timeout", 1800))}, args)
    allowed = [str(x).upper() for x in [g.get("preferred", "A100"), *g.get("fallback", [])]]
    cfg["accelerator"] = cfg["accelerator"] or allowed[0]
    if cfg["accelerator"] not in allowed or cfg["accelerator"] in [str(x).upper() for x in g.get("forbidden", [])]:
        raise ValueError(f"gpu {cfg['accelerator']} is not allowed by colab_job.json (allowed: {allowed})")
    if not job.get("outputs") and getattr(args, "verb", "") in ("submit", "retrieve"):
        raise ValueError("colab_job.json needs outputs: without them nothing is pulled and a finished VM would be stopped with its results on it")
    cfg["dirs"] = ["", arm]
    cfg["outputs"] = [_fmt(o, arm=arm) for o in job.get("outputs", [])]
    rels = [*cfg["outputs"], ".job/job.log", ".job/exit_code", *(f"{d}/{m}".lstrip("/") for d in cfg["dirs"] for m in MARKERS)]
    if any(not isinstance(r, str) or r.startswith("/") or "\\" in r or ".." in r.split("/") for r in rels):
        raise ValueError("colab_job.json outputs must be relative POSIX paths below the member's remote_root")
    cfg["rels"] = rels
    return cfg


def _job_inputs(job: dict, cfg: dict, args) -> list[dict]:
    """Every input is a plain, unprotected local file; its sha256 is computed here and checked again on the VM."""
    named = dict(item.split("=", 1) for item in args.input)
    wanted = [(it["name"], named.pop(it["name"], None) or it.get("local"), it.get("sha256"), it.get("bytes"), _fmt(it["remote"], remote_root=cfg["remote_root"]))
              for it in job.get("inputs_outward", [])]
    if named:
        raise ValueError(f"--input names not in colab_job.json: {sorted(named)}")
    resume = [_fmt(r, arm=cfg["arm"]) for r in job.get("resume_files", [])] if args.resume_from else []
    if args.resume_from and (not resume or (absent := [r for r in resume if not _safe_rel(r) or not (args.resume_from / r).is_file()])):
        raise ValueError(f"--resume-from {args.resume_from} lacks resume_files, so the job would start from scratch: {absent if resume else 'none declared in colab_job.json'}")
    wanted += [(f"resume:{rel}", args.resume_from / rel, None, None, f"{cfg['remote_root']}/{rel}") for rel in resume]
    items = []
    for name, local, sha, nbytes, remote in wanted:
        if not local:
            raise ValueError(f"input {name} has no local path: build it and pass --input {name}=PATH")
        path = Path(local) if Path(local).is_absolute() else args.repo_root / local
        if not path.is_file() or _is_reparse(path) or _has_protected_path(path):
            raise ValueError(f"input {name} is not a plain, unprotected file: {path}")
        digest = _sha256(path)
        if (sha and sha != digest) or (nbytes is not None and nbytes != path.stat().st_size):
            raise ValueError(f"input {name}: {path} does not match the sha256/bytes in colab_job.json")
        items.append({"name": name, "local": str(path), "remote": _clean_remote(remote, f"input {name} remote"), "sha256": digest, "bytes": path.stat().st_size})
    return items


def _job_state(pr: dict) -> str:
    names, rc = set(pr.get("names") or []), pr.get("exit_code")
    if pr.get("running"):
        return "RUNNING"
    if rc not in (None, 0, 2) or names & set(FAIL_MARKERS):
        return "FAILED"
    if rc == 2 or names & set(PAUSE_MARKERS):  # a stale completion.json never outranks a pause
        return "PAUSED"
    return "COMPLETE" if rc == 0 and "completion.json" in names else ("UNKNOWN" if rc is None else "FAILED")


def _detach_submit(args, exp_rel: str, exp_dir: Path, arm_ids: list[str]) -> int:
    if (job := _load_job(exp_dir)) is None:
        raise ValueError("--detach needs colab_job.json in the experiment directory")
    cfg = _job_cfg(job, exp_dir.name, arm_ids, args)
    root, arm = cfg["remote_root"], cfg["arm"]
    inputs = _job_inputs(job, cfg, args)
    fill = {"remote_root": root, "arm": arm, "gpu": cfg["accelerator"], "config": str(job["members"][arm].get("config", ""))}
    entry = _fmt(job["entry"], **fill)
    if re.search(r"\{\w+\}|<[\w|. -]+>", entry):
        raise ValueError(f"entry still has an unfilled placeholder: {entry}")
    entry += "".join(" " + shlex.quote(t) for t in shlex.split(args.entry_args or ""))
    view = {"job": exp_dir.name, "arms": [arm], "gpu": cfg["accelerator"], "session": cfg["session"], "account": cfg["account"] or "auto", "entry": entry,
            "inputs": {i["name"]: {"bytes": i["bytes"], "sha256": i["sha256"]} for i in inputs}}
    nxt = f"submit --experiment {exp_rel} --arm {arm} --detach --execute"
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", **view, "receipt": None, "next": f"CONFIRM_COLAB -> {nxt}"}, 0)
    blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", **view, "receipt": None, "next": msg}, 1)
    if not _ready(args, exp_rel):
        return blocked("commit experiment.json and run --execute from a clean git worktree")
    if (tracked := _tracked_files(args, exp_rel, exp_dir)) is None:
        return blocked("tracked experiment files must be regular, non-protected files with no symlinks/junctions")
    if args.resume and not args.resume_from and not args.account:  # the next segment runs on the VM that already exists, never on a second one elsewhere
        cfg["account"] = _receipt_account(cfg["session"]) or cfg["account"]
    if why := _choose_account(cfg, float((job.get("budget_cu") or {}).get("per_member_cap", 0))):
        return blocked(why)
    mine = {"job": exp_dir.name, "arm": arm, "session": cfg["session"], "account": cfg["account"], "remote_root": root, "gpu": cfg["accelerator"],
            "entry": entry, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    receipt = _receipt(cfg["session"], {**mine, "state": "STARTING"})  # written first: a killed parent still leaves the account and session
    clean = Path(tempfile.mkdtemp(prefix=".colab-upload-"))
    try:
        for t in tracked:
            (clean / t).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.repo_root / t, clean / t)
        out = _bridge("start", {**cfg, "entry": entry, "inputs": inputs, "resume": bool(args.resume), "local_dir": str(clean / exp_rel), "exp_rel": exp_rel,
                                "setup": [_fmt(c, **fill) for c in job.get("setup", [])], "bridge_timeout": 8 * 3600,
                                "verify": [{"path": _clean_remote(_fmt(v["path"], **fill), "verify path"), "sha256": v["sha256"]} for v in job.get("verify", [])]})
    finally:
        shutil.rmtree(clean, ignore_errors=True)
    _receipt(cfg["session"], {**mine, "state": "RUNNING" if out.get("ok") else "START_FAILED", "bridge": out})
    if out.get("ok"):  # no stop here: the runtime keeps training; retrieve stops it after the final pull
        return _emit({"ok": True, "state": "SUBMITTED", **view, "receipt": receipt, "next": f"status --experiment {exp_rel} --arm {arm} --remote"}, 0)
    lost = "created" not in out  # the bridge died without answering: the VM may exist and may be running
    return _emit({"ok": False, "state": "RECONCILE" if lost or out.get("stop_error") else "FAILED", **view, "receipt": receipt,
                  "next": (f"status --experiment {exp_rel} --arm {arm} --remote, then stop if no job runs" if lost else str(out.get("error", ""))[:300])}, 1)


def _detach_status(args, exp_rel: str, exp_dir: Path, job: dict, arm_ids: list[str]) -> int:
    cfg = _bind_account(_job_cfg(job, exp_dir.name, arm_ids, args))
    arm, session = cfg["arm"], cfg["session"]
    out = _bridge("status", {"account": cfg["account"], "session": session, "remote_root": cfg["remote_root"], "probe": True, "dirs": cfg["dirs"], "timeout": 600})
    reply = lambda state, nxt, ok=True, mk=None, **more: _emit({"ok": ok, "state": state, "arms": {arm: {"state": state, "marker": f"colab:{session}/{mk}" if mk else f"colab:{session}", "reason": None}},
                                                            **more, "next": nxt}, 0 if ok else 1)
    if not out.get("ok"):
        return reply("UNKNOWN", f"remote status failed: {out.get('error', '')}"[:300], False)
    burn = _burn(out)
    if not out.get("active"):
        return reply("UNKNOWN", f"no active runtime named {session} ({out.get('assignments', 0)} other assignments; {burn})")
    pr = out.get("probe") or {}
    state = _job_state(pr)
    nxt = {"RUNNING": f"retrieve --keep-running pulls a copy; {burn}", "PAUSED": f"retrieve --keep-running, then submit --detach --resume to run the next segment; {burn}"}.get(state, f"retrieve --experiment {exp_rel} --arm {arm} (pulls and stops); {burn}")
    return reply(state, nxt, mk=next((n for n in MARKERS if n in (pr.get("names") or [])), None), detail={k: pr.get(k) for k in ("exit_code", "gpu", "free_gb", "alive_age", "log_tail")})


def _detach_retrieve(args, exp_rel: str, exp_dir: Path, job: dict, arm_ids: list[str], dest: Path) -> int:
    cfg = _bind_account(_job_cfg(job, exp_dir.name, arm_ids, args))
    arm, session = cfg["arm"], cfg["session"]
    arms = {arm: {"files": 0, "bytes": 0}}
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": arms, "next": f"retrieve --experiment {exp_rel} --arm {arm} --destination {dest} --execute"}, 0)
    blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": msg}, 1)
    ask = {"account": cfg["account"], "session": session, "remote_root": cfg["remote_root"], "dirs": cfg["dirs"], "rels": cfg["rels"], "outputs": cfg["outputs"], "timeout": 600}
    end = time.monotonic() + (args.wait or 0) * 3600
    while args.wait:  # poll until the entry is no longer running (done, paused or failed)
        st = _bridge("status", {**ask, "probe": True})
        if not st.get("ok") or not st.get("active"):
            return blocked(f"cannot wait: {st.get('error') or 'no active runtime named ' + session}"[:300])
        if _job_state(st.get("probe") or {}) != "RUNNING":
            break
        if time.monotonic() > end:
            return blocked("--wait ran out while the entry is still running")
        time.sleep(WAIT_POLL)
    dest.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=str(dest.parent), prefix=".colab-pull-"))
    try:
        out = _bridge("pull", {**ask, "dest": str(dest), "staging": str(stage), "bridge_timeout": 4 * 3600})
        if not out.get("ok"):
            return blocked(f"download failed: {out.get('error', '')}"[:300])
        if not _validate_tree(stage):
            return blocked("protected or symlinked file blocked before commit to destination")
        if not _merge_tree(stage, dest, out["got"]):
            return blocked("unsafe path or junction/symlink in the destination: nothing was committed past the first refusal; the runtime is left running")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    state = _job_state(out["probe"])
    if state == "COMPLETE" and out.get("missing"):  # never destroy the only copy of results the job file declared
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest.resolve()), "arms": _count_arm_files(dest, [arm]), "job_state": state, "missing": out["missing"],
                      "next": f"declared outputs missing on the VM: {out['missing']}; runtime {session} left running: inspect it, then stop it"}, 1)
    note = f"runtime {session} left running (job {state}); the stop verb ends it" if not args.keep_running else ""
    if cfg["auto_stop"] and not args.keep_running and state in ("COMPLETE", "FAILED") and not out["torn"]:  # stop only after a clean pull of a finished job
        note = "" if _bridge("stop", {"account": cfg["account"], "session": session, "timeout": 120}).get("stopped") else f"RETRIEVED but runtime {session} not stopped; stop it to end CU burn"
    return _emit({"ok": True, "state": "RETRIEVED", "root": str(dest.resolve()), "arms": _count_arm_files(dest, [arm]), "job_state": state,
                  "pulled": len(out["got"]), "skipped": out["skipped"], "torn": out["torn"], "next": note}, 0)


def _cmd_stop(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    job = _load_job(exp_dir)
    cfg = _bind_account(_job_cfg(job, exp_dir.name, arm_ids, args) if job else _colab_cfg(spec, exp_rel, exp_dir.name, args))
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "session": cfg["session"], "next": f"stop --experiment {exp_rel} --execute (anything not pulled is lost)"}, 0)
    stopped = bool(_bridge("stop", {"account": cfg["account"], "session": cfg["session"], "timeout": 120}).get("stopped"))
    return _emit({"ok": stopped, "state": "STOPPED" if stopped else "RECONCILE", "session": cfg["session"], "next": "" if stopped else f"runtime {cfg['session']} may still burn CU"}, 0 if stopped else 1)


def _extend(sub, parsers) -> dict:
    stop = parsers["stop"] = sub.add_parser("stop", help="stop a runtime; files not pulled yet are lost")
    stop.add_argument("--experiment", required=True)
    stop.add_argument("--repo-root", type=Path, required=True)
    stop.add_argument("--execute", action="store_true")
    for p in parsers.values():
        p.add_argument("--arm", help="colab_job.json member to act on (needed when the job file has several)")
        p.add_argument("--session", help="runtime name; default is the member's session in colab_job.json. Receipts are keyed by it")
        p.add_argument("--account", help="plugin account id; default: the spec's, else the session's receipt, else the idle account with most CU")
    sb, rt = parsers["submit"], parsers["retrieve"]
    next(a for a in sb._actions if a.dest == "resume").help = "with --detach: reuse the active runtime of this session for the next segment (otherwise an existing session is refused)"
    sb.add_argument("--detach", action="store_true", help="long job from colab_job.json: stage inputs (sha256 checked on the VM), start the entry in the background, return. One member per call (--arm)")
    sb.add_argument("--gpu", help=f"accelerator, one of {ACCELERATORS}; must be allowed by the job file (T4 is refused when it lists T4 as forbidden)")
    sb.add_argument("--entry-args", help="extra arguments appended to the entry command, e.g. '--stop-after-pass 25'")
    sb.add_argument("--input", action="append", default=[], metavar="NAME=PATH", help="local file for a colab_job.json input that has no fixed path (built files)")
    sb.add_argument("--resume-from", type=Path, help="folder of an earlier pull; its resume_files go to a new VM before the entry starts")
    rt.add_argument("--keep-running", action="store_true", help="pull but never stop the runtime; the destination may be reused: only changed files (by sha256) are fetched")
    rt.add_argument("--wait", type=float, metavar="HOURS", help="poll every 5 min until the entry stops running, then pull; a finished or failed job is pulled and its runtime stopped")
    return {"stop": _cmd_stop}


def _ready(args, exp_rel: str) -> bool:
    """A clean git worktree with a committed experiment.json: what is uploaded is what is recorded."""
    return _git_clean_head(args.repo_root) is not None and subprocess.run(
        ["git", "-C", str(args.repo_root), "ls-files", "--error-unmatch", "--", f"{exp_rel}/experiment.json"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False).returncode == 0


def _tracked_files(args, exp_rel: str, exp_dir: Path) -> list[str] | None:
    ls = subprocess.run(["git", "-C", str(args.repo_root), "ls-files", "-z", "--", exp_rel],
                        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    tracked = [t for t in ls.stdout.split("\0") if t]
    ok = ls.returncode == 0 and tracked and _no_reparse_between(args.repo_root, exp_dir) and all(
        (args.repo_root / t).is_file() and _no_reparse_between(args.repo_root, args.repo_root / t)
        and not _has_protected_path(args.repo_root / t) for t in tracked)
    return tracked if ok else None


def _choose_account(cfg: dict, min_cu: float = 0.0) -> str | None:
    """Fill cfg['account'] (auto-pick, or check the named one); returns an error text, or None when the account is readable and has min_cu left."""
    scan = _bridge("accounts", {"bridge_timeout": 180})
    rows = scan.get("accounts") or [] if scan.get("ok") else []
    auto = cfg["account"] in ("", "auto")
    row = pick_account(rows) if auto else next((r for r in rows if r["id"] == cfg["account"]), None)
    if row is None or row.get("error") or row.get("balance") is None:
        return f"no readable Colab account{' to auto-pick' if auto else ' ' + cfg['account']}: {scan.get('error') or 'all accounts unreadable'}"[:300]
    if row["balance"] < min_cu:
        return f"account {row['id']} has {row['balance']} CU, below the job's cap of {min_cu}"
    cfg["account"] = row["id"]
    return None


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    if args.detach:
        return _detach_submit(args, exp_rel, exp_dir, arm_ids)
    job = exp_dir.name
    cfg = _colab_cfg(spec, exp_rel, job, args)
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "job": job, "arms": arm_ids, "receipt": None,
                      "next": f"CONFIRM_COLAB -> submit --experiment {exp_rel} --execute"}, 0)
    blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "job": job, "arms": arm_ids, "receipt": None, "next": msg}, 1)
    if not _ready(args, exp_rel):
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
    if (tracked := _tracked_files(args, exp_rel, exp_dir)) is None:
        return blocked("tracked experiment files must be regular, non-protected files with no symlinks/junctions")
    lor = Path(cfg["local_output_root"]) if cfg["local_output_root"] else None
    if lor and lor.exists() and any(lor.iterdir()):
        return blocked("local_output_root must be new or empty")
    staging = None
    if lor:
        lor.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=str(lor.parent), prefix=".colab-submit-")) / "out"
    if cfg["account"] in ("", "auto") and (why := _choose_account(cfg)):  # pick before uploading; the receipt and every later verb keep this account
        return blocked(why)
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
    receipt = _receipt(cfg["session"], {"job": job, "bridge": out, "remote_root": cfg["remote_root"], "session": cfg["session"], "account": cfg["account"]})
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


def _burn(out: dict) -> str:
    ccu = out.get("ccu") or {}
    return f"CU balance {ccu.get('balance')}, burn {ccu['rate_hourly']:.2f}/hr" if ccu.get("rate_hourly") is not None else "CU unknown"


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    unknown = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
    if args.remote and (job := _load_job(exp_dir)):
        return _detach_status(args, exp_rel, exp_dir, job, arm_ids)
    if args.remote:
        cfg = _bind_account(_colab_cfg(spec, exp_rel, exp_dir.name, args))
        out = _bridge("status", {"account": cfg["account"], "session": cfg["session"], "remote_root": cfg["remote_root"],
                                 "arms": arm_ids, "timeout": 120})
        if not out.get("ok"):
            return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown, "next": f"remote status failed: {out.get('error', '')}"[:300]}, 1)
        burn = _burn(out)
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
    if job := _load_job(exp_dir):
        return _detach_retrieve(args, exp_rel, exp_dir, job, arm_ids, dest)
    arms = {aid: {"files": 0, "bytes": 0} for aid in arm_ids}
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": arms,
                      "next": f"retrieve --experiment {exp_rel} --destination {dest} --execute"}, 0)
    base_blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": msg}, 1)
    if dest.exists() and any(dest.iterdir()):
        return base_blocked("destination must be new or empty")
    cfg = _bind_account(_colab_cfg(spec, exp_rel, exp_dir.name, args))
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
    return run_adapter(__doc__, _cmd_submit, _cmd_status, _cmd_retrieve, argv, extend=_extend)

if __name__ == "__main__":
    raise SystemExit(main())
