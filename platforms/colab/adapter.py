"""Colab platform adapter (subprocess JSON contract). Dry run and local status run in the caller's Python with no network;
remote verbs re-exec this file (hidden ``_bridge`` verb) under the colab-monitor plugin's own Python, which owns the Colab client.

submit, stop, retrieve and status --remote read experiments/<q>/colab_job.json, one --arm per call:
  format "molgap-colab-job-spec-v1"; members {arm: {config, session, account (id or "auto"), accounts[], cu_cap, remote_root, from_members}};
  entry   command run with cwd remote_root; {arm} {gpu} {config} {remote_root} are filled in; no other {..} or <..> may remain
  gpu {preferred, fallback[], forbidden[], high_mem}; packages[]; code[] repo paths: `git archive` of the submitted commit, unpacked in
          remote_root; a later segment (--resume, --resume-from, retry) reuses that commit
  accounts[] id or label prefixes limit the pick (member or job); cu_cap (member; else budget_cu.per_member_cap): CU the account must hold
  from_members {"<dir>": ["<arm>", "<path under that arm's watch pull>"]} -> {remote_root}/extras/<dir>/, only once that arm's watch is COMPLETE
  inputs_outward[] {name, local, bytes?, sha256?, remote}: sent in 16 MiB pieces, sha256 checked on the VM (--input NAME=PATH sets a built file)
  setup[] shell commands after the upload; verify[] {path, sha256} checked after setup; remote paths start with /content/ ({remote_root} allowed)
  outputs[] paths below remote_root pulled by retrieve ({arm} allowed; required); resume_files[] sent by --resume-from DIR
The entry runs in a background wrapper; <remote_root>/.job/ holds job.log, exit_code and a heartbeat. Exit 0 plus completion.json is COMPLETE,
2 or PAUSED.json is PAUSED; a heartbeat dead for 10 minutes, any other exit or FAILED.json is FAILED. An unpolled VM keeps burning CU.
submit states: SUBMITTED; NO_CAPACITY (card refused, no idle readable account: retry); FAILED (start failed: the runtime is kept and the next
submit reuses it; stopped from the 3rd failure in a row); RECONCILE (a runtime may exist: poll, do not resubmit); BLOCKED (configuration).
status --remote adds LOST (the session's account was asked and holds no such runtime); UNKNOWN means it could not be told.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import random
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import SAFE_ID, _count_arm_files, _emit, _find_arm_dir, _fold, _git_clean_head, _has_protected_path, _is_reparse, _no_reparse_between, _read_arm_state, command_starts_nothing, run_adapter, TAIL_SHARD, tail_holdout_file, tail_holdout_token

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
ACCOUNT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]{0,127}$")
REFUSED = ("412", "503", "Service Unavailable", "TooManyAssignments", "暂无")  # create_runtime messages that mean "no card now"
LIVE = ("STARTING", "RUNNING", "KEPT", "RECONCILE", "START_FAILED")  # receipt states that may still have a runtime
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


def _refused(path: Path) -> bool:
    """Protected roles and the tail-holdout shards never leave this machine."""
    return _has_protected_path(path) or bool(TAIL_SHARD.search(path.as_posix()))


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
        if val not in ("", "auto") and not (ACCOUNT_ID if key == "account" else SAFE_ID).fullmatch(val):
            raise ValueError(f"{key} must be a registered id or prefix (no spaces): {val!r}")
        cfg[key] = val
    cfg["accelerator"] = gpu or cfg["accelerator"]
    return cfg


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


def _unnamed(synced: dict, assignments: list) -> list[str]:
    """GPU/TPU runtimes on the account that no local session names: one of them may be ours."""
    known = {getattr(s, "endpoint", None) for s in synced.values()}
    return [a.endpoint for a in assignments if a.endpoint not in known and a.accelerator.value != "NONE"]


def _start(engine, p: dict) -> dict:
    """Detached start: create or reuse the runtime, stage code and inputs (sha256 checked on the VM), launch the entry, return.
    A failed start keeps the runtime (the upload resumes on it) until the 3rd failure in a row."""
    root, name, acct = p["remote_root"], p["session"], p["account"]
    out, before = {"ok": False, "state": "FAILED", "created": False, "kept": False, "stopped": False, "staged": {}}, None
    try:
        synced, assigned = engine.sync_sessions(account=acct)
        if name in synced:
            seen = _vm(engine, p, "probe", root=root) if p["reuse"] else None
            if seen is None or seen["running"] or (seen["launched"] and not p["resume"]):  # never relaunch over unpulled results
                out["state"] = "RECONCILE"
                raise RuntimeError("a runtime with this session already exists and its job ran or runs: poll, pull or stop it")
        else:
            before = {a.endpoint for a in assigned}
            engine.create_runtime(accelerator=p["accelerator"], name=name, high_mem=p["high_mem"], packages=[], account=acct)
            out["created"] = True
        engine.upload_file(p["local_dir"], f"{root}/{p['exp_rel']}", session=name, auto_create=False, account=acct)
        for it in p["inputs"]:
            out["staged"][it["name"]] = _put_file(engine, p, Path(it["local"]), it["remote"], it["sha256"])
        # packages go here, not to create_runtime: it only warns on a failed install and a reused runtime skips it
        pip = ["pip install -q " + " ".join(map(shlex.quote, p["packages"]))] if p["packages"] else []
        unpack = [f"tar -xzf {shlex.quote(t)} -C {shlex.quote(root)}" for t in p.get("unpack", [])]
        for cmd in [*pip, *unpack, *p["setup"]]:
            if not engine.run_shell(cmd, session=name, auto_create=False, timeout=p["timeout"], cwd=root, account=acct).get("ok"):
                raise RuntimeError(f"setup command failed: {cmd[:100]}")
        for v in p["verify"]:
            if _vm(engine, p, "sha", path=v["path"]) != v["sha256"]:
                raise RuntimeError(f"sha256 mismatch on the VM: {v['path']}")
        try:
            out.update(_vm(engine, p, "launch", root=root, cmd=p["entry"]))
        except Exception:
            if not _vm(engine, p, "probe", root=root)["running"]:
                raise
            out["ok"] = True  # only the reply was lost: the job runs
        if not out["ok"]:
            out["state"] = "RECONCILE"  # another entry is running there
    except Exception as exc:
        out["error"] = str(exc)[:300]
    if out["ok"]:
        return {**out, "state": "SUBMITTED"}
    try:
        synced, assigned = engine.sync_sessions(account=acct)
        if name in synced and out["state"] != "RECONCILE":
            out["kept"] = True
            if p["auto_stop"] and p["fails"] >= 2:
                engine.stop_runtime(name, account=acct)
                out.update(kept=False, stopped=True)
        elif name not in synced and before is not None and not out["created"]:  # create_runtime itself raised
            if set(_unnamed(synced, assigned)) - before:
                out["state"] = "RECONCILE"
            elif any(word in out.get("error", "") for word in REFUSED):
                out["state"] = "NO_CAPACITY"
    except Exception as exc:  # cannot tell, so assume it still bills
        out.update(kept=True, stop_error=str(exc)[:200])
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
    known = plugin_settings.list_registered_accounts(plugin_settings.load_settings())
    if acct and not any(a["id"] == acct for a in known):  # --account may be a prefix of an id or label
        hits = [a["id"] for a in known if a["id"].startswith(acct) or str(a.get("label") or "").startswith(acct)]
        if len(hits) != 1:
            return {"ok": False, "error": f"--account matches {len(hits)} connected accounts"}
        acct = payload["account"] = hits[0]
    if op == "status":  # strictly read-only: never creates a runtime
        synced, assignments = engine.sync_sessions(account=acct)
        out = {"ok": True, "active": sess in synced, "assignments": len(assignments), "unnamed": len(_unnamed(synced, assignments)), "ccu": None}
        try:
            creds, _, _ = auth_adapter.load_credentials_for_account(acct)
            from google.auth.transport.requests import AuthorizedSession
            raw = auth_adapter.fetch_raw_ccu_info(AuthorizedSession(creds), timeout=6.0)
            out["ccu"] = {"balance": round(float(raw.get("currentBalance", 0.0)), 2),
                          "rate_hourly": round(float(raw.get("consumptionRateHourly", 0.0)), 2)}
        except Exception as exc:
            out["ccu_error"] = str(exc)[:200]
        if out["active"]:
            out["probe"] = _vm(engine, payload, "probe", root=root, dirs=payload["dirs"])
        return out
    if op == "stop":  # STOPPED only when we stopped it, or the account holds nothing that could be it
        synced, assignments = engine.sync_sessions(account=acct)
        if sess in synced:
            engine.stop_runtime(sess, account=acct)
            return {"ok": True, "stopped": True}
        return {"ok": True, "stopped": not _unnamed(synced, assignments)}
    return {"start": _start, "pull": _pull}[op](engine, payload)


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


def _receipt_read(session: str) -> dict:
    path = _receipt_path(session)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _receipt(session: str, payload: dict) -> str | None:
    path = _receipt_path(session)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if _is_reparse(path.parent) or _is_reparse(path):
        return None
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return str(path)


def _watch_state(job_name: str, arm: str) -> tuple[dict, Path]:
    """(state of platforms/watch.py for one arm, its pull directory)."""
    root = Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")) / "watch"
    try:
        state = json.loads((root / f"{job_name}.{arm}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    return state, root / "pull" / f"{job_name}.{arm}"


# --- the job file: colab_job.json ---------------------------------------------------------
# The job file replaces experiment.json's contract block (strict spec validation only applies to documents with schema_version or
# contract, so a v1 scientific experiment.json can stay as it is). It names the members (arms), inputs to stage, the entry and the outputs.

def _load_job(exp_dir: Path) -> dict:
    path = exp_dir / "colab_job.json"
    if not path.is_file() or _is_reparse(path):
        raise ValueError(f"no experiments/{exp_dir.name}/colab_job.json: every Colab verb except the local status reads it (keys: adapter.py --help)")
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
    cfg = _overrides({"job": job_name, "arm": arm, "account": str(member.get("account") or ""), "session": str(member.get("session") or f"molgap-{job_name}-{arm}"[:60]),
                      "remote_root": _clean_remote(member.get("remote_root") or f"/content/molgap_runs/{job_name}/{arm}", "remote_root"),
                      "accelerator": "", "high_mem": bool(g.get("high_mem", False)), "packages": list(job.get("packages") or []),
                      "auto_stop": bool(job.get("auto_stop", True)), "timeout": int(job.get("setup_timeout", 1800))}, args)
    forbidden = [str(x).upper() for x in g.get("forbidden", [])]
    allowed = [str(x).upper() for x in [g.get("preferred", "A100"), *g.get("fallback", [])]]
    cfg["gpus"] = [a for a in allowed if a not in forbidden]
    cfg["accelerator"] = cfg["accelerator"] or next(iter(cfg["gpus"]), allowed[0])
    if cfg["accelerator"] not in cfg["gpus"]:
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
    for into, (arm, rel) in (job["members"][cfg["arm"]].get("from_members") or {}).items():
        state, pulled = _watch_state(cfg["job"], arm)
        if arm not in job["members"] or not _safe_rel(into.rstrip("/")) or not _safe_rel(rel):
            raise ValueError(f"from_members: unknown arm or unclean path: {into!r}: {arm}, {rel}")
        if not (state.get("done") and state.get("state") == "COMPLETE"):
            raise ValueError(f"from_members: the watch of arm {arm} is not COMPLETE")
        src = pulled / rel
        files = sorted(f for f in src.rglob("*") if f.is_file()) if src.is_dir() else [src]
        if not files or not _no_reparse_between(pulled, src):
            raise ValueError(f"from_members: nothing plain to send at {src}")
        for f in files:
            tail = f.relative_to(src).as_posix() if src.is_dir() else f.name
            wanted.append((f"{arm}:{rel}:{tail}", f, None, None, f"{cfg['remote_root']}/extras/{into.rstrip('/')}/{tail}"))
    items = []
    for name, local, sha, nbytes, remote in wanted:
        if not local:
            raise ValueError(f"input {name} has no local path: build it and pass --input {name}=PATH")
        path = Path(local) if Path(local).is_absolute() else args.repo_root / local
        if not path.is_file() or _is_reparse(path) or _refused(path) or tail_holdout_file(path):
            raise ValueError(f"input {name} is not a plain, unprotected file: {path}")
        digest = _sha256(path)
        if (sha and sha != digest) or (nbytes is not None and nbytes != path.stat().st_size):
            raise ValueError(f"input {name}: {path} does not match the sha256/bytes in colab_job.json")
        items.append({"name": name, "local": str(path), "remote": _clean_remote(remote, f"input {name} remote"), "sha256": digest, "bytes": path.stat().st_size})
    return items


def _code_bundle(paths: list, cfg: dict, args, commit: str) -> dict:
    """git archive of exactly one commit, kept beside the receipt so that every later segment sends the same bytes."""
    if bad := [r for r in paths if not _safe_rel(r) or r.startswith("-") or _refused(args.repo_root / r)]:
        raise ValueError(f"code takes clean, unprotected repo-relative paths: {bad}")
    out = _receipt_path(cfg["session"]).with_name(f"{cfg['session']}.{commit[:12]}.tar.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.is_file():
        tmp = out.with_suffix(".tmp")
        done = subprocess.run(["git", "-C", str(args.repo_root), "-c", "core.autocrlf=false", "archive", "--format=tar.gz", "-o", str(tmp), commit, "--", *paths],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if done.returncode != 0:
            raise ValueError(f"git archive of code failed: {done.stderr[-200:]}")
        os.replace(tmp, out)
    with tarfile.open(out) as tar:
        if bad := [n for n in tar.getnames() if TAIL_SHARD.search(n)]:
            raise ValueError(f"code holds tail-holdout shards: {bad[:3]}")
    return {"name": "code_bundle_git", "local": str(out), "remote": f"{cfg['remote_root']}/code_{commit[:12]}.tar.gz", "sha256": _sha256(out), "bytes": out.stat().st_size}


def _job_state(pr: dict) -> str:
    names, rc = set(pr.get("names") or []), pr.get("exit_code")
    if pr.get("running"):
        return "RUNNING"
    if rc not in (None, 0, 2) or names & set(FAIL_MARKERS):
        return "FAILED"
    if rc == 2 and not any(n in (*PAUSE_MARKERS, "completion.json") or n.endswith((".pt", ".pth", ".ckpt")) for n in names):
        return "FAILED"  # argparse exits 2 on a wrong argument: nothing was saved, so nothing is paused
    if rc == 2 or names & set(PAUSE_MARKERS):  # a stale completion.json never outranks a pause
        return "PAUSED"
    if rc is None:  # never launched, or the wrapper died without an exit code; a young heartbeat may only be late
        return "FAILED" if pr.get("launched") is False or (pr.get("alive_age") or 0) > 600 else "UNKNOWN"
    return "COMPLETE" if rc == 0 and "completion.json" in names else "FAILED"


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


def _burn(out: dict) -> str:
    ccu = out.get("ccu") or {}
    return f"CU balance {ccu.get('balance')}, burn {ccu['rate_hourly']:.2f}/hr" if ccu.get("rate_hourly") is not None else "CU unknown"


def _choose_account(cfg: dict, prefixes: list, need: float, old: dict, resume_only: bool) -> tuple[str, str] | None:
    """Fill cfg['account'] (and reuse); None, or (state, why). A runtime of this session is found before anything is created."""
    scan = _bridge("accounts", {"bridge_timeout": 180})
    if not scan.get("ok"):
        return "NO_CAPACITY", f"account scan failed: {scan.get('error')}"[:300]
    rows, session = scan.get("accounts") or [], cfg["session"]
    for r in rows:
        for x in r.get("active") or []:
            if x["name"] == session:
                if not (cfg["resume"] or old.get("state") == "KEPT"):
                    return "RECONCILE", f"a runtime named {session} already exists on {r['id']}: poll it, or stop it first"
                cfg.update(account=r["id"], reuse=True, accelerator=x["accelerator"] if x["accelerator"] in ACCELERATORS else "CPU")
                return None
    if old.get("state") in LIVE and old.get("account"):  # no second runtime until the first account shows it is gone
        held = next((r for r in rows if r["id"] == old["account"]), None)
        if held is None or held.get("error"):
            return "NO_CAPACITY", f"cannot confirm that {old['account']} no longer runs {session}"
        if any(x["name"].startswith("web-") and x["accelerator"] != "NONE" for x in held.get("active") or []):
            return "RECONCILE", f"{old['account']} holds an unnamed runtime that may be {session}: check it in Colab"
    if resume_only:
        return "BLOCKED", f"--resume found no runtime named {session}: pass --resume-from DIR to continue on a new one"
    named = cfg["account"] if cfg["account"] not in ("", "auto") else ""
    if named:
        prefixes, rows = [named], [r for r in rows if r["id"] == named] or rows
    if prefixes:
        rows = [r for r in rows if any(str(r["id"]).startswith(x) or str(r.get("label") or "").startswith(x) for x in prefixes)]
        if not rows:
            return "BLOCKED", f"no connected account starts with {prefixes}"
    readable = [r for r in rows if not r.get("error") and r.get("balance") is not None]
    rich = [r for r in readable if r["balance"] >= need]
    if readable and len(readable) == len(rows) and not rich:
        return "BLOCKED", f"no account holds the {need:g} CU this job still needs"
    free = [r for r in rich if not r.get("active")]
    if not free:
        return "NO_CAPACITY", "no idle readable account that can pay"
    cfg["account"] = random.choice(free)["id"]  # random: a retry must not stick to an account that keeps being refused
    return None


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    if not args.execute and not (exp_dir / "colab_job.json").is_file():  # the shared dry run; --execute is BLOCKED
        return _emit({"ok": True, "state": "DRY_RUN", "job": exp_dir.name, "arms": arm_ids, "receipt": None, "next": f"{exp_rel}/colab_job.json is needed before --execute (keys: adapter.py --help)"}, 0)
    job = _load_job(exp_dir)
    cfg = _job_cfg(job, exp_dir.name, arm_ids, args)
    root, arm, session = cfg["remote_root"], cfg["arm"], cfg["session"]
    member, old = job["members"][arm], _receipt_read(session)
    cfg.update(resume=bool(args.resume), reuse=False)
    view = {"job": exp_dir.name, "arms": [arm], "session": session, "gpus": cfg["gpus"]}
    reply = lambda state, nxt, **more: _emit({"ok": state in ("DRY_RUN", "SUBMITTED"), "state": state, **view, "gpu": cfg["accelerator"],
                                             "account": cfg["account"] or "auto", "receipt": None, **more, "next": nxt}, 0 if state in ("DRY_RUN", "SUBMITTED") else 1)
    inputs = _job_inputs(job, cfg, args)  # every local check comes before the first account is asked
    if args.execute:
        if not _ready(args, exp_rel):
            return reply("BLOCKED", "commit experiment.json and run --execute from a clean git worktree")
        if (tracked := _tracked_files(args, exp_rel, exp_dir)) is None:
            return reply("BLOCKED", "tracked experiment files must be regular, non-protected files with no symlinks/junctions")
        if _receipt_path(session) is None:
            return reply("BLOCKED", "MOLGAP_ARTIFACT_ROOT is not a usable directory: without receipts a runtime could be lost")
        need = float(member.get("cu_cap", (job.get("budget_cu") or {}).get("per_member_cap", 0)))
        need = max(need - float(_watch_state(exp_dir.name, arm)[0].get("cu_used") or 0), 0)  # a later segment needs only what is left
        if why := _choose_account(cfg, list(member.get("accounts") or job.get("accounts") or []), need, old, args.resume and not args.resume_from):
            return reply(*why)
    fill = {"remote_root": root, "arm": arm, "gpu": cfg["accelerator"], "config": str(member.get("config", ""))}
    entry = _fmt(job["entry"], **fill)
    if re.search(r"\{\w+\}|<[\w|. -]+>", entry):
        raise ValueError(f"entry still has an unfilled placeholder: {entry}")
    entry += "".join(" " + shlex.quote(t) for t in shlex.split(args.entry_args or ""))
    if problem := command_starts_nothing(shlex.split(entry), args.repo_root):
        raise ValueError(problem)
    if bad := tail_holdout_token(re.findall(r"""[^\s'"]+""", " ".join([entry, *(_fmt(c, **fill) for c in job.get("setup", []))])), args.repo_root):
        raise ValueError(f"{bad!r} reaches the tail holdout (rows 3,250,000..3,378,605, shards 0065-0067): never train on it or upload it")
    view.update(entry=entry, inputs={i["name"]: {"bytes": i["bytes"], "sha256": i["sha256"]} for i in inputs}, code=job.get("code") or [])
    if not args.execute:
        return reply("DRY_RUN", f"submit --experiment {exp_rel} --arm {arm} --execute")
    later = args.resume or args.resume_from or old.get("state") in LIVE
    commit = (old.get("commit") if later else None) or _git_clean_head(args.repo_root)
    unpack = []
    if job.get("code"):
        bundle = _code_bundle(job["code"], cfg, args, commit)
        inputs, unpack = [*inputs, bundle], [bundle["remote"]]
    mine = {"job": exp_dir.name, "arm": arm, "session": session, "account": cfg["account"], "remote_root": root, "gpu": cfg["accelerator"],
            "entry": entry, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "fails": int(old.get("fails") or 0),
            "inputs": {i["name"]: i["sha256"] for i in inputs},
            "from_commits": {a: _receipt_read(job["members"][a].get("session") or f"molgap-{exp_dir.name}-{a}"[:60]).get("commit")
                             for a, _ in (member.get("from_members") or {}).values()}}
    receipt = _receipt(session, {**mine, "state": "STARTING"})  # written first: a killed parent still leaves the account and session
    clean = Path(tempfile.mkdtemp(prefix=".colab-upload-"))
    try:
        for t in tracked:
            (clean / t).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.repo_root / t, clean / t)
        out = _bridge("start", {**cfg, "entry": entry, "inputs": inputs, "unpack": unpack, "fails": mine["fails"], "local_dir": str(clean / exp_rel),
                                "exp_rel": exp_rel, "setup": [_fmt(c, **fill) for c in job.get("setup", [])], "bridge_timeout": 8 * 3600,
                                "verify": [{"path": _clean_remote(_fmt(v["path"], **fill), "verify path"), "sha256": v["sha256"]} for v in job.get("verify", [])]})
    finally:
        shutil.rmtree(clean, ignore_errors=True)
    state = out.get("state") or "RECONCILE"  # no answer: the VM may exist and may be running
    saved = {"SUBMITTED": "RUNNING", "RECONCILE": "RECONCILE", "NO_CAPACITY": "NONE"}.get(state, "KEPT" if out.get("kept") else "STOPPED")
    fails = 0 if state == "SUBMITTED" else mine["fails"] + (state == "FAILED")
    _receipt(session, {**mine, "state": saved, "fails": fails, "bridge": out})
    status = f"status --experiment {exp_rel} --arm {arm} --remote"  # no stop after a start: the runtime keeps training
    why = str(out.get("error", ""))[:300]
    if out.get("kept"):
        why = f"runtime {session} kept and STILL BILLING (failed start {fails}): submit again to reuse it, or stop. {why}"
    return reply(state, status if state == "SUBMITTED" else (f"{status}; do not resubmit. {why}" if state == "RECONCILE" else why), receipt=receipt)


def _bound(job: dict, exp_dir: Path, arm_ids: list[str], args) -> tuple[dict, dict]:
    """(cfg, receipt) for a later verb: --account, else the receipt's account, else the job file's."""
    cfg = _job_cfg(job, exp_dir.name, arm_ids, args)
    old = _receipt_read(cfg["session"])
    if not args.account and old.get("account"):
        cfg["account"] = old["account"]
    cfg["account"] = "" if cfg["account"] == "auto" else cfg["account"]
    return cfg, old


def _state_of(probe: dict, old: dict) -> str:
    state = _job_state(probe)
    return "UNKNOWN" if state == "FAILED" and probe.get("launched") is False and old.get("state") == "STARTING" else state


def _stop(cfg: dict, old: dict) -> bool:
    stopped = bool(cfg["account"]) and bool(_bridge("stop", {"account": cfg["account"], "session": cfg["session"], "timeout": 120}).get("stopped"))
    if stopped and old:
        _receipt(cfg["session"], {**old, "state": "STOPPED"})
    return stopped


def _remote_status(args, exp_rel: str, exp_dir: Path, arm_ids: list[str]) -> int:
    cfg, old = _bound(_load_job(exp_dir), exp_dir, arm_ids, args)
    arm, session = cfg["arm"], cfg["session"]
    reply = lambda state, nxt, ok=True, mk=None, **more: _emit({"ok": ok, "state": state, "arms": {arm: {"state": state, "marker": f"colab:{session}/{mk}" if mk else f"colab:{session}", "reason": None}},
                                                            **more, "next": nxt}, 0 if ok else 1)
    if not cfg["account"]:
        return reply("UNKNOWN", "no receipt and no --account: cannot tell which account to ask")
    out = _bridge("status", {"account": cfg["account"], "session": session, "remote_root": cfg["remote_root"], "dirs": cfg["dirs"], "timeout": 600})
    if not out.get("ok"):
        return reply("UNKNOWN", f"remote status failed: {out.get('error', '')}"[:300], False)
    burn = _burn(out)
    if not out.get("active"):
        state = "UNKNOWN" if out.get("unnamed") else "LOST"
        return reply(state, f"no runtime named {session} ({out.get('assignments', 0)} other assignments, {out.get('unnamed', 0)} unnamed; {burn})", active=False)
    pr = out.get("probe") or {}
    state = _state_of(pr, old)
    nxt = {"RUNNING": f"retrieve --keep-running pulls a copy; {burn}", "PAUSED": f"retrieve --keep-running, then submit --resume to run the next segment; {burn}"}.get(state, f"retrieve --experiment {exp_rel} --arm {arm} (pulls and stops); {burn}")
    return reply(state, nxt, mk=next((n for n in MARKERS if n in (pr.get("names") or [])), None), detail={k: pr.get(k) for k in ("exit_code", "gpu", "free_gb", "alive_age", "log_tail")})


def _cmd_retrieve(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    dest = Path(args.destination)
    if _has_protected_path(dest):
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": {}, "next": ""}, 2)
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "root": str(dest), "arms": {a: {"files": 0, "bytes": 0} for a in ([args.arm] if args.arm else arm_ids)},
                      "next": f"retrieve --experiment {exp_rel} --destination {dest} --execute"}, 0)
    cfg, old = _bound(_load_job(exp_dir), exp_dir, arm_ids, args)
    arm, session = cfg["arm"], cfg["session"]
    arms = {arm: {"files": 0, "bytes": 0}}
    blocked = lambda msg: _emit({"ok": False, "state": "BLOCKED", "root": str(dest), "arms": arms, "next": msg}, 1)
    if not cfg["account"]:
        return blocked("no receipt and no --account: cannot tell which account holds the runtime")
    ask = {"account": cfg["account"], "session": session, "remote_root": cfg["remote_root"], "dirs": cfg["dirs"], "rels": cfg["rels"], "outputs": cfg["outputs"], "timeout": 600}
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
    state = _state_of(out["probe"], old)
    if state == "COMPLETE" and out.get("missing"):  # never destroy the only copy of results the job file declared
        return _emit({"ok": False, "state": "BLOCKED", "root": str(dest.resolve()), "arms": _count_arm_files(dest, [arm]), "job_state": state, "missing": out["missing"],
                      "next": f"declared outputs missing on the VM: {out['missing']}; runtime {session} left running: inspect it, then stop it"}, 1)
    note = f"runtime {session} left running (job {state}); the stop verb ends it" if not args.keep_running else ""
    stopped = False
    if cfg["auto_stop"] and not args.keep_running and state in ("COMPLETE", "FAILED") and not out["torn"]:  # stop only after a clean pull of a finished job
        stopped = _stop(cfg, old)
        note = "" if stopped else f"RETRIEVED but runtime {session} not stopped; stop it to end CU burn"
    return _emit({"ok": True, "state": "RETRIEVED", "root": str(dest.resolve()), "arms": _count_arm_files(dest, [arm]), "job_state": state, "stopped": stopped,
                  "pulled": len(out["got"]), "skipped": out["skipped"], "torn": out["torn"], "next": note}, 0)


def _cmd_stop(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    cfg, old = _bound(_load_job(exp_dir), exp_dir, arm_ids, args)
    if not args.execute:
        return _emit({"ok": True, "state": "DRY_RUN", "session": cfg["session"], "next": f"stop --experiment {exp_rel} --arm {cfg['arm']} --execute (anything not pulled is lost)"}, 0)
    stopped = _stop(cfg, old)
    why = f"runtime {cfg['session']} may still burn CU" + ("" if cfg["account"] else ": no receipt, pass --account")
    return _emit({"ok": stopped, "state": "STOPPED" if stopped else "RECONCILE", "session": cfg["session"], "next": "" if stopped else why}, 0 if stopped else 1)


def _extend(sub, parsers) -> dict:
    stop = parsers["stop"] = sub.add_parser("stop", help="stop a runtime; files not pulled yet are lost")
    stop.add_argument("--experiment", required=True)
    stop.add_argument("--repo-root", type=Path, required=True)
    stop.add_argument("--execute", action="store_true")
    for p in parsers.values():
        p.add_argument("--arm", help="colab_job.json member to act on (needed when the job file has several)")
        p.add_argument("--session", help="runtime name; default is the member's session in colab_job.json. Receipts are keyed by it")
        p.add_argument("--account", help="plugin account id, or a prefix of an id or label; default: the session's receipt, else the job file, else an idle account that can pay")
    sb, rt = parsers["submit"], parsers["retrieve"]
    helps = {"resume": "reuse this session's runtime for the next segment; BLOCKED when it is gone (then use --resume-from)",
             "allow_idle_gpu": "accepted for the shared command line; no effect on Colab", "cpu_test": "accepted for the shared command line; no effect on Colab"}
    for action in sb._actions:
        action.help = helps.get(action.dest, action.help)
    sb.add_argument("--detach", action="store_true", help="accepted, no effect: every submit starts the entry in the background and returns")
    sb.add_argument("--gpu", help=f"accelerator, one of {ACCELERATORS}; must be allowed by the job file")
    sb.add_argument("--entry-args", help="extra arguments appended to the entry command, e.g. '--stop-after-pass 25'")
    sb.add_argument("--input", action="append", default=[], metavar="NAME=PATH", help="local file for a colab_job.json input that has no fixed path (built files)")
    sb.add_argument("--resume-from", type=Path, help="folder of an earlier pull; its resume_files go to the runtime before the entry starts")
    rt.add_argument("--keep-running", action="store_true", help="pull but never stop the runtime; the destination may be reused: only changed files (by sha256) are fetched")
    return {"stop": _cmd_stop}


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    unknown = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
    if args.remote:
        return _remote_status(args, exp_rel, exp_dir, arm_ids)
    base = args.retrieved_root if args.retrieved_root else exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown,
                      "next": "retrieved_root must not contain symlinks/junctions or protected markers"}, 1)
    arms = {aid: _read_arm_state(_find_arm_dir(base, aid, len(arm_ids)), args.repo_root) for aid in arm_ids}
    state = _fold(arms)
    return _emit({"ok": True, "state": state, "arms": arms,
                  "next": f"retrieve --experiment {exp_rel}" if state in {"COMPLETE", "PAUSED"} else ""}, 0)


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
