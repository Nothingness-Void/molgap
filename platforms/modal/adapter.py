"""Modal platform adapter (submit / status / retrieve): one arm on one GPU per job. Dry run is the default and needs no SDK or network.

experiment.json carries a "modal" block; every key has a default except the dataset sources:
  {"account": "molgap", "gpu": "T4", "cpu": 2, "memory_gib": 8, "timeout_s": 1800, "max_attempts": 3, "max_cost_usd": 1.0,
   "lanes": {"<arm>": "experiments/<q>/<arm>/arm.json"},     # or contract.arms.<arm>.{entry,config}
   "datasets": {"fixed": {"ref": "name-on-the-volume", "local_dir": "D:/...", "files": ["manifest.json", "train.pt"]}}}
The lane file is the arm.json of the Kaggle pair route (entry, args, env, pythonpath, extra_source_files,
resume.required_files); args may use {out} {arm_out} {wall_seconds} {ready_file} {source} {source_commit} {dataset:alias}.

A job that failed before its first checkpoint may be submitted again (without --resume).
"account" is a Modal profile listed in platform.json (one workspace each, so two jobs may run at once, one per account).
submit --execute needs a committed clean checkout and that account's "monthly_cap_usd", which stays null until the user
has confirmed its budget on modal.com. It refuses a second submission; --resume continues a PAUSED or FAILED job
from its checkpoint with the same commit. status --remote asks Modal; retrieve --execute downloads and verifies every file.
Receipts: <MOLGAP_ARTIFACT_ROOT, default D:/molgap-artifacts>/modal_receipts/<job>.json. Remote verbs re-run this file (hidden
`_bridge` verb) under the Modal client's Python (MOLGAP_MODAL_PYTHON, default ~/.modal-client) with the account's profile."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from adapter_core import (SAFE_ID, _emit, _find_arm_dir, _fold, _git_clean_head, _has_protected_path, _is_reparse,  # noqa: E402
                          _read_arm_state, command_starts_nothing, run_adapter, tail_holdout_token)

GPUS = {"T4": "t4", "L4": "l4", "L40S": "l40s", "A100-40GB": "a100_40gb", "A100-80GB": "a100_80gb"}  # gpu -> rate key
LIMITS = {"cpu": (2, 1, 8), "memory_gib": (8, 1, 64), "timeout_s": (1800, 60, 86400), "max_attempts": (3, 1, 10),
          "max_cost_usd": (1.0, 0.01, 30)}  # default, lowest, highest
LANE_KEYS = {"arm_id", "entry", "args", "env", "pythonpath", "extra_source_files", "resume",
             "data_preset", "datasets", "compare_key", "est_hours", "pip_packages"}  # the last five are Kaggle's: not used here
TAIL_SHARDS = ("shard_0065", "shard_0066", "shard_0067")


def _clean_rel(text: str) -> str:
    text = str(text).replace("\\", "/")
    if not text or text.startswith("/") or ":" in text or any(part in ("", ".", "..") for part in text.split("/")):
        raise ValueError(f"not a clean relative path: {text!r}")
    return text


def _accounts() -> dict:
    return json.loads((HERE / "platform.json").read_text(encoding="utf-8"))["accounts"]


def _config(spec: dict) -> dict:
    block = spec.get("modal") or {}
    cfg = {"gpu": block.get("gpu", "T4"), "datasets": block.get("datasets") or {}, "lanes": block.get("lanes") or {}}
    cfg["account"] = block.get("account", "molgap")
    if cfg["account"] not in _accounts():
        raise ValueError(f"modal.account must be one of {sorted(_accounts())}")
    if cfg["gpu"] not in GPUS:
        raise ValueError(f"modal.gpu must be one card of {sorted(GPUS)}")
    for key, (default, low, high) in LIMITS.items():
        cfg[key] = block.get(key, default)
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not low <= cfg[key] <= high:
            raise ValueError(f"modal.{key} must be a number in [{low}, {high}]")
    for alias, ds in cfg["datasets"].items():
        if not SAFE_ID.fullmatch(alias) or not SAFE_ID.fullmatch(str(ds.get("ref"))) or not ds.get("files"):
            raise ValueError(f"modal.datasets.{alias} needs ref, local_dir and a files list")
        for name in ds["files"]:
            if _has_protected_path(Path(ds.get("local_dir") or "") / _clean_rel(name)) or any(s in name for s in TAIL_SHARDS):
                raise ValueError(f"modal.datasets.{alias}: protected data {name!r}")
    return cfg


def _lane(repo: Path, spec: dict, cfg: dict, arm: str) -> dict:
    path = cfg["lanes"].get(arm)
    if path:
        lane = json.loads((repo / _clean_rel(path)).read_text(encoding="utf-8"))
        if set(lane) - LANE_KEYS:
            raise ValueError(f"{path}: lane keys not supported on Modal: {sorted(set(lane) - LANE_KEYS)}")
    else:
        contract = ((spec.get("contract") or {}).get("arms") or {}).get(arm)
        if not contract:
            raise ValueError(f"arm {arm}: add modal.lanes.{arm} or contract.arms.{arm}")
        lane = {"entry": contract["entry"], "args": ["--config", contract["config"]], "extra_source_files": [contract["config"]]}
    return {"entry": _clean_rel(lane["entry"]), "args": [str(a) for a in lane.get("args", [])],
            "env": {k: str(v) for k, v in (lane.get("env") or {}).items()},
            "pythonpath": [_clean_rel(p) for p in lane.get("pythonpath", [])],
            "extra_source_files": [_clean_rel(p) for p in lane.get("extra_source_files", [])],
            "required_files": (lane.get("resume") or {}).get("required_files", ["last_checkpoint.pt", "train_log.jsonl"])}


def _receipt_path(job_id: str) -> Path:
    return Path(os.environ.get("MOLGAP_ARTIFACT_ROOT", "D:/molgap-artifacts")) / "modal_receipts" / f"{job_id}.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _job_id(spec: dict, arm: str) -> str:
    job_id = f"{spec.get('logical_run_id')}.{arm}"
    if not SAFE_ID.fullmatch(job_id):
        raise ValueError(f"logical_run_id and arm_id must make a safe job id: {job_id!r}")
    return job_id


def _bridge(op: str, payload: dict, account: str) -> dict:
    """Run one remote operation under the Modal client's Python; always returns a dict with `ok`."""
    python = os.environ.get("MOLGAP_MODAL_PYTHON") or str(Path.home() / ".modal-client/Scripts/python.exe")
    try:
        proc = subprocess.run([python, "-I", str(Path(__file__).resolve()), "_bridge", op], input=json.dumps(payload),
                              capture_output=True, text=True, encoding="utf-8", errors="replace", check=False, timeout=3600,
                              env={**os.environ, "MODAL_PROFILE": account})
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return {"ok": False, "error": f"bridge failed: {type(exc).__name__}: {exc}"[:300]}


def _cmd_submit(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    cfg = _config(spec)
    lanes = {arm: _lane(args.repo_root, spec, cfg, arm) for arm in arm_ids if cfg["lanes"] or args.execute}
    reply = lambda ok, state, text, receipt=None, **more: _emit({"ok": ok, "state": state, "job": spec.get("logical_run_id"), "arms": arm_ids,
                                                                 "receipt": receipt, "next": text, **more}, 0 if ok else 1)
    if not args.execute:
        total = (spec.get("modal") or {}).get("max_total_usd", cfg["max_cost_usd"])  # watch.py: all launches of this job
        return reply(True, "DRY_RUN", f"submit --experiment {exp_rel} --execute" + (" --resume" if args.resume else ""),
                     worst=cfg["max_cost_usd"], cap=total)
    cap = _accounts()[cfg["account"]].get("monthly_cap_usd")
    if not cap:
        return reply(False, "BLOCKED", f"monthly_cap_usd of {cfg['account']} is null: the user must confirm its budget on modal.com/settings/usage first")
    if len(arm_ids) != 1:
        return reply(False, "BLOCKED", "Modal runs one arm per experiment (one card, no concurrent spend)")
    commit = _git_clean_head(args.repo_root)
    if commit is None:
        return reply(False, "BLOCKED", "commit first: --execute needs a clean checkout")
    arm = arm_ids[0]
    lane, job_id = lanes[arm], _job_id(spec, arm)
    path = _receipt_path(job_id)
    old = _load(path)
    if old and not old.get("call_id"):
        return reply(False, "BLOCKED", f"an earlier submission is unconfirmed: check the Modal dashboard, then delete {path}", str(path))
    if old and not args.resume:  # only a job that failed before its first checkpoint may be submitted again
        state, out, pending, _ = _remote_state(old, job_id)
        if pending or state != "FAILED" or "last_checkpoint.pt" in (out.get("manifest") or {}).get("files", {}):
            return reply(False, "BLOCKED", f"already submitted ({state}): status --experiment {exp_rel} --remote, or --resume", str(path))
    if args.resume:
        if not old or old["source_commit"] != commit or old["config"]["account"] != cfg["account"]:
            return reply(False, "BLOCKED", "resume needs this job's receipt, the same commit and the same account", str(path))
        state, out, pending, why = _remote_state(old, job_id)
        if pending:  # still running, queued, winding down, or Modal did not answer: ask again later
            return reply(False, "NO_CAPACITY", f"the earlier call is not finished ({state}) {why}".strip(), str(path))
        if state not in ("PAUSED", "FAILED"):
            return reply(False, "BLOCKED", f"only a finished PAUSED or FAILED job resumes; it is {state} {why}".strip(), str(path))
    resume = bool(args.resume)
    if resume and state == "FAILED":  # its own manifest without a checkpoint: nothing to continue, so start clean
        ended = out.get("manifest") or {}
        resume = ended.get("launch_id") != old["launch_id"] or "last_checkpoint.pt" in ended.get("files", {})
    job = {"job_id": job_id, "launch_id": uuid.uuid4().hex, "resume": resume, "source_commit": commit,
           "attempt_id": spec.get("attempt_id"), "timeout_s": cfg["timeout_s"], "max_attempts": cfg["max_attempts"],
           "datasets": {alias: ds["ref"] for alias, ds in cfg["datasets"].items()},
           **{k: lane[k] for k in ("entry", "args", "env", "pythonpath", "required_files")}}
    wanted = ["src", "platforms/modal/worker.py", exp_rel, lane["entry"], *lane["extra_source_files"], *lane["pythonpath"]]
    if any(_has_protected_path(args.repo_root / p) or any(s in p for s in TAIL_SHARDS) for p in wanted):
        return reply(False, "BLOCKED", "protected or tail data among the source files")
    if problem := command_starts_nothing([lane["entry"]], args.repo_root):
        return reply(False, "BLOCKED", problem)
    if bad := tail_holdout_token([*lane["args"], *(f"{k}={v}" for k, v in lane["env"].items())], args.repo_root):
        return reply(False, "BLOCKED", f"{bad!r} reaches the tail holdout: never train on it")
    with tempfile.TemporaryDirectory(prefix="molgap-modal-") as tmp:
        tar = Path(tmp) / "source.tar"
        done = subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(args.repo_root), "archive", "--format=tar",
                               "-o", str(tar), "HEAD", "--", *dict.fromkeys(wanted)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if done.returncode != 0:
            return reply(False, "BLOCKED", f"source archive failed: {done.stderr.strip()[-200:]}")
        # The intent is on disk before the spawn: an unanswered submit is reconciled by hand, never repeated.
        intent = {"job_id": job_id, "state": "SUBMIT_UNKNOWN", "launch_id": job["launch_id"], "source_commit": commit, "config": cfg}
        _save(path, intent)
        out = _bridge("submit", {"job": job, "config": cfg, "cap_usd": cap, "source_tar": str(tar),
                                 "others": [r["call_id"] for p in path.parent.glob("*.json") if p != path and (r := _load(p)).get("call_id")
                                            and r["config"]["account"] == cfg["account"]]}, cfg["account"])
    if out.get("ok"):
        _save(path, {**intent, "state": "SUBMITTED", "call_id": out["call_id"], "worst_usd": out["worst_usd"]})
        return reply(True, "SUBMITTED", f"status --experiment {exp_rel} --remote", str(path))
    if out.get("spawned") is False:  # the bridge says nothing was started
        _save(path, old) if old else path.unlink()
        why = str(out.get("error"))[:300]  # busy account: NO_CAPACITY; a refused config: BLOCKED; anything else may pass: FAILED
        busy, refused = "still queued or running" in why, why.startswith("ValueError")
        return reply(False, "NO_CAPACITY" if busy else "BLOCKED" if refused else "FAILED", why)
    return reply(False, "SUBMIT_UNKNOWN", f"check the Modal dashboard before deleting {path}: {out.get('error')}"[:400], str(path))


def _remote_state(receipt: dict, job_id: str) -> tuple[str, dict, bool, str]:
    """(state of the newest launch, bridge reply, whether its call is still queued or running, why)."""
    if not receipt.get("call_id"):
        return "UNKNOWN", {}, False, "no confirmed submission"
    out = _bridge("status", {"job_id": job_id, "call_id": receipt["call_id"]}, receipt["config"]["account"])
    if not out.get("ok"):
        return "UNKNOWN", out, True, str(out.get("error"))
    launch, manifest, result = receipt["launch_id"], out.get("manifest") or {}, out.get("result") or {}
    if manifest.get("launch_id") == launch:
        return manifest["state"], out, out["pending"], manifest.get("reason", "")
    if out["pending"]:
        running = (out.get("progress") or {}).get("launch_id") == launch
        return ("RUNNING" if running else "UNKNOWN"), out, True, "" if running else "queued or starting"
    return "FAILED", out, False, str(result.get("reason") or out.get("call_error") or "the call ended without a record")


def _cmd_status(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    unknown = {a: {"state": "UNKNOWN", "marker": None, "reason": None} for a in arm_ids}
    if args.remote:
        cfg_arm = arm_ids[0]
        job_id = _job_id(spec, cfg_arm)
        receipt = _load(_receipt_path(job_id))
        state, out, _, why = _remote_state(receipt, job_id)
        arms = {**unknown, cfg_arm: {"state": state, "marker": f"modal:{receipt.get('call_id')}", "reason": why or None}}
        progress, gpu = out.get("progress") or {}, (out.get("manifest") or {}).get("gpu")
        return _emit({"ok": bool(out.get("ok")), "state": _fold(arms), "arms": arms, "progress": out.get("progress"), "gpu": gpu,
                      "detail": {"log_tail": progress.get("last_row"), "gpu": gpu or progress.get("gpu")},
                      "next": why or (f"retrieve --experiment {exp_rel} --destination <new dir> --execute"
                                      if state in ("COMPLETE", "PAUSED", "FAILED") else "")}, 0 if out.get("ok") else 1)
    base = args.retrieved_root or exp_dir
    if (args.retrieved_root and _has_protected_path(base)) or _is_reparse(base):
        return _emit({"ok": False, "state": "UNKNOWN", "arms": unknown, "next": "unsafe retrieved_root"}, 1)
    arms = {a: _read_arm_state(_find_arm_dir(base, a, len(arm_ids)), args.repo_root) for a in arm_ids}
    return _emit({"ok": True, "state": _fold(arms), "arms": arms, "next": "status --remote asks Modal"}, 0)


def _cmd_retrieve(args, exp_rel: str, exp_dir: Path, spec: dict, arm_ids: list[str]) -> int:
    dest = Path(args.destination)
    reply = lambda ok, state, arms, text, code=None, **more: _emit({"ok": ok, "state": state, "root": str(dest), "arms": arms,
                                                                    "next": text, **more}, (0 if ok else 1) if code is None else code)
    if _has_protected_path(dest):
        return reply(False, "BLOCKED", {}, "protected destination", 2)
    empty = {a: {"files": 0, "bytes": 0} for a in arm_ids}
    if not args.execute:
        return reply(True, "DRY_RUN", empty, f"retrieve --experiment {exp_rel} --destination {dest} --execute")
    if dest.exists() and any(dest.iterdir()):
        return reply(False, "BLOCKED", empty, "destination must be new or empty")
    arm = arm_ids[0]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dest.parent), prefix=".modal-retrieve-") as tmp:
        staged = Path(tmp) / "out"
        job_id = _job_id(spec, arm)
        account = (_load(_receipt_path(job_id)).get("config") or _config(spec))["account"]
        out = _bridge("retrieve", {"job_id": job_id, "staging": str(staged / arm)}, account)
        if not out.get("ok"):
            return reply(False, "BLOCKED", empty, str(out.get("error"))[:300])
        sys.path.insert(0, str(HERE))
        from worker import mismatches
        record = json.loads((staged / arm / "modal_files.json").read_text(encoding="utf-8"))
        files = record["files"]
        if bad := mismatches(staged / arm, files):
            return reply(False, "BLOCKED", empty, f"download does not match the remote manifest: {bad}")
        if dest.exists():
            dest.rmdir()
        os.rename(staged, dest)
    return reply(True, "RETRIEVED", {arm: {"files": len(files), "bytes": sum(f["bytes"] for f in files.values())}}, "",
                 torn=[], job_state=record.get("state"))


# --- Modal client Python only ----------------------------------------------------------------

def _poll(modal, call_id: str) -> dict:
    try:
        return {"pending": False, "result": modal.FunctionCall.from_id(call_id).get(timeout=0)}
    except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError) as exc:
        return {"pending": False, "call_error": type(exc).__name__}
    except (TimeoutError, modal.exception.TimeoutError):
        return {"pending": True}
    except (ConnectionError, socket.gaierror, modal.exception.ConnectionError, modal.exception.AuthError,
            modal.exception.InternalError, modal.exception.ServiceError):  # not OSError: get() re-raises the job's own errors
        raise  # our side of the line failed: the job's state is unknown, not FAILED
    except Exception as exc:  # the input itself failed; the job directory still holds its checkpoint
        return {"pending": False, "call_error": f"{type(exc).__name__}: {exc}"[:200]}


def _run_bridge_op(op: str, p: dict) -> dict:
    import modal
    sys.path.insert(0, str(HERE))
    import remote

    def read(volume, name: str) -> bytes | None:
        try:
            return b"".join(volume.read_file(name))
        except (FileNotFoundError, modal.exception.NotFoundError):
            return None

    if op == "status":
        rows = {key: read(remote.jobs, f"{p['job_id']}/{name}") for key, name in
                (("manifest", "modal_files.json"), ("progress", "progress.json"))}
        return {"ok": True, **{k: json.loads(v) if v else None for k, v in rows.items()}, **_poll(modal, p["call_id"])}
    if op == "billing":
        return {"ok": True, "month_usd": float(modal.Workspace.from_context().billing.summary().metered_cost)}
    if op == "retrieve":
        target = Path(p["staging"])
        raw = read(remote.jobs, f"{p['job_id']}/modal_files.json")
        if raw is None:
            return {"ok": False, "error": "no modal_files.json: the segment has not ended by itself"}
        target.mkdir(parents=True)
        (target / "modal_files.json").write_bytes(raw)
        for name in json.loads(raw)["files"]:
            local = target / _clean_rel(name)
            local.parent.mkdir(parents=True, exist_ok=True)
            with open(local, "wb") as stream:
                remote.jobs.read_file_into_fileobj(f"{p['job_id']}/out/{name}", stream)
        return {"ok": True}
    # submit: everything before `spawn` starts nothing
    job, cfg = p["job"], p["config"]
    spawned = False
    try:
        if any(_poll(modal, call)["pending"] for call in p["others"]):
            raise ValueError("another job of this account is still queued or running")
        billing = modal.Workspace.from_context().billing
        rates, month = billing.rates(), float(billing.summary().metered_cost)
        hourly = (float(rates["gpu_hour_cost_" + GPUS[cfg["gpu"]]]) + cfg["cpu"] * float(rates["cpu_hour_cost"])
                  + cfg["memory_gib"] * float(rates["mem_gib_hour_cost"]))
        worst = round(hourly * cfg["timeout_s"] / 3600, 4)
        if worst > cfg["max_cost_usd"] or month + worst > p["cap_usd"]:
            raise ValueError(f"cost limit: worst case ${worst}, this month ${month:.2f}, job limit ${cfg['max_cost_usd']}, cap ${p['cap_usd']}")
        remote.app.deploy()
        for alias, ds in cfg["datasets"].items():
            try:
                have = {Path(e.path).name: e.size for e in remote.data.listdir(ds["ref"], recursive=True)}
            except (FileNotFoundError, modal.exception.NotFoundError):
                have = {}
            want = {Path(n).name: (Path(ds["local_dir"]) / n).stat().st_size for n in ds["files"]}
            if not have:
                with remote.data.batch_upload() as batch:
                    for name in ds["files"]:
                        batch.put_file(Path(ds["local_dir"]) / name, f"{ds['ref']}/{name}")
            elif have != want:
                raise ValueError(f"dataset {ds['ref']} on the volume differs from {alias}'s files; use a new ref")
        with remote.jobs.batch_upload(force=True) as batch:
            batch.put_file(p["source_tar"], f"{job['job_id']}/source.tar")
        memory = int(cfg["memory_gib"] * 1024)
        function = modal.Function.from_name(remote.APP, remote.FUNCTION).with_options(
            gpu=cfg["gpu"], cpu=(cfg["cpu"], cfg["cpu"]), memory=(memory, memory), timeout=int(cfg["timeout_s"]))
        spawned = True
        return {"ok": True, "call_id": function.spawn(job).object_id, "worst_usd": worst}
    except Exception as exc:
        return {"ok": False, "spawned": spawned, "error": f"{type(exc).__name__}: {exc}"[:300]}


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "_bridge":  # internal: runs under the Modal client's Python
        real, sys.stdout = sys.stdout, sys.stderr
        try:
            result = _run_bridge_op(argv[1], json.loads(sys.stdin.read()))
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        sys.stdout = real
        return _emit(result, 0)
    return run_adapter(__doc__, _cmd_submit, _cmd_status, _cmd_retrieve, argv)


if __name__ == "__main__":
    raise SystemExit(main())
