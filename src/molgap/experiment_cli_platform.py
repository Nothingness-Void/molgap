"""Platform verbs (whoami, submit, status, retrieve): thin calls into each platform adapter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

from . import platform_registry as _reg
from .common.io import _safe_local
from .common.spec import require
from .common.wire import canonical_json
from .experiment_spec import ExperimentSpec


# Cleanup scopes of platforms/local/reclaim_storage.py: keep in step with its EPHEMERAL_DIR_* tuples.
_EPHEMERAL_PREFIXES = ("verify_work", "smoke", "pre_pi_fix", "frozen_init_rehearsal", "rehearsal", "resume_dataset",
                       "interrupted-", "scratch", "source_roundtrip", "mirror-dev")


_EPHEMERAL_SUFFIXES = ("-roundtrip", "-error-output")


_VERDICT_OUTCOMES = {  # RML trajectory outcomes (schemas.TRAJECTORY_OUTCOMES) a verdict may close with; ACTIVE never
    "KEEP": frozenset({"POSITIVE_UNDER_CONTRACT", "READY_FOR_DESKTOP", "INFRASTRUCTURE_ONLY", "CLOSED"}),
    "STOP": frozenset({"NEGATIVE_UNDER_CONTRACT", "POSITIVE_BELOW_GATE", "STOP_FOR_COST", "NO_TRAIN", "DUPLICATE_EVIDENCE",
                       "INFRASTRUCTURE_ONLY", "CLOSED"}),
    "INCONCLUSIVE": frozenset({"INCONCLUSIVE"})}


def fold_job_state(arms: dict[str, dict | str]) -> str:
    """Fold per-arm states into one job state: UNKNOWN > RUNNING > PAUSED > TERMINAL."""
    states = [v.get("state") if isinstance(v, dict) else v for v in arms.values()]
    if not states or "UNKNOWN" in states:
        return "UNKNOWN"
    for target in ("RUNNING", "PAUSED"):
        if target in states:
            return target
    return "TERMINAL" if all(s in {"COMPLETE", "FAILED"} for s in states) else "UNKNOWN"


def _local_gpu_preflight(probe=None, device_count: int = 1) -> tuple[bool, dict]:
    import subprocess
    need = max(1, int(device_count))
    try:
        if probe is not None:
            raw = probe()
            readings = [raw] if (isinstance(raw, tuple) and len(raw) == 2 and not isinstance(raw[0], (tuple, list))) else list(raw)
        else:
            proc = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, encoding="utf-8", errors="strict", check=False, timeout=10)
            if proc.returncode != 0 or not proc.stdout.strip():
                return False, {"available": False, "error": f"nvidia_smi_rc_{proc.returncode}"}
            readings = [tuple(float(p.strip()) for p in ln.split(",")) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        require(not any((len(r) != 2 for r in readings)), "malformed_gpu_row")
        checked = [(float(u), float(m)) for u, m in readings[:need]]
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired, ValueError, TypeError) as exc:
        return False, {"available": False, "error": type(exc).__name__}
    if len(checked) < need:
        return False, {"available": True, "devices": len(readings), "required": need}
    ok = all(util < 50.0 and free_mib >= 4608.0 for util, free_mib in checked)
    return ok, {"available": True, "util_pct": checked[0][0], "free_mib": checked[0][1], "devices": len(readings)}


def _cmd_whoami(repo_root: Path, profile: Path) -> tuple[dict, int]:
    import ctypes, shutil
    from .local_storage import TIER1_LOW_DISK_WARN_GB
    free = {d: round(shutil.disk_usage(d + ":/").free / (1 << 30), 2) for d in ("C", "D", "G") if Path(d + ":/").exists()}
    g_fs = None
    if sys.platform == "win32" and Path("G:\\").exists():
        buf = ctypes.create_unicode_buffer(64)
        g_fs = buf.value if ctypes.windll.kernel32.GetVolumeInformationW("G:\\", None, 0, None, None, None, buf, 64) else None
    _, gpu = _local_gpu_preflight()
    adapters = sorted(n for n in _reg.all_platforms(repo_root) if _adapter_path(repo_root, n, False) is not None)
    low = free.get("D", TIER1_LOW_DISK_WARN_GB) < TIER1_LOW_DISK_WARN_GB
    return {"ok": not low, "state": "LOW_DISK" if low else "OK", "next": "reclaim_storage" if low else "",
            "profile": str(profile) if profile.is_file() else None, "free_gb": free, "g_fs": g_fs,
            "gpu": gpu, "g7_watermark_gb": 60.0, "low_disk_threshold_gb": TIER1_LOW_DISK_WARN_GB, "adapters": adapters}, (1 if low else 0)


def _exp_rel(experiment: str) -> str:
    from .common.spec import _repo_path
    exp_rel = experiment.replace("\\", "/").rstrip("/")
    _repo_path(exp_rel, "experiment", output=True)
    if len(exp_rel.split("/")) != 2: raise ValueError("experiment: expected exact relative path experiments/<q>")
    return exp_rel


def _adapter_path(repo_root: Path, name: str, required: bool = True) -> Path | None:
    found = next((a for r in (repo_root, Path(__file__).resolve().parents[2]) if (a := r / "platforms" / name / "adapter.py").is_file()), None)
    if found or not required: return found
    raise ValueError(f"No adapter found for platform {name!r}")


def _load_validated_spec(repo_root: Path, experiment: str) -> tuple[dict, str, Path]:
    from .common.spec import _identifier
    from .experiment_spec import ExperimentSpec
    if not repo_root.is_dir(): raise ValueError(f"invalid --repo-root: {repo_root} is not an existing directory")
    exp_rel = _exp_rel(experiment)
    exp_root = (repo_root / "experiments").resolve()
    exp_dir = repo_root / exp_rel
    _safe_local(exp_dir)
    if not exp_dir.resolve().is_relative_to(exp_root): raise ValueError("experiment: path escapes experiments/")
    spec_path = exp_dir / "experiment.json"
    if not spec_path.is_file() and (own := next((n for n, d in _reg.all_platforms(repo_root).items() if any((exp_dir / f).is_file() for f in d.get("layout_files", ()))), None)): return {"name": own}, exp_rel, _adapter_path(repo_root, own)
    if not spec_path.is_file():
        raise ValueError(f"{exp_rel} has no experiment.json: " + ("legacy-layout archived evidence, read-only (not submittable; start a modular experiment, see LIFECYCLE_MAP.md)" if exp_dir.is_dir() else "experiment directory not found"))
    _safe_local(spec_path)
    text = spec_path.read_text(encoding="utf-8")
    raw = json.loads(text)
    if isinstance(raw, dict) and "schema_version" not in raw and "contract" not in raw and isinstance(raw.get("format"), str) and isinstance(raw.get("profile"), dict) and isinstance(raw.get("arms"), list) and raw["arms"]:
        pname = raw["profile"].get("platform"); _identifier(pname, "profile.platform")
        for arm in raw["arms"]:
            require(isinstance(arm, dict), "arms: expected object entries")
            _identifier(arm.get("arm_id"), "arm.arm_id")
        plat_info = {"name": pname, "accelerator": str(raw["profile"].get("hardware", "")), "device_count": 1}
    else:
        spec = ExperimentSpec.from_json(text).to_dict()
        if "contract" in spec:
            for aid, cfg in spec["contract"]["arms"].items():
                for key in ("entry", "config"):
                    if not cfg[key].startswith(exp_rel + "/"):
                        raise ValueError(f"contract.arms.{aid}.{key}: must live under {exp_rel}/")
        plat_info = spec["platform"]
    return plat_info, exp_rel, _adapter_path(repo_root, plat_info["name"])


def _run_adapter(adapter: Path, verb: str, repo_root: Path, exp_rel: str, extra: list[str]) -> tuple[dict, int]:
    import os, subprocess
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, str(adapter), verb, "--experiment", exp_rel, "--repo-root", str(repo_root), *extra],
                          capture_output=True, env=env, check=False)
    try:
        stdout = proc.stdout.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Adapter {adapter.parent.name} emitted non-UTF-8 stdout") from exc
    lines = stdout.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise RuntimeError(f"Adapter {adapter.parent.name} emitted {len(lines)} stdout lines (rc={proc.returncode})")
    data = json.loads(lines[0])
    if (not isinstance(data, dict) or not isinstance(data.get("ok"), bool)
            or not isinstance(data.get("state"), str) or not isinstance(data.get("next"), str)
            or ((proc.returncode == 0) is not data["ok"])):
        raise RuntimeError(f"Adapter {adapter.parent.name} (exit {proc.returncode}): reply needs ok, state, next, and exit 0 only when ok: {str(data)[:300]}")
    return data, proc.returncode


def _terminal_reason(repo_root: Path, exp_rel: str, adapter: Path) -> str | None:
    try: spec = json.loads((repo_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    except (ValueError, OSError): return None
    try: arms = _run_adapter(adapter, "status", repo_root, exp_rel, [])[0].get("arms")
    except (RuntimeError, ValueError, OSError): arms = None
    want = [a["arm_id"] for a in spec.get("arms", []) if isinstance(a, dict) and a.get("arm_id")]
    if isinstance(arms, dict) and arms and (not want or set(want) <= set(arms)) and all((arms[k].get("state") if isinstance(arms[k], dict) else arms[k]) == "COMPLETE" for k in (want or arms)): return "every arm is COMPLETE"
    return "RML already finalized this experiment" if any(_rml_is_finalized(repo_root, exp_rel, spec, v) for v in _VERDICT_OUTCOMES) else None


def _cmd_submit(args) -> tuple[dict, int]:
    if args.dry_run and args.execute: raise ValueError("--dry-run and --execute are exclusive")
    plat, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    if reason := _terminal_reason(args.repo_root, exp_rel, adapter): return {"ok": False, "state": "TERMINAL", "reason": reason, "next": "none: experiment is finished; use status or retrieve, or open a new experiments/<q> to rerun"}, 1
    local = args.execute and _reg.flag(plat["name"], "local_gpu", args.repo_root)  # only a local job needs this machine's card
    if local and str(plat.get("accelerator", "")).lower() != "cpu":
        ok_gpu, gpu = _local_gpu_preflight(device_count=int(plat.get("device_count", 1)))
        if not ok_gpu and "util_pct" not in gpu:  # a busy card is not a refusal: the local scheduler queues the job until it is free
            return {"ok": False, "state": "BLOCKED", "reason": "too_few_gpus" if gpu.get("available") else "gpu_probe_failed", "gpu": gpu, "next": ""}, 1
    return _run_adapter(adapter, "submit", args.repo_root, exp_rel, (["--execute"] if args.execute else []) + (["--allow-idle-gpu"] if args.allow_idle_gpu else []) + (["--resume"] if args.resume else []) + (["--cpu-test"] if args.cpu_test else []))


def _cmd_status(args) -> tuple[dict, int]:
    _, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    extra = (["--remote"] if args.remote else []) + (["--retrieved-root", str(args.retrieved_root)] if args.retrieved_root else [])
    data, code = _run_adapter(adapter, "status", args.repo_root, exp_rel, extra)
    if isinstance(data.get("arms"), dict): data["state"] = fold_job_state(data["arms"])
    return data, code


def _rml_env(repo_root: Path, **extra: str) -> dict:
    import os
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **extra}
    if (repo_root / "src").is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_root / "src"), env.get("PYTHONPATH")]))
    return env


def _rml_baseline_lines(repo_root: Path) -> list[str]:
    import subprocess
    proc = subprocess.run([sys.executable, "-m", "molgap.research_memory", "--repo-root", str(repo_root), "lookup", "--compact"],
                          capture_output=True, env=_rml_env(repo_root), check=False)
    if proc.returncode != 0:
        return []
    return [ln for ln in proc.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()][:5]


def _refuse_protected(path: Path) -> Path:
    """Name check (lexical and resolved) before any read; also rejects links and traversal."""
    from .common.spec import PROTECTED_ROLES
    path = Path(path).absolute()
    _safe_local(path)
    prefixes = (*PROTECTED_ROLES, "tail_holdout", "official_valid")
    if any(part.lower().startswith(prefixes) for candidate in (path, path.resolve()) for part in candidate.parts):
        raise ValueError(f"Refusing protected-role path: {path}")
    return path


def build_evidence_pack(repo_root: Path, exp_rel: str, retrieved_root: Path, spec: dict) -> dict:
    """Read-only summary of retrieved arms; every pointer stays inside retrieved_root and is name-checked first."""
    import os
    from .research_memory import saved_analysis
    from .research_memory.paths import file_digest
    checked, root = 0, _refuse_protected(retrieved_root).resolve()

    def guarded(path: Path) -> Path:
        nonlocal checked
        checked += 1
        path = _refuse_protected(path)
        require(path.resolve().is_relative_to(root), f"Refusing path outside the retrieved root: {path}")
        return path

    def record(path: Path):
        path = guarded(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    contract_arms = (spec.get("contract") or {}).get("arms") or {}
    spec_arms = [a for a in spec.get("arms", []) if isinstance(a, dict) and isinstance(a.get("arm_id"), str)]
    arms, predictions, missing = {}, {}, []
    for entry in spec_arms:
        aid = entry["arm_id"]
        row = arms[aid] = {"state": "UNKNOWN", "reason": None, "wall_seconds": None, "saved_pred_mae_meV": None,
                           "log_best_dev_mae": None, "curve": None, "final_weight": None}
        arm_dir = next((d for d in (guarded(root / aid), guarded(root / "experiment" / aid)) if d.is_dir()), None)
        if arm_dir is None:
            if len(spec_arms) != 1: missing.append(aid); continue
            arm_dir = root
        outputs = {"predictions": "development_predictions.pt", "metrics": "train_log.jsonl",
                   "final_weight": "selected_model.pt", **(contract_arms.get(aid, {}).get("outputs") or {})}
        events = []
        for name in ("completion.json", "output_manifest.json", "completion_manifest.json"):
            if (rec := record(arm_dir / name)) is not None:
                st_raw = str(rec.get("status") or ((rec.get("progress") or {}).get("status") if isinstance(rec.get("progress"), dict) else "") or "").upper()
                st = "COMPLETE" if st_raw in {"COMPLETE", "COMPLETED", "OK"} else ("FAILED" if st_raw in {"FAILED", "ERROR"} else None)
                wall = rec.get("wall_seconds")
                if wall is None and isinstance(rec.get("costs"), list):
                    wall = next((c.get("value") for c in rec["costs"] if isinstance(c, dict) and c.get("metric") == "wall_seconds"), None)
                if st: events.append(((arm_dir / name).stat().st_mtime, 2, st, None, wall))
        for name in ("pause_receipt.json", "PAUSED.json"):
            if (rec := record(arm_dir / name)) is not None:
                events.append(((arm_dir / name).stat().st_mtime, 1, "PAUSED", rec.get("reason"), None))
        if events:
            _, _, row["state"], row["reason"], row["wall_seconds"] = max(events, key=lambda item: (item[0], item[1]))
        log = guarded(arm_dir / outputs["metrics"])
        if log.is_file():
            row["curve"] = {"path": str(log), "digest": file_digest(log)}
            try:
                from .training_logging import _log_summary
                best = {k: v["min"] for k, v in _log_summary(log)["best"].items() if k.startswith(("dev_", "val_", "development_", "best_development_")) and "mae" in k.lower() and "train" not in k.lower()}
                if best: key = min(best, key=best.get); row["log_best_dev_mae"] = {"key": key, "value": best[key], "unit": "eV" if key.endswith("_eV") else "as_logged"}
            except (ValueError, KeyError, OSError): pass
        if row["log_best_dev_mae"] is None and aid not in contract_arms and (ct := record(arm_dir / "canonical_trace.json")) is not None:
            if row["curve"] is None: row["curve"] = {"path": str(arm_dir / "canonical_trace.json"), "digest": file_digest(arm_dir / "canonical_trace.json")}
            obs = ct.get("observations") if isinstance(ct.get("observations"), list) else []
            sem = ct.get("metric_semantics") if isinstance(ct.get("metric_semantics"), dict) else {}
            for k in ("ema_dev_metric", "live_dev_metric"):
                vals = [float(o[k]) for o in obs if isinstance(o, dict) and isinstance(o.get(k), (int, float))]
                if vals:
                    ent = sem.get(k) if isinstance(sem.get(k), dict) else {}
                    row["log_best_dev_mae"] = {"key": k, "value": min(vals), "unit": str(ent.get("unit") or "as_logged")}; break
        if (weight := guarded(arm_dir / outputs["final_weight"])).is_file():
            row["final_weight"] = {"path": str(weight), "digest": file_digest(weight)}
        if (pred := guarded(arm_dir / outputs["predictions"])).is_file(): predictions[aid] = pred
    ids = [a["arm_id"] for a in spec_arms]
    refs, cands = [a["arm_id"] for a in spec_arms if a.get("scientific_role") == "reference"], [a["arm_id"] for a in spec_arms if a.get("scientific_role") == "candidate"]
    if not refs or not cands: refs, cands = ids[:1], ids[1:2]
    pairs, pairs_out, note = [(c, refs[0]) for c in cands if c in predictions and refs[0] in predictions], None, None
    if missing: note = "arm directories missing under the retrieved root: " + ",".join(missing)
    elif len({os.path.normcase(str(p.resolve())) for p in predictions.values()}) != len(predictions): note = "arm prediction paths collide on this filesystem"
    elif len(predictions) < 2 or not pairs: note = "fewer than two arms with readable predictions or no reference/candidate pair"
    else:
        try:
            result = saved_analysis.run("summary", predictions, role_id="internal_development", pairs=pairs)["results"]
            pairs_out = result["pairs"]
            for aid, mae in result["singles_meV"].items(): arms[aid]["saved_pred_mae_meV"] = mae
        except Exception as exc: note = f"{type(exc).__name__}: {exc}"
    for aid, pred in [(a, p) for a, p in predictions.items() if arms[a]["saved_pred_mae_meV"] is None]:  # not scored above
        try:
            import torch
            raw_p = torch.load(pred, map_location="cpu", weights_only=True)
            diff = raw_p["prediction_eV"].reshape(-1).double() - raw_p["target_eV"].reshape(-1).double()
            if torch.isfinite(diff).all() and len(diff) == len(raw_p["source_idx"].reshape(-1)): arms[aid]["saved_pred_mae_meV"] = float(diff.abs().mean().item() * 1000.0)
        except Exception as exc: arms[aid]["saved_pred_error"] = f"{type(exc).__name__}: {exc}"
    return {"pack": 1, "experiment": exp_rel, "retrieved_root": str(root), "arms": arms,
            "pairs": pairs_out, "pairs_note": note,
            "rml_baselines": [{"line": ln, "comparable": "unchecked"} for ln in _rml_baseline_lines(Path(repo_root))],
            "protected_paths_checked": checked}


def _cmd_retrieve(args) -> tuple[dict, int]:
    import shutil
    from .local_storage import TIER1_LOW_DISK_WARN_GB
    from .common.io import atomic_json_write, publish_immutable_bytes
    _, exp_rel, adapter = _load_validated_spec(args.repo_root, args.experiment)
    destination = _refuse_protected(args.destination)
    if args.execute:
        volume = destination.resolve()
        while not volume.exists():
            volume = volume.parent
        if shutil.disk_usage(volume).free / (1 << 30) < TIER1_LOW_DISK_WARN_GB:
            return {"ok": False, "state": "BLOCKED", "reason": "low_disk", "next": "reclaim_storage"}, 1
    data, code = _run_adapter(adapter, "retrieve", args.repo_root, exp_rel,
                              ["--destination", str(destination), *(["--execute"] if args.execute else [])])
    if not args.execute or not data["ok"] or data["state"] != "RETRIEVED":
        return data, code
    if not Path(str(data.get("root"))).resolve().is_relative_to(destination.resolve()):
        return {"ok": False, "state": "BLOCKED", "reason": "root_outside_destination", "next": ""}, 1
    if not (args.repo_root / exp_rel / "experiment.json").is_file():  # a spec-only experiment: the run's own completion file says whether it finished
        done = next(iter(Path(data["root"]).glob("*/completion.json")), None)
        status = str((json.loads(done.read_text(encoding="utf-8")) if done else {}).get("status", "")).upper()
        pack = {"experiment": exp_rel, "root": str(data["root"]), "arms": {a: {"state": "COMPLETE" if status in {"COMPLETE", "COMPLETED"} else "PAUSED", **row} for a, row in data["arms"].items()}}
    else:
        spec = json.loads((args.repo_root / exp_rel / "experiment.json").read_text(encoding="utf-8"))
        pack = build_evidence_pack(args.repo_root, exp_rel, Path(data["root"]), spec)
    pending = sorted(a for a, row in pack["arms"].items() if row["state"] not in {"COMPLETE", "FAILED"})
    # Only a terminal run may lock the canonical pack; a paused snapshot stays replaceable.
    name = "evidence_pack_paused.json" if pending else "evidence_pack.json"
    target = Path(data["root"]) / name  # beside the retrieved files, so the git tree stays clean
    if pending:
        atomic_json_write(pack, target)
    else:
        publish_immutable_bytes(target, canonical_json(pack).encode("utf-8"))
    return {"ok": True, "state": "RETRIEVED", "root": data["root"], "arms": data["arms"],
            "evidence_pack": str(target),
            "next": (f"arms not terminal ({','.join(pending)}): resume or wait, then rerun retrieve --execute" if pending else
                     "review evidence_pack.json and give verdict KEEP or STOP")}, 0


def _is_safe(path: Path) -> bool:
    try: _safe_local(path); return True
    except ValueError: return False


def _confined_file(root: Path, rel: str) -> Path | None:
    p, path = Path(rel), root / Path(rel)
    if p.anchor or ".." in p.parts or not _is_safe(path): return None
    return path if path.is_file() and path.resolve().is_relative_to(root.resolve()) else None


def _is_exp_ref(ref, exp_rel: str) -> bool:
    p = Path(ref.replace("\\", "/")) if isinstance(ref, str) and ref else None
    return bool(p and not p.anchor and ".." not in p.parts and p.as_posix().startswith(exp_rel + "/"))


def _rml_is_finalized(repo_root: Path, exp_rel: str, spec: dict, verdict: str) -> bool:
    """Step 1 postcondition: an indexed finalized record names this experiment and agrees with the verdict."""
    if spec.get("small"):  # no research record to finalize
        return True
    index = repo_root / "research_memory/derived/trajectory_index.json"
    if not index.exists():
        return False
    try:
        rows = json.loads(index.read_text(encoding="utf-8"))["trajectories"]
        require(isinstance(rows, list) and all((isinstance(r, dict) for r in rows)), "trajectories")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("malformed research_memory/derived/trajectory_index.json") from exc
    tid, root, found = spec.get("trajectory_id"), repo_root.resolve(), []
    for row in rows:
        rec = str(row.get("record_path", "")).replace("\\", "/")
        p = Path(rec)
        if not rec or p.anchor or ".." in p.parts or "rml_finalized" not in p.parts or not _is_safe(repo_root / p): continue
        try: data = json.loads((repo_root / p).read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if not isinstance(data, dict) or not (repo_root / p).resolve().is_relative_to(root): continue
        rec_tid, decision = data.get("trajectory_id"), data.get("decision") if isinstance(data.get("decision"), dict) else {}
        if not isinstance(rec_tid, str) or not rec_tid or row.get("trajectory_id") not in (None, rec_tid) or (tid and tid != rec_tid): continue
        ref, outcome, row_out = decision.get("decision_ref") or data.get("decision_ref"), decision.get("outcome"), row.get("outcome")
        ref_ok = _is_exp_ref(ref, exp_rel) if ref is not None else bool(rec.startswith(exp_rel + "/") and tid and rec_tid == tid)
        if ref_ok and isinstance(outcome, str) and (row_out is None or row_out == outcome): found.append(outcome)
    specific = [o for o in found if o != "CLOSED"]
    return any(o in _VERDICT_OUTCOMES[verdict] for o in (specific or found))
