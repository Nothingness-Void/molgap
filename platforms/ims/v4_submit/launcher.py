"""Fail-closed IMS V4 staging, submission, and worker launcher."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


BOUNDARY = Path("/lustre/home/users/sm2/chou")
INFRA_ROOT = BOUNDARY / "molgap-v4-submit"
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
WALLTIME = re.compile(r"^(\d{2}):(\d{2}):(\d{2})$")
PAUSED_EXIT = 2  # a train entrypoint that checkpointed and stopped on SIGTERM or its own wall budget
PLACEHOLDERS = {
    "code_root",
    "dataset_root",
    "dataset_manifest",
    "output_root",
    "preflight_output",
    "training_output",
    "source_archive",
    "source_archive_sha256",
    "source_commit",
    "train_wall_s",  # chain mode only: walltime seconds minus WALL_MARGIN_S, so no one types a wall by hand
    "mem_bytes",  # chain mode only: ncpus x MEM_PER_CORE_BYTES, the memory the scheduler gives this job
}
WALL_MARGIN_S = 120
# RCCS manual (jsub page, queue page): memory is proportional to ncpus, 1.875 GB per core for a gpu job, and ncpus/ngpus <= 16.
# The manual never mentions mem=, so chain mode sets none. Decimal GB (the smaller reading) keeps the gate conservative.
MEM_PER_CORE_BYTES = 1_875_000_000
GPU_CORES_PER_GPU = 16
# Named execution policies (chain mode only for the non-default one): the precision each declares. Its worker is platforms/ims/fast_recipe_run.py.
EXECUTION_POLICIES = {"fp32_deterministic": "fp32", "fast_amp_nondeterministic": "amp-fp16"}
POLICY_WORKER = "platforms/ims/fast_recipe_run.py"
# A CPU-only test runtime built in here, because the registry files on IMS are read-only to us. It has no torch, no fixed dataset and no GPU.
CPU_RUNTIME_ID = "ims-cpu-stdlib-v1"
CPU_RUNTIME = {"python": "/lustre/home/users/sm2/chou/molgap/.venv/bin/python", "pythonpath": ["{code_root}/src"], "packages": {},
               "accelerator": None, "queue": "H", "kind": "cpu"}
NO_DATASET = "none"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def require_below(path: Path, root: Path, *, resolve: bool = True) -> Path:
    candidate = path.resolve() if resolve else Path(os.path.abspath(path))
    root = root.resolve()
    if candidate == root or root not in candidate.parents:
        raise RuntimeError(f"Path escapes authorized root: {candidate}")
    return candidate


def walltime_seconds(value: str) -> int:
    match = WALLTIME.fullmatch(value)
    if not match:
        raise ValueError(f"Invalid walltime: {value}")
    hours, minutes, seconds = map(int, match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid walltime: {value}")
    return hours * 3600 + minutes * 60 + seconds


def maintenance_window(now: datetime) -> tuple[datetime, datetime]:
    first = now.replace(day=1, hour=9, minute=0, second=0, microsecond=0)
    first_monday = first + timedelta(days=(7 - first.weekday()) % 7)
    if first_monday <= now:
        next_month = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
        first_monday = next_month + timedelta(days=(7 - next_month.weekday()) % 7)
    return first_monday - timedelta(days=1), first_monday


def maintenance_guard(train_seconds: int, now: datetime | None = None) -> None:
    now = now or datetime.now(ZoneInfo("Asia/Tokyo"))
    protected_start, first_monday = maintenance_window(now)
    projected = now + timedelta(seconds=int(train_seconds * 1.25))
    if now >= protected_start or projected >= first_monday:
        raise RuntimeError(
            "IMS maintenance guard: submission would enter the Sunday/first-Monday window"
        )


def _registry_paths(base: Path) -> tuple[Path, Path]:
    return base / "dataset_registry.json", base / "runtime_registry.json"


def validate_registries(base: Path) -> tuple[dict, dict]:
    dataset_path, runtime_path = _registry_paths(base)
    datasets = load_json(dataset_path)
    runtimes = load_json(runtime_path)
    if datasets.get("boundary") != str(BOUNDARY):
        raise RuntimeError("Dataset registry boundary changed")
    fixed_root = require_below(Path(datasets["fixed_root"]), BOUNDARY)
    acceptance = fixed_root / datasets["acceptance"]["path"]
    if sha256_file(acceptance) != datasets["acceptance"]["sha256"]:
        raise RuntimeError("Fixed dataset acceptance identity changed")
    accepted = load_json(acceptance)
    if accepted.get("status") != "accepted" or not accepted.get("verify_content"):
        raise RuntimeError("Fixed dataset root is not content-accepted")
    for identity, item in datasets["datasets"].items():
        manifest = fixed_root / item["manifest"]
        if sha256_file(manifest) != item["manifest_sha256"]:
            raise RuntimeError(f"Dataset manifest identity changed: {identity}")
        payload = load_json(manifest)
        if payload.get("status") != "complete":
            raise RuntimeError(f"Dataset manifest is incomplete: {identity}")
        if payload.get("identity", {}).get("name") != identity:
            raise RuntimeError(f"Dataset identity mismatch: {identity}")
        for role in (
            "official_validation_role_read",
            "test_dev_role_read",
            "test_challenge_role_read",
        ):
            if payload.get(role) is not False:
                raise RuntimeError(f"Sealed-role flag changed in {identity}: {role}")
    return datasets, with_builtin_runtimes(runtimes)


def with_builtin_runtimes(runtimes: dict) -> dict:
    runtimes["runtimes"].setdefault(CPU_RUNTIME_ID, CPU_RUNTIME)
    return runtimes


def is_cpu(spec: dict, runtimes: dict) -> bool:
    return runtimes["runtimes"].get(spec.get("runtime_id"), {}).get("kind") == "cpu"


def require_policy_worker(spec: dict, code_root: Path) -> None:
    """A non-default execution policy needs its worker in the frozen source; accepting the contract alone would run another precision."""
    if spec.get("contract", {}).get("execution_policy", "fp32_deterministic") != "fp32_deterministic" and not (code_root / POLICY_WORKER).is_file():
        raise RuntimeError(f"Execution policy {spec['contract']['execution_policy']} needs {POLICY_WORKER}, which this source does not contain")


def is_chain(spec: dict) -> bool:
    """Serial chain: one training job runs several recipes in sequence. No preflight job, no afterok dependency."""
    return spec.get("mode") == "serial_chain"


def stage_names(spec: dict) -> tuple[str, ...]:
    return ("train",) if is_chain(spec) else ("preflight", "train")


def cell_environment(spec: dict, output_root: Path) -> dict[str, str]:
    env = spec.get("environment", {})
    if not isinstance(env, dict) or set(env) - {"MOLGAP_CELL_CACHE", "MOLGAP_CELL_WORKERS"}:
        raise RuntimeError("Only the DeMol cell cache and worker environment keys are supported")
    resolved = {}
    if "MOLGAP_CELL_CACHE" in env:
        cache = env["MOLGAP_CELL_CACHE"]
        if not isinstance(cache, str) or not cache.startswith("{output_root}/"):
            raise RuntimeError("MOLGAP_CELL_CACHE must be below {output_root}")
        resolved["MOLGAP_CELL_CACHE"] = str(require_below(output_root / cache.removeprefix("{output_root}/"), output_root))
    if "MOLGAP_CELL_WORKERS" in env:
        workers = env["MOLGAP_CELL_WORKERS"]
        if type(workers) is not int or not 1 <= workers <= spec["resources"]["ncpus"]:
            raise RuntimeError("MOLGAP_CELL_WORKERS must be within the allocated CPU count")
        resolved["MOLGAP_CELL_WORKERS"] = str(workers)
    return resolved


def validate_spec(spec: dict, datasets: dict, runtimes: dict) -> None:
    if spec.get("format") != "molgap-ims-v4-run-v1":
        raise RuntimeError("Unsupported run spec")
    if not RUN_ID.fullmatch(str(spec.get("run_id", ""))):
        raise RuntimeError("Unsafe run_id")
    chain = is_chain(spec)
    if spec.get("mode") not in (None, "serial_chain"):
        raise RuntimeError("Unknown run mode")
    if spec.get("runtime_id") not in runtimes["runtimes"]:
        raise RuntimeError("Unknown runtime identity")
    cpu = is_cpu(spec, runtimes)
    if cpu and chain:
        raise RuntimeError("The CPU runtime runs single-recipe jobs only")
    ids = spec.get("dataset_ids") if chain else [spec.get("dataset_id")]
    known = [NO_DATASET] if cpu else [i for i in (ids if isinstance(ids, list) else []) if i in datasets["datasets"]]
    if chain == ("dataset_id" in spec) or not isinstance(ids, list) or not ids or (ids != known if cpu else len(known) != len(ids)):
        raise RuntimeError("Unknown fixed dataset identity" if not cpu else "The CPU runtime takes dataset_id none")
    source = spec.get("source", {})
    if not COMMIT.fullmatch(str(source.get("commit", ""))):
        raise RuntimeError("Source commit must be a full SHA1")
    if not SHA256.fullmatch(str(source.get("archive_sha256", ""))):
        raise RuntimeError("Source archive SHA256 is invalid")
    contract = spec.get("contract", {})
    policy = contract.get("execution_policy", "fp32_deterministic")
    if cpu:  # a CPU test job has no batch or precision contract, and runs only the stdlib test script
        if "execution_policy" in contract or "precision" in contract or any(s.get("entrypoint") != "platforms/cpu_test_job.py" for s in spec.get("stages", {}).values()):
            raise RuntimeError("A CPU test job takes no execution_policy or precision and runs only platforms/cpu_test_job.py")
    else:
        if contract.get("physical_batch_per_device") not in (128, 256, 512, 1024):
            raise RuntimeError("V4 requires physical batch in {128, 256, 512, 1024}")
        if policy == "fp32_deterministic":
            if (contract.get("precision"), contract.get("tf32")) not in (("fp32", False), ("bf16", True)):
                raise RuntimeError("V4 requires strict (fp32, tf32=False) or accelerated (bf16, tf32=True)")
        elif not chain or contract.get("precision") != EXECUTION_POLICIES.get(policy) or contract.get("tf32") is not False:
            raise RuntimeError("A named execution_policy needs chain mode, the precision it declares and tf32 off")
    if contract.get("tail_batch_policy") != "drop_last":
        raise RuntimeError("V4 requires drop_last")
    if not SHA256.fullmatch(str(contract.get("sha256", ""))):
        raise RuntimeError("Contract SHA256 is invalid")
    sealed = spec.get("sealed_roles", {})
    required_sealed = {
        "official_validation_read",
        "test_dev_read",
        "test_challenge_read",
    }
    if set(sealed) != required_sealed or any(value is not False for value in sealed.values()):
        raise RuntimeError("Sealed evaluation roles must remain unread")
    resources = spec.get("resources", {})
    runtime = runtimes["runtimes"][spec["runtime_id"]]
    if resources.get("queue") != runtime["queue"] or resources.get("queue") != "H":
        raise RuntimeError("Only the frozen H-queue runtime is supported")
    if cpu:  # core job on queue H: no GPU, a few cores, short walltime
        if resources.get("ngpus") != 0 or resources.get("ncpus") not in (1, 2, 4) or walltime_seconds(resources["train_walltime"]) > 3600:
            raise RuntimeError("CPU runtime: ngpus 0, ncpus 1/2/4, train walltime at most one hour")
    elif not chain and (resources.get("ngpus") != 1 or resources.get("ncpus") not in (8, 16)):
        raise RuntimeError("Unsupported IMS resource request")
    if resources.get("ompthreads") not in ((1, 2, 4) if cpu else (4, 8)):
        raise RuntimeError("Unsupported OMP thread count")
    if resources["ompthreads"] > resources["ncpus"]:
        raise RuntimeError("OMP threads exceed allocated CPUs")
    if chain:
        if resources.get("ngpus") not in (1, 2, 3) or resources.get("ncpus") not in (8, 16, 32, 48) or resources["ncpus"] > GPU_CORES_PER_GPU * resources["ngpus"]:
            raise RuntimeError("Chain resources: ngpus 1-3, ncpus 8/16/32/48, at most 16 cores per GPU")
        args_cpu = spec.get("stages", {}).get("train", {}).get("args", [])
        if args_cpu.count("--cpus") != 1 or args_cpu[args_cpu.index("--cpus") + 1:args_cpu.index("--cpus") + 2] != [str(resources["ncpus"])]:
            raise RuntimeError("Chain train args must pass --cpus equal to resources.ncpus")
        if not spec["run_id"][0].isalpha():
            raise RuntimeError("Chain run_id must start with a letter (it becomes the PBS job name)")
        args = spec.get("stages", {}).get("train", {}).get("args", [])
        if policy != "fp32_deterministic" and (args.count("--execution-policy") != 1 or args[args.index("--execution-policy") + 1:args.index("--execution-policy") + 2] != [policy]):
            raise RuntimeError("Chain train args must pass --execution-policy equal to contract.execution_policy")
        for flag, token in (("--wall-s", "{train_wall_s}"), ("--memory-limit-bytes", "{mem_bytes}")):
            if args.count(flag) != 1 or args[args.index(flag) + 1:args.index(flag) + 2] != [token]:
                raise RuntimeError(f"Chain train args must pass {flag} {token}; do not type the number")
    if not chain and any(token in arg for stage in spec.get("stages", {}).values() for arg in stage.get("args", []) for token in ("{mem_bytes}", "{train_wall_s}")):
        raise RuntimeError("{mem_bytes} and {train_wall_s} exist only in chain mode")
    if not chain and walltime_seconds(resources["preflight_walltime"]) > 3600:
        raise RuntimeError("Preflight walltime exceeds one hour")
    if walltime_seconds(resources["train_walltime"]) > 24 * 3600:
        raise RuntimeError("Training walltime exceeds 24 hours")
    cell_environment(spec, INFRA_ROOT / "output")
    if set(spec.get("stages", {})) != set(stage_names(spec)):
        raise RuntimeError("Run stages do not match the run mode")
    for stage_name in stage_names(spec):
        stage = spec["stages"][stage_name]
        entrypoint = Path(stage.get("entrypoint", ""))
        if entrypoint.is_absolute() or ".." in entrypoint.parts:
            raise RuntimeError(f"Unsafe {stage_name} entrypoint")
        if not isinstance(stage.get("args"), list) or not all(
            isinstance(item, str) for item in stage["args"]
        ):
            raise RuntimeError(f"Invalid {stage_name} arguments")
        if not isinstance(stage.get("required_outputs"), list):
            raise RuntimeError(f"Missing {stage_name} required outputs")


def safe_extract(archive_path: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = Path(os.path.abspath(output / member.name))
            if output not in target.parents:
                raise RuntimeError(f"Unsafe source archive member: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise RuntimeError(f"Unsupported source archive member: {member.name}")
        archive.extractall(output)


def render_pbs(run_root: Path, stage: str, spec: dict, runtime: dict) -> str:
    resources = spec["resources"]
    walltime = resources[f"{stage}_walltime"]
    launcher = run_root / "infrastructure" / "launcher.py"
    gpus = f":ngpus={resources['ngpus']}" if resources["ngpus"] else ""
    return f"""#!/bin/bash
#PBS -l select=1:ncpus={resources['ncpus']}:mpiprocs=1:ompthreads={resources['ompthreads']}{gpus}
#PBS -l walltime={walltime}
#PBS -j oe
#PBS -o {run_root}/logs/{stage}.stdout.log
#PBS -e {run_root}/logs/{stage}.stderr.log
set -euo pipefail
test \"$(realpath {run_root})\" = \"{run_root}\"
cd {run_root}
exec {runtime['python']} -u {launcher} worker --run-root {run_root} --stage {stage}
"""


def stage_run(inbox: Path, infrastructure: Path) -> Path:
    infrastructure = require_below(infrastructure, BOUNDARY)
    inbox = require_below(inbox, infrastructure)
    datasets, runtimes = validate_registries(infrastructure)
    spec = load_json(inbox / "run_spec.json")
    validate_spec(spec, datasets, runtimes)
    run_root = infrastructure / "runs" / spec["run_id"]
    if run_root.exists():
        raise FileExistsError(f"Run identity already exists: {run_root}")
    archive = inbox / "source.tar.gz"
    if sha256_file(archive) != spec["source"]["archive_sha256"]:
        raise RuntimeError("Source archive identity changed")
    staging_parent = infrastructure / "runs"
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = staging_parent / f".{spec['run_id']}.staging-{os.getpid()}"
    staging.mkdir(parents=False, exist_ok=False)
    operation = "stage_run"
    try:
        code = staging / "code"
        safe_extract(archive, code)
        contract = require_below(code / spec["contract"]["path"], code)
        if sha256_file(contract) != spec["contract"]["sha256"]:
            raise RuntimeError("Scientific contract identity changed")
        require_policy_worker(spec, code)
        for stage in spec["stages"].values():
            entrypoint = require_below(code / stage["entrypoint"], code)
            if not entrypoint.is_file():
                raise FileNotFoundError(entrypoint)
        (staging / "logs").mkdir()
        if not is_chain(spec):
            (staging / "output" / "preflight").mkdir(parents=True)
        (staging / "output" / "training").mkdir(parents=True)
        (staging / "infrastructure").mkdir()
        shutil.copy2(Path(__file__), staging / "infrastructure" / "launcher.py")
        for name in ("dataset_registry.json", "runtime_registry.json"):
            shutil.copy2(infrastructure / name, staging / "infrastructure" / name)
        shutil.copy2(archive, staging / "source.tar.gz")
        atomic_json(staging / "run_spec.json", spec)
        runtime = runtimes["runtimes"][spec["runtime_id"]]
        for stage_name in stage_names(spec):
            (staging / f"{stage_name}.pbs").write_text(
                render_pbs(run_root, stage_name, spec, runtime), encoding="utf-8"
            )
        atomic_json(
            staging / "staging_manifest.json",
            {
                "format": "molgap-ims-v4-staging-v1",
                "status": "complete",
                "run_id": spec["run_id"],
                "source_commit": spec["source"]["commit"],
                "source_archive_sha256": spec["source"]["archive_sha256"],
                "contract_sha256": spec["contract"]["sha256"],
                **({"dataset_id": NO_DATASET} if is_cpu(spec, runtimes) else
                   {"dataset_ids": spec["dataset_ids"],
                    "dataset_manifest_sha256s": {i: datasets["datasets"][i]["manifest_sha256"] for i in spec["dataset_ids"]}}
                   if is_chain(spec) else
                   {"dataset_id": spec["dataset_id"],
                    "dataset_manifest_sha256": datasets["datasets"][spec["dataset_id"]]["manifest_sha256"]}),
                "launcher_sha256": sha256_file(Path(__file__)),
            },
        )
        operation = "publish_run"
        os.replace(staging, run_root)
    except BaseException as error:
        # Observe only after failure: pre-rename probes can hide transient handles.
        try:
            atomic_json(staging / "staging_error.json", {
                "status": "error", "error": f"{type(error).__name__}: {error}",
                "operation": operation, "errno": getattr(error, "errno", None),
                "winerror": getattr(error, "winerror", None), "pid": os.getpid(),
                "cwd": str(Path.cwd()), "staging": str(staging), "run_root": str(run_root),
                "staging_exists": staging.exists(), "run_root_exists": run_root.exists(),
            })
        except OSError:
            pass  # A diagnostic write must not replace the original IO failure.
        raise
    return run_root


def parse_job_id(output: str) -> str:
    matches = re.findall(r"\b\d+(?:\.[A-Za-z0-9_-]+)?\b", output)
    if not matches:
        raise RuntimeError(f"Could not parse jsub output: {output!r}")
    return matches[-1]


def inspect_run(run_root: Path, spec: dict) -> dict:
    stages = {}
    for stage in stage_names(spec):
        path = require_below(run_root / "output" / stage / "stage_status.json", run_root)
        stages[stage] = load_json(path) if path.is_file() else None
    journal = require_below(run_root / "submission.json", run_root)
    return {"run_id": spec["run_id"], "source": spec["source"], "contract": spec["contract"],
            "output_root": str(run_root / "output"),
            "required_outputs": {stage: spec["stages"][stage]["required_outputs"] for stage in stages},
            "submission": load_json(journal) if journal.is_file() else None, "stages": stages}


def resume_run(run_root: Path, spec: dict) -> dict:
    lock = run_root / ".resume-lock"
    lock.mkdir()
    try:
        return _resume_locked(run_root, spec)
    finally:
        lock.rmdir()


def _resume_locked(run_root: Path, spec: dict) -> dict:
    observed = inspect_run(run_root, spec)
    submission = observed["submission"]
    status = {stage: (record or {}).get("status") for stage, record in observed["stages"].items()}
    expected = {"train": "paused"} if is_chain(spec) else {"preflight": "complete", "train": "paused"}
    if not submission or submission.get("status") != "submitted" or status != expected:
        raise RuntimeError("Resume requires an exact paused run with a bound submission")
    maintenance_guard(walltime_seconds(spec["resources"]["train_walltime"]))
    submission.update(status="resume_submitting")
    atomic_json(run_root / "submission.json", submission)
    # Publish before dispatch so a fast worker's terminal record cannot be overwritten.
    atomic_json(run_root / "output" / "train" / "stage_status.json", {"status": "resume_queued", "stage": "train"})
    try:
        resumed = subprocess.run(
            ["jsub", "-q", spec["resources"]["queue"], "-N", spec["run_id"][:15], str(run_root / "train.pbs")],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        job = parse_job_id(resumed.stdout + resumed.stderr)
    except BaseException as error:
        submission.update(status="resume_unknown", error_type=type(error).__name__)
        atomic_json(run_root / "submission.json", submission)
        raise
    submission.update(status="submitted", resume_jobs=[*submission.get("resume_jobs", []), job])
    atomic_json(run_root / "submission.json", submission)
    return submission


def submit_chain(inbox: Path, infrastructure: Path) -> dict:
    """One training job, no preflight job and no afterok. The guard runs before staging so a refusal leaves no run behind."""
    maintenance_guard(walltime_seconds(load_json(inbox / "run_spec.json")["resources"]["train_walltime"]))
    run_root = stage_run(inbox, infrastructure)
    spec = load_json(run_root / "run_spec.json")
    submission = {"format": "molgap-ims-v4-submission-v1", "mode": "serial_chain", "status": "training_submitting", "run_id": spec["run_id"]}
    atomic_json(run_root / "submission.json", submission)  # intent first, as for a single recipe
    try:
        training = subprocess.run(
            ["jsub", "-q", spec["resources"]["queue"], "-N", spec["run_id"][:15], str(run_root / "train.pbs")],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        job = parse_job_id(training.stdout + training.stderr)
    except BaseException as error:
        submission.update(status="training_unknown", error_type=type(error).__name__)
        atomic_json(run_root / "submission.json", submission)
        raise
    submission.update(status="submitted", training_job=job)
    atomic_json(run_root / "submission.json", submission)
    return submission


def submit_run(inbox: Path, infrastructure: Path, *, resume=False) -> dict:
    infrastructure = require_below(infrastructure, BOUNDARY)
    inbox = require_below(inbox, infrastructure)
    requested = load_json(inbox / "run_spec.json")
    run_id = str(requested.get("run_id", ""))
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Unsafe run ID")
    existing = require_below(infrastructure / "runs" / run_id, infrastructure)
    if existing.exists():
        spec = load_json(require_below(existing / "run_spec.json", existing))
        if requested != spec:
            raise ValueError("Requested IMS spec differs from the staged run")
        if resume:
            return resume_run(existing, spec)
        submission = inspect_run(existing, spec)["submission"]
        if submission and submission.get("status") == "submitted":
            return submission
        raise FileExistsError(f"Run identity already exists and requires reconciliation: {existing}")
    if resume:
        raise FileNotFoundError(f"No staged run to resume: {existing}")
    if is_chain(requested):
        return submit_chain(inbox, infrastructure)
    run_root = stage_run(inbox, infrastructure)
    spec = load_json(run_root / "run_spec.json")
    maintenance_guard(walltime_seconds(spec["resources"]["train_walltime"]))
    queue = spec["resources"]["queue"]
    name = spec["run_id"][:15]
    submission = {
        "format": "molgap-ims-v4-submission-v1",
        "status": "preflight_submitting",
        "run_id": spec["run_id"],
    }
    # Retain intent before dispatch: a lost or unparseable response does not
    # establish scheduler absence. Existing immutable runs remain retry-blocked.
    atomic_json(run_root / "submission.json", submission)
    try:
        preflight = subprocess.run(
            ["jsub", "-q", queue, "-N", f"{name}-pre", str(run_root / "preflight.pbs")],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        preflight_job = parse_job_id(preflight.stdout + preflight.stderr)
    except BaseException as error:
        submission.update(status="preflight_unknown", error_type=type(error).__name__)
        atomic_json(run_root / "submission.json", submission)
        raise
    submission.update(status="preflight_submitted", preflight_job=preflight_job)
    atomic_json(run_root / "submission.json", submission)
    submission.update(status="training_submitting", dependency=f"afterok:{preflight_job}")
    atomic_json(run_root / "submission.json", submission)
    try:
        training = subprocess.run(
            ["jsub", "-q", queue, "-N", name, "-W", f"depend=afterok:{preflight_job}",
             str(run_root / "train.pbs")],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        training_job = parse_job_id(training.stdout + training.stderr)
    except BaseException as error:
        submission.update(status="training_unknown", error_type=type(error).__name__)
        atomic_json(run_root / "submission.json", submission)
        raise
    submission.update(
        status="submitted",
        training_job=training_job,
    )
    atomic_json(run_root / "submission.json", submission)
    return submission


def expand_args(values: list[str], context: dict[str, str]) -> list[str]:
    expanded = []
    for value in values:
        names = set(re.findall(r"\{([a-z_]+)\}", value))
        if not names.issubset(PLACEHOLDERS):
            raise RuntimeError(f"Unknown command placeholder: {sorted(names)}")
        expanded.append(value.format(**context))
    return expanded


def worker(run_root: Path, stage_name: str) -> None:
    run_root = require_below(run_root, INFRA_ROOT)
    spec = load_json(run_root / "run_spec.json")
    datasets, runtimes = validate_registries(run_root / "infrastructure")
    validate_spec(spec, datasets, runtimes)
    dataset_root = Path(datasets["fixed_root"])
    first_id = spec["dataset_ids"][0] if is_chain(spec) else spec["dataset_id"]  # a chain's recipes name their own manifests
    dataset_manifest = "" if first_id == NO_DATASET else dataset_root / datasets["datasets"][first_id]["manifest"]
    context = {
        "code_root": str(run_root / "code"),
        "dataset_root": str(dataset_root),
        "dataset_manifest": str(dataset_manifest),
        "output_root": str(run_root / "output"),
        "preflight_output": str(run_root / "output" / "preflight"),
        "training_output": str(run_root / "output" / "training"),
        "source_archive": str(run_root / "source.tar.gz"),
        "source_archive_sha256": spec["source"]["archive_sha256"],
        "source_commit": spec["source"]["commit"],
    }
    if is_chain(spec):
        wall = walltime_seconds(spec["resources"]["train_walltime"])
        now = datetime.now(ZoneInfo("Asia/Tokyo"))
        protected_start, _ = maintenance_window(now)
        if now + timedelta(seconds=wall) > protected_start:
            atomic_json(run_root / "output" / stage_name / "stage_status.json",
                        {"status": "paused", "stage": stage_name, "reason": "queued start overlaps IMS maintenance"})
            sys.exit(PAUSED_EXIT)
        context["train_wall_s"] = str(wall - WALL_MARGIN_S)
        context["mem_bytes"] = str(spec["resources"]["ncpus"] * MEM_PER_CORE_BYTES)
    runtime = runtimes["runtimes"][spec["runtime_id"]]
    pythonpath = [item.format(**context) for item in runtime["pythonpath"]]
    scratch = require_below(run_root / "output" / "tmp", run_root)
    scratch.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        TMPDIR=str(scratch),
        PYTHONNOUSERSITE="1",
        PYTHONPATH=os.pathsep.join(pythonpath),
        OMP_NUM_THREADS=str(spec["resources"]["ompthreads"]),
        MKL_NUM_THREADS=str(spec["resources"]["ompthreads"]),
        OPENBLAS_NUM_THREADS="1",
    )
    if stage_name == "train":
        environment.update(cell_environment(spec, require_below(run_root / "output", run_root)))
    if stage_name not in spec["stages"]:
        raise RuntimeError(f"Run has no {stage_name} stage")
    stage = spec["stages"][stage_name]
    entrypoint = require_below(run_root / "code" / stage["entrypoint"], run_root / "code")
    command = [runtime["python"], "-u", str(entrypoint)] + expand_args(stage["args"], context)
    status_path = run_root / "output" / stage_name / "stage_status.json"
    atomic_json(status_path, {"status": "running", "stage": stage_name, "command": command})
    try:
        code = subprocess.run(command, cwd=run_root, env=environment).returncode
        if code == PAUSED_EXIT and stage_name == "train":
            atomic_json(status_path, {"status": "paused", "stage": stage_name})
            sys.exit(PAUSED_EXIT)
        if code == 3 and is_chain(spec):
            atomic_json(status_path, {"status": "error", "stage": stage_name, "exit_code": code})
            sys.exit(code)
        if code:
            raise subprocess.CalledProcessError(code, command)
        outputs = {}
        for relative in stage["required_outputs"]:
            output = require_below(run_root / "output" / relative, run_root / "output")
            if not output.is_file():
                raise FileNotFoundError(f"Required output missing: {output}")
            outputs[relative] = sha256_file(output)
        atomic_json(status_path, {"status": "complete", "stage": stage_name, "outputs_sha256": outputs})
    except SystemExit:
        raise
    except BaseException as error:
        atomic_json(
            status_path,
            {"status": "error", "stage": stage_name, "error": f"{type(error).__name__}: {error}"},
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--infrastructure", type=Path, default=INFRA_ROOT)
    submit = subparsers.add_parser("submit")
    submit.add_argument("--inbox", type=Path, required=True)
    submit.add_argument("--infrastructure", type=Path, default=INFRA_ROOT)
    submit.add_argument("--resume", action="store_true")
    status = subparsers.add_parser("status")
    status.add_argument("--run-id", required=True)
    status.add_argument("--spec-sha256", required=True)
    work = subparsers.add_parser("worker")
    work.add_argument("--run-root", type=Path, required=True)
    work.add_argument("--stage", choices=("preflight", "train"), required=True)
    args = parser.parse_args()
    if args.command == "audit":
        datasets, runtimes = validate_registries(args.infrastructure)
        print(json.dumps({"status": "accepted", "datasets": sorted(datasets["datasets"]), "runtimes": sorted(runtimes["runtimes"])}, indent=2))
    elif args.command == "submit":
        print(json.dumps(submit_run(args.inbox, args.infrastructure, resume=args.resume), indent=2))
    elif args.command == "status":
        if not RUN_ID.fullmatch(args.run_id):
            parser.error("Unsafe run ID")
        run_root = require_below(INFRA_ROOT / "runs" / args.run_id, INFRA_ROOT)
        require_below(run_root, BOUNDARY)
        if not run_root.exists():
            print(json.dumps({"status": "NOT_STAGED", "run_id": args.run_id}))
            return
        spec = load_json(require_below(run_root / "run_spec.json", run_root))
        if hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() != args.spec_sha256:
            parser.error("Requested IMS spec differs from the staged run")
        print(json.dumps(inspect_run(run_root, spec), indent=2))
    else:
        worker(args.run_root, args.stage)


if __name__ == "__main__":
    main()
