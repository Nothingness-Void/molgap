"""One lane job in one job directory: the part of a Modal run that needs no Modal (a library; remote.py and the tests call run_job).

<job_dir>/attempts.json   starts per launch; a preempted or crashed input comes back with the same launch_id and keeps its deadline
<job_dir>/out/            the lane's {arm_out}; the trainer writes its own atomic checkpoints here
<job_dir>/progress.json   refreshed while the trainer runs
<job_dir>/modal_files.json  sha256 of out/ after a segment that ended by itself; absent after a kill, when the trainer's atomic files are all there is
Exit code of the lane script: 0 COMPLETE, 2 PAUSED, anything else FAILED."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

MANIFEST = "modal_files.json"
SKIP = "dataset_mount"  # the trainer's link or copy of its input data
STATES = {0: "COMPLETE", 2: "PAUSED"}


def _write(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(out: Path) -> dict:
    return {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.suffix != ".tmp" and SKIP not in p.relative_to(out).parts}


def mismatches(root: Path, files: dict) -> list:
    return [name for name, row in files.items() if not (root / name).is_file() or sha256(root / name) != row["sha256"]]


def _gpu_name() -> str | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, encoding="utf-8", errors="replace", timeout=20)
        return out.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_job(job_dir, source, data_root, job: dict, commit=lambda: None, beat_s: float = 30.0) -> dict:
    """Run (or continue) the job's lane once and return its record. `commit` publishes the directory (Volume.commit)."""
    job_dir, source, data_root = (Path(p).resolve() for p in (job_dir, source, data_root))  # Modal mounts are symlinks; trainers refuse them
    out, manifest = job_dir / "out", job_dir / MANIFEST
    out.mkdir(parents=True, exist_ok=True)
    done = _read(manifest)
    if done.get("state") == "COMPLETE":
        return done
    refuse = lambda why: {"state": "FAILED", "reason": why, "launch_id": job["launch_id"]}  # leaves the manifest as it was
    ledger = _read(job_dir / "attempts.json")
    new_launch = job["launch_id"] not in ledger
    launch = ledger.setdefault(job["launch_id"], {"first_start": time.time(), "attempts": []})
    wall = launch["first_start"] + job["timeout_s"] - time.time() - min(120.0, 0.1 * job["timeout_s"])  # margin to checkpoint and commit
    if len(launch["attempts"]) >= job["max_attempts"] or wall <= 0:
        return refuse("attempt or time limit of this launch is used up")
    if new_launch and not job.get("resume"):
        if (out / "last_checkpoint.pt").is_file():
            return refuse("a checkpoint exists for this job: submit with --resume")
        shutil.rmtree(out)  # nothing to continue from: a failed attempt leaves no provenance behind
        out.mkdir()
    if done and (done["state"] == "PAUSED" or "last_checkpoint.pt" in done["files"]):  # what it left must be what this one reads
        want = job["required_files"]
        bad = [n for n in want if n not in done["files"]] + mismatches(out, {n: done["files"][n] for n in want if n in done["files"]})
        if bad:
            return refuse(f"resume files differ from the last manifest: {bad}")
    manifest.unlink(missing_ok=True)
    attempt = {"start": time.time(), "gpu": _gpu_name()}
    launch["attempts"].append(attempt)
    _write(job_dir / "attempts.json", ledger)
    commit()

    values = {"out": str(job_dir), "arm_out": str(out), "wall_seconds": str(int(wall)), "ready_file": str(job_dir / "ready"),
              "source": str(source), "source_commit": job["source_commit"],
              **{f"dataset:{alias}": str(data_root / ref) for alias, ref in job["datasets"].items()}}
    fill = lambda text: re.sub(r"\{(out|arm_out|wall_seconds|ready_file|source|source_commit|dataset:[\w.-]+)\}", lambda m: values[m[1]], text)
    env = {**os.environ, **{k: fill(v) for k, v in job["env"].items()},
           "PYTHONPATH": os.pathsep.join(str(source / p) for p in ["src", *job["pythonpath"]])}
    with open(out / "worker.log", "ab") as log:
        proc = subprocess.Popen([sys.executable, str(source / job["entry"]), *map(fill, job["args"])], cwd=source, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        previous = None
        if threading.current_thread() is threading.main_thread():  # a preemption signal becomes the trainer's own pause
            previous = signal.signal(signal.SIGTERM, lambda *_: proc.terminate())
        try:
            while True:
                try:
                    code = proc.wait(timeout=beat_s)
                    break
                except subprocess.TimeoutExpired:
                    lines = (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if (out / "train_log.jsonl").is_file() else []
                    _write(job_dir / "progress.json", {"launch_id": job["launch_id"], "elapsed_s": round(time.time() - attempt["start"]),
                                                       "gpu": attempt["gpu"], "last_row": lines[-1] if lines else None})
                    commit()
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
    print((out / "worker.log").read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
    attempt.update(end=time.time(), returncode=code)
    _write(job_dir / "attempts.json", ledger)
    files = inventory(out)
    fresh = [n for n in files if n != "worker.log" and (out / n).stat().st_mtime >= attempt["start"]]
    silent = not fresh and (code == 0 and not set(files) - {"worker.log"} or code == 2 and time.time() - attempt["start"] < 120)
    record = {"state": "FAILED" if silent else STATES.get(code, "FAILED"), "returncode": code, "job_id": job["job_id"], "launch_id": job["launch_id"],
              "source_commit": job["source_commit"], "gpu": attempt["gpu"], "attempts": ledger, "files": files}
    if silent:
        record["reason"] = (f"NOTHING RAN: {job['entry']} exited {code} but wrote no file to its output. Exit 0: the script never called its main(). "
                            "Exit 2: a wrong argument (argparse), not a pause. See worker.log.")
    elif record["state"] == "FAILED":
        record["reason"] = ((out / "worker.log").read_text(encoding="utf-8", errors="replace").strip().splitlines() or [""])[-1][-300:]
    _write(manifest, record)
    commit()
    return record


if __name__ == "__main__":
    raise SystemExit("library for platforms/modal/remote.py; submit with platforms/modal/adapter.py")
