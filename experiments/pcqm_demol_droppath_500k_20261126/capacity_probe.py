"""Kaggle1 DeMol-CIN fixed 500K CPU loader concurrency rehearsal."""
import hashlib
import json
import multiprocessing as mp
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCE_SHA = "1e333816374e352a20dcf276b0f47003a07e24e21751f550396e96b973141c6a"
DATA_SHA = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
SOURCE_COMMIT = "078d7f65fc65e9c868b7888c0a7836133bc55e91"
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/capacity.json")
GIB = 1024**3
HEADROOM = 3 * GIB
TIMEOUT = 1800


def load_arm(ready, release):
    import torch
    from molgap.family_training_data import DatasetSelection, load_training_data
    from molgap.demol_cin import attach_inputs

    torch.set_num_threads(2)
    selection = DatasetSelection("pcqm_fixed_500k_v1/manifest.json", DATA_SHA, True)
    data = attach_inputs(INPUT, None, load_training_data(INPUT, selection))
    observed = (len(data.train), len(data.development), data.train_source_start,
                data.development_source_start)
    if observed != (500000, 50000, 0, 500000):
        raise ValueError(f"Unexpected data view {observed}")
    # Keep both arms resident until the parent records the joint measurement.
    ready.set()
    if not release.wait(TIMEOUT):
        raise TimeoutError("Measurement parent did not release the loaded view")


def cgroup_memory():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, subpath = line.split(":", 2)
        if not controllers or "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup") / ("memory" if controllers else "")
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes") if controllers else (
                "memory.max", "memory.current", "memory.peak")
            for path in (root / subpath.lstrip("/"), root):
                if (path / names[0]).is_file():
                    return path, names
    return None


def memory(cgroup):
    host = {key: int(val)*1024 for key, val in re.findall(
        r"^(MemTotal|MemAvailable):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)}
    total, available = host["MemTotal"], host["MemAvailable"]
    out = {"host_total_bytes": total, "host_available_bytes": available}
    headroom = available
    if cgroup:
        root, (limit_name, used_name, peak_name) = cgroup
        limit = (root/limit_name).read_text().strip()
        used = int((root/used_name).read_text())
        if limit != "max" and int(limit) <= total:
            headroom = min(headroom, int(limit)-used)
            out["cgroup_limit_bytes"] = int(limit)
        out["cgroup_current_bytes"] = used
        if (root/peak_name).is_file():
            out["cgroup_lifetime_peak_bytes"] = int((root/peak_name).read_text())
    return out, headroom


def write(report):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    started = time.monotonic()
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "numpy<2",
                    "torch-geometric==2.6.1", "ogb==1.3.6"], check=True, timeout=300)
    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    if len(names) != 2 or any("T4" not in name for name in names):
        raise ValueError(f"Expected two native T4 devices, saw {names}")
    matches = []
    for sha in INPUT.rglob("SOURCE_ARCHIVE_SHA256.txt"):
        if sha.read_text().strip() == SOURCE_SHA:
            matches.append(sha.parent)
    source_mount, = matches
    root = Path("/kaggle/temp/demol500k-capacity")
    package, source = root/"package", root/"source"
    package.mkdir(parents=True, exist_ok=False)
    source.mkdir()
    archive = package/"source.tar.gz"
    shutil.copyfile(source_mount/"source_payload.bin", archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("Reused DeMol source archive hash mismatch")
    for name in ("experiment_spec.json", "package_manifest.json", "SOURCE_COMMIT.txt",
                 "SOURCE_ARCHIVE_SHA256.txt", "SOURCE_FILES.json"):
        shutil.copyfile(source_mount/name, package/name)
    import tarfile
    import types
    with tarfile.open(archive, "r:gz") as bundle:
        entry = bundle.extractfile("src/molgap/experiment_preflight.py")
        bootstrap = types.ModuleType("_frozen_source_bootstrap")
        bootstrap.__file__ = str(archive)+":experiment_preflight.py"
        exec(compile(entry.read(), bootstrap.__file__, "exec"), bootstrap.__dict__)
    bootstrap._unpack(package, source)
    sys.path.insert(0, str(source/"src"))
    from molgap.experiment_package import verify_experiment_source_package
    manifest = verify_experiment_source_package(package)
    if manifest["source_commit"] != SOURCE_COMMIT:
        raise ValueError("Source package commit mismatch")
    ctx = mp.get_context("spawn")
    release = ctx.Event()
    ready = [ctx.Event(), ctx.Event()]
    workers = [ctx.Process(target=load_arm, args=(signal, release)) for signal in ready]
    cgroup = cgroup_memory()
    baseline, available = memory(cgroup)
    report = {"format": "molgap-demol-500k-load-only-capacity-v1", "status": "LOADING",
              "source_commit": SOURCE_COMMIT, "source_archive_sha256": SOURCE_SHA,
              "package_identity": manifest["package_identity"], "dataset_manifest_sha256": DATA_SHA,
              "rows_per_arm": {"train": 500000, "internal_development": 50000},
              "optimizer_steps": 0, "gpus": names, "minimum_required_headroom_bytes": HEADROOM,
              "baseline": baseline, "minimum_observed_headroom_bytes": available}
    write(report)
    for worker in workers:
        worker.start()
    try:
        while True:
            sample, available = memory(cgroup)
            report["minimum_observed_headroom_bytes"] = min(
                report["minimum_observed_headroom_bytes"], available)
            report["peak_sampled_host_pressure_bytes"] = max(
                report.get("peak_sampled_host_pressure_bytes", 0),
                sample["host_total_bytes"]-sample["host_available_bytes"])
            if "cgroup_current_bytes" in sample:
                report["peak_sampled_cgroup_bytes"] = max(
                    report.get("peak_sampled_cgroup_bytes", 0), sample["cgroup_current_bytes"])
            report["last_sample"] = sample
            report["arms_ready"] = sum(signal.is_set() for signal in ready)
            report["wall_seconds"] = time.monotonic()-started
            if available < HEADROOM:
                report["status"] = "STOP_FOR_MEMORY"
                break
            if any(worker.exitcode is not None for worker in workers):
                report["status"] = "LOADER_ERROR"
                break
            if report["arms_ready"] == 2:
                report["status"] = "DUAL_LOAD_COMPLETE"
                break
            if report["wall_seconds"] >= TIMEOUT:
                report["status"] = "TIMEOUT"
                break
            time.sleep(0.5)
        write(report)
    finally:
        release.set()
        for worker in workers:
            if report["status"] != "DUAL_LOAD_COMPLETE" and worker.is_alive():
                worker.terminate()
            worker.join(timeout=15)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
