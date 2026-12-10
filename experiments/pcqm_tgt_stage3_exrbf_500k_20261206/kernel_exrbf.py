"""Kaggle Dual-T4 launcher embedded by build_kaggle_exrbf.py."""

import base64
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

WALL_CAP_S = 9 * 3600
FINAL_AND_UPLOAD_S = 1800
STARTUP_S = 600
FINAL_FILES = ("final_ema.pt", "gate3_cloud.json", "dev_predictions.npz")
C2_FILES = ("final_m1_ema.pt", "m1_drift_audit.json")


def check_imports(source, candidate, baseline, release):
    sys.path[:0] = [str(source / "src"), str(candidate)]
    import exrbf_train
    import molgap.pcqm_wedge

    if (Path(exrbf_train.__file__).parent != candidate or exrbf_train.rt.PARENT != baseline
            or not Path(molgap.pcqm_wedge.__file__).is_relative_to(source)):
        raise RuntimeError("Stage 3 imports escaped the embedded source")
    config = exrbf_train.train_config()
    if list(exrbf_train.ARMS) != release["arms"] or any(
            config[key] != release[key] for key in ("passes", "batch_size", "seed", "precision")):
        raise RuntimeError("Embedded trainer differs from the Experiment C contract")
    print("Embedded Experiment C imports and configuration verified", flush=True)


def worker_status(output, code, audit_m1):
    required = FINAL_FILES + (C2_FILES if audit_m1 else ())
    # Publish the trainer's audit from the gate record as a standalone artifact.
    if code == 0 and audit_m1 and all(
            (output / name).is_file() for name in (*FINAL_FILES, C2_FILES[0])):
        gate = json.loads((output / "gate3_cloud.json").read_bytes())
        temporary = output / ".m1_drift_audit.tmp"
        temporary.write_text(json.dumps(gate["m1_drift"], indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / C2_FILES[1])
    missing = [name for name in required if not (output / name).is_file()]
    return dict(exit_code=code, paused=code == 2, cloud_eval_complete=code == 0 and not missing,
                missing_final_files=missing)


def run_exrbf(release, unpack, mount, verify_sha):
    started = time.monotonic()
    check = sys.argv[1:] == ["--check-imports"]
    if not check:
        names = [name.strip() for name in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()]
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)

    check_dir = Path(__file__).resolve().parent if check else None
    with tempfile.TemporaryDirectory(prefix="tgt-exrbf-", dir=check_dir) as directory:
        source = Path(directory).resolve()
        unpack(source)
        candidate, baseline = (source / release[key] for key in ("experiment", "baseline"))
        if check:
            check_imports(source, candidate, baseline, release)
            return

        fixed = mount(release["datasets"][0], "manifest.json")
        side = mount(release["datasets"][1], "sidecar_manifest.json")
        ckpts = mount(release["datasets"][2], "ckpt_manifest.json")
        verify_sha(fixed / "manifest.json", release["fixed_manifest_sha256"])
        verify_sha(side / "sidecar_manifest.json", release["sidecar_manifest_sha256"])
        verify_sha(ckpts / "ckpt_manifest.json", release["ckpt_manifest_sha256"])
        sidecar = json.loads((side / "sidecar_manifest.json").read_bytes())
        for role in ("train", "dev"):
            verify_sha(side / f"{role}_manifest.json", sidecar[f"{role}_manifest_sha256"])

        output = Path("/kaggle/working/tgt_m3_exrbf_500k")
        output.mkdir(parents=True, exist_ok=True)
        for arm in release["arms"]:
            resume = output / arm / "last_checkpoint.pt"
            if resume.is_file():
                continue
            matches = list(Path("/kaggle/input").glob(f"**/{arm}/last_checkpoint.pt"))
            if len(matches) > 1:
                raise ValueError(f"Multiple previous checkpoints for {arm}: {matches}")
            if matches:
                resume.parent.mkdir(exist_ok=True)
                temporary = resume.with_suffix(".tmp")
                shutil.copyfile(matches[0], temporary)
                temporary.replace(resume)

        provenance = {key: value for key, value in release.items() if key != "payload"}
        (output / "run_provenance.json").write_text(
            json.dumps(dict(provenance, gpus=names), indent=2), encoding="utf-8")
        deadline = started + WALL_CAP_S - FINAL_AND_UPLOAD_S
        hard_deadline = started + WALL_CAP_S - 180
        workers = {}
        try:
            for gpu, arm in enumerate(release["arms"]):
                budget = deadline - time.monotonic() - STARTUP_S
                if budget <= 0:
                    raise RuntimeError(f"Training budget expired before starting {arm}")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"),
                           PYTHONHASHSEED=str(release["seed"]), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-B", "-u", str(candidate / "exrbf_train.py"),
                           "--arm", arm, "--precision", release["precision"], "--wall-seconds", str(budget),
                           "--m1", str(ckpts / "m1.pt"), "--m2", str(ckpts / "m2_arm1.pt"),
                           "--fixed", str(fixed), "--sidecar-dir", str(side), "--dev-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"),
                           "--dev-manifest", str(side / "dev_manifest.json"), "--out", str(output)]
                print(f"GPU {gpu}: {arm}, training budget {budget / 3600:.2f} h", flush=True)
                workers[arm] = subprocess.Popen(command, env=env)
            while time.monotonic() < hard_deadline and any(proc.poll() is None for proc in workers.values()):
                time.sleep(5)
        finally:
            for proc in workers.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in workers.values():
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            status = {
                arm: worker_status(output / arm, workers[arm].returncode if arm in workers else None,
                                   audit_m1=gpu == 1)
                for gpu, arm in enumerate(release["arms"])
            }
            (output / "status.json").write_text(json.dumps(dict(
                status=status, paused=any(item["paused"] for item in status.values()),
                elapsed_s=time.monotonic() - started), indent=2), encoding="utf-8")
        if any(not item["paused"] and not item["cloud_eval_complete"] for item in status.values()):
            raise RuntimeError(f"Experiment C worker failed: {status}")
