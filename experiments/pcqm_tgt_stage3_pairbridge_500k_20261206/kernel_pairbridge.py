"""Kaggle Dual-T4 launcher embedded in the PairBridge package."""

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

WALL_CAP_S = 8.5 * 3600
SLACK_S = 1800
LOAD_SLACK_S = 600
FINAL_FILES = ("final_ema.pt", "last_checkpoint.pt", "dev_predictions.npz", "gate3_cloud.json")


def check_imports(source, candidate, release):
    sys.path[:0] = [str(candidate), str(source / "src")]
    import ogb
    import molgap.pcqm_wedge
    import pairbridge_train as trainer

    if (Path(trainer.__file__).parent != candidate or trainer.BASELINE != source / release["baseline"]
            or trainer.train_config() != release["config"]):
        raise RuntimeError("Embedded PairBridge trainer or configuration differs from the release")
    trainer.TGTNet("m1")
    trainer.BridgedTGTNet(0.3)
    for module in (trainer.engine, *[mod for name, mod in sys.modules.items() if name.split(".")[0] == "molgap"]):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"{module.__name__} resolved outside the embedded source")
    print("Embedded Experiment E imports and configuration verified", flush=True)


def worker_status(output, code):
    missing = [file for file in FINAL_FILES if not (output / file).is_file()]
    return dict(exit_code=code, paused=code == 2 and (output / "last_checkpoint.pt").is_file(),
                cloud_eval_complete=code == 0 and not missing, missing_final_files=missing)


def run_pairbridge(release, unpack, mount, verify_sha):
    started = time.monotonic()
    probe = sys.argv[1:] == ["--check-imports"]
    if not probe:
        names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
        names = [name.strip() for name in names]
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)

    with tempfile.TemporaryDirectory(prefix="tgt-pairbridge-") as directory:
        source = Path(directory).resolve()
        unpack(source)
        candidate = source / release["experiment"]
        if probe:
            check_imports(source, candidate, release)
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
        for name, digest in release["checkpoint_sha256"].items():
            verify_sha(ckpts / name, digest)

        output = Path("/kaggle/working/tgt_m3_pairbridge_500k")
        output.mkdir(parents=True, exist_ok=True)
        arms = release["arms"]
        for arm in arms:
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
        (output / "run_provenance.json").write_text(json.dumps(
            dict(provenance, gpu_by_arm=dict(zip(arms, names)), wall_cap_s=WALL_CAP_S, slack_s=SLACK_S),
            indent=2) + "\n", encoding="utf-8")
        deadline = started + WALL_CAP_S - SLACK_S
        hard_deadline = started + WALL_CAP_S - 180
        workers = {}
        try:
            for gpu, arm in enumerate(arms):
                budget = deadline - time.monotonic() - LOAD_SLACK_S
                if budget <= 0:
                    raise RuntimeError(f"Training budget expired before starting {arm}")
                ready = output / f"{arm}.ready"
                ready.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"),
                           PYTHONHASHSEED=str(release["config"]["seed"]), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-B", "-u", str(candidate / "pairbridge_train.py"), "--arm", arm,
                           "--m1", str(ckpts / "m1.pt"), "--m2", str(ckpts / "m2_arm1.pt"), "--fixed", str(fixed),
                           "--sidecar-dir", str(side), "--dev-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"),
                           "--dev-manifest", str(side / "dev_manifest.json"), "--out", str(output),
                           "--wall-seconds", str(budget), "--ready-file", str(ready)]
                print(f"GPU {gpu}: {arm}, training budget {budget / 3600:.2f} h", flush=True)
                workers[arm] = proc = subprocess.Popen(command, env=env)
                while not ready.is_file() and proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Training budget expired during startup of {arm}")
                    time.sleep(2)
                if not ready.is_file():
                    raise RuntimeError(f"{arm} exited before readiness: {proc.returncode}")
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
            status = {arm: worker_status(output / arm, workers[arm].returncode if arm in workers else None)
                      for arm in arms}
            (output / "status.json").write_text(json.dumps(dict(
                status=status, paused=any(item["paused"] for item in status.values()),
                elapsed_s=time.monotonic() - started), indent=2) + "\n", encoding="utf-8")
        if any(not item["paused"] and not item["cloud_eval_complete"] for item in status.values()):
            raise RuntimeError(f"Experiment E worker failed: {status}")
