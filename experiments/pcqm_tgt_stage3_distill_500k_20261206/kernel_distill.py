"""Kaggle two-T4 worker launcher, embedded by build_kaggle.py."""
import base64
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

WALL_CAP_S = 9 * 3600
FINAL_AND_UPLOAD_S = 1800
STARTUP_S = 600
FINAL_FILES = ("final_ema.pt", "dev_predictions.npz", "gate3_cloud.json")


def check_imports(source, candidate, baseline):
    sys.path[:0] = [str(source / "src"), str(candidate)]
    import distill_train
    import molgap.pcqm_wedge

    if (Path(distill_train.__file__).parent != candidate or distill_train.BASELINE != baseline
            or not Path(molgap.pcqm_wedge.__file__).is_relative_to(source)):
        raise RuntimeError("Stage 3 imports escaped the embedded source")
    if not issubclass(distill_train.DistillTask, distill_train.Stage3Task):
        raise RuntimeError("Candidate trainer did not load the shared Stage 3 task")
    print("Embedded candidate and baseline imports verified", flush=True)


def run_distill(release, unpack, mount, verify_sha):
    started = time.monotonic()
    check = sys.argv[1:] == ["--check-imports"]
    if not check:
        names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
        if [name.strip() for name in names] != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    check_dir = Path(__file__).resolve().parent if check else None
    with tempfile.TemporaryDirectory(prefix="tgt-distill-", dir=check_dir) as directory:
        source = Path(directory).resolve()
        unpack(source)
        candidate, baseline = (source / release[key] for key in ("experiment", "baseline"))
        if check:
            check_imports(source, candidate, baseline)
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
        for filename, digest in release["checkpoint_sha256"].items():
            verify_sha(ckpts / filename, digest)

        output = Path("/kaggle/working/tgt_m3_distill_500k")
        output.mkdir(parents=True, exist_ok=True)
        provenance = {key: value for key, value in release.items() if key != "payload"}
        (output / "run_provenance.json").write_text(json.dumps(dict(provenance, gpus=names), indent=2), encoding="utf-8")
        deadline = started + WALL_CAP_S - FINAL_AND_UPLOAD_S
        hard_deadline = started + WALL_CAP_S - 180
        workers = {}
        try:
            for gpu, arm in enumerate(release["arms"]):
                name = arm["name"]
                budget = deadline - time.monotonic() - STARTUP_S
                if budget <= 0:
                    raise RuntimeError(f"Training budget expired before starting {name}")
                ready = output / f"{name}.ready"
                ready.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"),
                           PYTHONHASHSEED="42", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-u", str(candidate / "distill_train.py"), "--arm", name,
                           "--m1", str(ckpts / "m1.pt"), "--m2", str(ckpts / "m2_arm1.pt"),
                           "--fixed", str(fixed), "--sidecar-dir", str(side), "--dev-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"),
                           "--dev-manifest", str(side / "dev_manifest.json"), "--out", str(output),
                           "--wall-seconds", str(budget), "--ready-file", str(ready)]
                print(f"GPU {gpu}: {name}, lambda_feat={arm['lambda_feat']}, budget={budget / 3600:.2f} h", flush=True)
                workers[name] = worker = subprocess.Popen(command, env=env)
                while not ready.exists() and worker.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Training budget expired during startup of {name}")
                    time.sleep(2)
                if not ready.exists():
                    raise RuntimeError(f"{name} exited during startup with code {worker.returncode}")
            while time.monotonic() < hard_deadline and any(worker.poll() is None for worker in workers.values()):
                time.sleep(5)
        finally:
            for worker in workers.values():
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers.values():
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=10)
            status = {}
            for arm in release["arms"]:
                name = arm["name"]
                code = workers[name].returncode if name in workers else None
                status[name] = dict(exit_code=code, cloud_eval_complete=code == 0 and all(
                    (output / name / filename).is_file() for filename in FINAL_FILES))
            (output / "status.json").write_text(json.dumps(dict(status=status, elapsed_s=time.monotonic() - started),
                                                           indent=2), encoding="utf-8")
        if any(arm["exit_code"] != 2 and not arm["cloud_eval_complete"] for arm in status.values()):
            raise RuntimeError(f"Stage 3 distillation worker failed: {status}")
