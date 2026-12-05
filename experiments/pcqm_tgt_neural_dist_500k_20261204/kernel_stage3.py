"""Kaggle bootstrap for Stage 3 on exactly two Tesla T4 GPUs with serialized worker startup."""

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
SLACK_S = 1800  # Reserve time for all four final inference configurations and upload.
LOAD_SLACK_S = 600  # Margin for worker shard SHA verification + 500K batch build before Engine.run starts timing.


def unpack(source):
    archive = base64.b85decode(RELEASE["payload"])
    if hashlib.sha256(archive).hexdigest() != RELEASE["archive_sha256"]:
        raise ValueError("Embedded source archive digest differs")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            path = (source / member.name).resolve()
            if not path.is_relative_to(source) or not member.isfile():
                raise ValueError(f"Unexpected embedded source member: {member.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.extractfile(member).read())


def mount(ref, witness):
    owner, slug = ref.split("/")
    root = Path("/kaggle/input")
    picked = [p for p in (root / "datasets" / owner / slug, root / slug) if (p / witness).is_file()]
    if len(picked) != 1:
        raise ValueError(f"Expected one account-owned mount for {ref}: {picked}")
    return picked[0]


def verify_sha(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    observed = digest.hexdigest()
    if observed != expected:
        raise ValueError(f"Digest differs for {path}: expected {expected}, got {observed}")


def run():
    started = time.monotonic()
    check = sys.argv[1:] == ["--check-imports"]
    if not check:
        names = [n.strip() for n in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()]
        print("GPU allocation:", names, flush=True)
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    with tempfile.TemporaryDirectory(prefix="tgt-m3-") as path:
        source = Path(path).resolve()
        unpack(source)
        experiment = source / RELEASE["experiment"]
        sys.path[:0] = [str(source / "src"), str(experiment)]
        if check:
            import models
            import molgap.pcqm_wedge  # noqa: F401
            import stage3_train  # noqa: F401

            models.TGTNet("m1")
            models.TGTNet("m2")
            outside = [name for name, module in sys.modules.items() if name.split(".")[0] == "molgap"
                       and getattr(module, "__file__", None) and not Path(module.__file__).resolve().is_relative_to(source)]
            if outside:
                raise ValueError(f"molgap modules resolved outside the embedded source: {outside[:5]}")
            print("Embedded source imports verified", flush=True)
            return

        fixed = mount(RELEASE["datasets"][0], "manifest.json")
        side = mount(RELEASE["datasets"][1], "sidecar_manifest.json")
        ckpts = mount(RELEASE["datasets"][2], "ckpt_manifest.json")
        verify_sha(fixed / "manifest.json", RELEASE["fixed_manifest_sha256"])
        verify_sha(side / "sidecar_manifest.json", RELEASE["sidecar_manifest_sha256"])
        verify_sha(ckpts / "ckpt_manifest.json", RELEASE["ckpt_manifest_sha256"])
        sidecar = json.loads((side / "sidecar_manifest.json").read_bytes())
        for role in ("train", "dev"):
            verify_sha(side / f"{role}_manifest.json", sidecar[f"{role}_manifest_sha256"])
        checkpoint_sha = json.loads((ckpts / "ckpt_manifest.json").read_bytes())["checkpoints"]
        for name in ("m1.pt", "m2_arm0.pt", "m2_arm1.pt"):
            verify_sha(ckpts / name, checkpoint_sha[name])

        output = Path("/kaggle/working/tgt_m3_500k")
        output.mkdir(parents=True, exist_ok=True)
        for arm in RELEASE["arms"]:
            dest = output / arm["name"] / "last_checkpoint.pt"
            if dest.is_file():
                continue
            found = list(Path("/kaggle/input").glob(f"**/{arm['name']}/last_checkpoint.pt"))
            if len(found) > 1:
                raise ValueError(f"Multiple previous checkpoints for {arm['name']}: {found}")
            if found:
                dest.parent.mkdir(exist_ok=True)
                temporary = dest.with_suffix(".tmp")
                shutil.copyfile(found[0], temporary)
                temporary.replace(dest)
                print(f"Resuming {arm['name']} from {found[0]}", flush=True)
        provenance = {k: v for k, v in RELEASE.items() if k != "payload"}
        (output / "run_provenance.json").write_text(json.dumps(
            dict(provenance, gpus=names, checkpoint_sha256=checkpoint_sha), indent=2), encoding="utf-8")
        procs, status = {}, {}
        deadline = started + WALL_CAP_S - SLACK_S
        hard_deadline = started + WALL_CAP_S - 180  # Reserve SLACK_S for final pass, cloud_eval, and flush.
        try:
            for gpu, arm in enumerate(RELEASE["arms"]):
                name = arm["name"]
                wall = deadline - time.monotonic() - LOAD_SLACK_S
                if wall <= 0:
                    raise RuntimeError(f"Training budget expired before starting {name}")
                ready = output / f"{name}.ready"
                ready.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"),
                           PYTHONHASHSEED="42", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-u", str(experiment / "stage3_train.py"),
                           "--arm", name, "--train-dist-mode", arm["train_dist_mode"], "--cloud-eval",
                           "--m1", str(ckpts / "m1.pt"), "--m2", str(ckpts / f"m2_arm{gpu}.pt"),
                           "--fixed", str(fixed), "--sidecar-dir", str(side), "--dev-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"), "--dev-manifest", str(side / "dev_manifest.json"),
                           "--out", str(output), "--passes", str(RELEASE["passes"]),
                           "--wall-seconds", str(wall), "--ready-file", str(ready)]
                print(f"Launching GPU {gpu} {name} (wall budget {wall / 3600:.2f} h)", flush=True)
                procs[name] = proc = subprocess.Popen(command, env=env)
                while not ready.exists() and proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Training budget expired during startup of {name}")
                    time.sleep(2)
                if not ready.exists():
                    status[name] = dict(failed_at_startup=proc.returncode)
            while time.monotonic() < hard_deadline and any(p.poll() is None for p in procs.values()):
                time.sleep(5)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs.values():
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            for arm in RELEASE["arms"]:
                name = arm["name"]
                code = procs[name].returncode if name in procs else None
                artifacts = all((output / name / file).is_file()
                                for file in ("final_ema.pt", "dev_predictions.npz", "gate3_cloud.json"))
                status[name] = dict(status.get(name, {}), exit_code=code, cloud_eval_complete=code == 0 and artifacts)
            record = dict(status=status, paused=any(arm["exit_code"] == 2 for arm in status.values()),
                          elapsed_s=time.monotonic() - started)
            (output / "status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        if any(arm["exit_code"] != 2 and not arm["cloud_eval_complete"] for arm in status.values()):
            raise RuntimeError(f"Stage 3 worker failed: {status}")
