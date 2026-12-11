"""Kaggle bootstrap template: two arms on exactly two Tesla T4 (one per GPU), serialized startup, wall-budget pause/resume.

build_kaggle_bundle.py appends `RELEASE = {...}` and a `run()` call. This file never contacts Kaggle by itself."""

import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

WALL_CAP_S = 11.0 * 3600
SLACK_S = 1200  # startup + final evaluation + upload
STARTUP_S = 900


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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_check(source, experiment):
    sys.path[:0] = [str(source / "src"), str(experiment)]
    import amp_engine, eval_gates, models, molgap.pcqm_wedge, noise, sidecar, stage2_train, sub20m_models, train_sub20m  # noqa: E401,F401
    for arm in ("A1_bigA_tri", "U1_unified_loop", "S2_bigB"):
        spec = json.loads((experiment / "train_config.json").read_text())["arms"][arm]
        sub20m_models.build_net(spec)
    outside = [n for n, m in sys.modules.items() if n.split(".")[0] == "molgap" and getattr(m, "__file__", None)
               and not Path(m.__file__).resolve().is_relative_to(source)]
    if outside:
        raise ValueError(f"molgap modules resolved outside the embedded source: {outside[:5]}")
    print("Embedded source imports verified", flush=True)


def run():
    started = time.time()
    check = sys.argv[1:] == ["--check-imports"]
    jobs, names = RELEASE["jobs"], []
    if not check:
        names = [n.strip() for n in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()]
        print("GPU allocation:", names, flush=True)
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    with tempfile.TemporaryDirectory(prefix="sub20m-") as path:
        source = Path(path).resolve()
        unpack(source)
        experiment = source / RELEASE["experiment"]
        if check:
            return import_check(source, experiment)
        sys.path[:0] = [str(source / "src"), str(experiment)]
        fixed, side = mount(RELEASE["datasets"][0], "manifest.json"), mount(RELEASE["datasets"][1], "sidecar_manifest.json")
        if sha256(fixed / "manifest.json") != RELEASE["fixed_manifest_sha256"]:
            raise ValueError("Fixed dataset manifest differs from the release")
        if sha256(side / "sidecar_manifest.json") != RELEASE["sidecar_manifest_sha256"]:
            raise ValueError("Sidecar manifest differs from the release")
        ckpts = None
        if RELEASE["ckpt_dataset"]:
            ckpts = mount(RELEASE["ckpt_dataset"], "ckpt_manifest.json")
            if sha256(ckpts / "ckpt_manifest.json") != RELEASE["ckpt_manifest_sha256"]:
                raise ValueError("Checkpoint manifest differs from the release")
            digests = json.loads((ckpts / "ckpt_manifest.json").read_bytes())["checkpoints"]
            for job in jobs:
                for key in ("front_ckpt", "back_ckpt"):
                    name = job.get(key)
                    if name and sha256(ckpts / name) != digests[name]:
                        raise ValueError(f"Checkpoint digest differs from ckpt_manifest.json: {name}")
                    if name == "M2_sigma015.pt" and digests[name] != RELEASE["m2_sha256"]:
                        raise ValueError("M2_sigma015.pt is not the accepted Stage 2 checkpoint")
        output = Path("/kaggle/working/sub20m_500k")
        output.mkdir(parents=True, exist_ok=True)
        for job in jobs:  # resume: a previous version's output mounted as an input (full curve + best_ema travel along)
            for name in ("last_checkpoint.pt", "train_log.jsonl", "best_ema.pt"):
                dest = output / job["arm"] / name
                found = list(Path("/kaggle/input").glob(f"**/{job['arm']}/{name}"))
                if len(found) > 1:
                    raise ValueError(f"Multiple previous {name} for {job['arm']}: {found}")
                if found and not dest.is_file():
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(found[0], dest.with_suffix(".tmp"))
                    dest.with_suffix(".tmp").replace(dest)
                    print(f"Resuming {job['arm']}: {name} from {found[0]}", flush=True)
        (output / "run_provenance.json").write_text(json.dumps(
            {k: v for k, v in RELEASE.items() if k != "payload"} | {"gpus": names}, indent=2))
        procs, status = {}, {}
        deadline = started + WALL_CAP_S - SLACK_S
        try:
            for gpu, job in enumerate(jobs):
                wall = deadline - time.time() - STARTUP_S
                if wall <= 0:
                    raise RuntimeError(f"Training budget expired before starting {job['arm']}")
                ready = output / f"{job['arm']}.ready"
                ready.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"), PYTHONHASHSEED="42",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-u", str(experiment / "train_sub20m.py"), "--mode", job["mode"], "--arm", job["arm"],
                           "--fixed", str(fixed), "--sidecar-dir", str(side), "--dev-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"), "--dev-manifest", str(side / "dev_manifest.json"),
                           "--out", str(output), "--wall-seconds", str(wall), "--ready-file", str(ready)]
                for flag, key in (("--front-ckpt", "front_ckpt"), ("--back-ckpt", "back_ckpt")):
                    if job.get(key):
                        command += [flag, str(ckpts / job[key])]
                print(f"Launching GPU {gpu} {job['arm']} (wall budget {wall / 3600:.2f} h)", flush=True)
                procs[job["arm"]] = proc = subprocess.Popen(command, env=env)
                limit = time.time() + STARTUP_S
                while not ready.exists() and proc.poll() is None:  # serialized startup: one cohort build at a time
                    if time.time() > limit:
                        status[job["arm"]] = dict(slow_startup_s=STARTUP_S)
                        break
                    time.sleep(2)
            while any(p.poll() is None for p in procs.values()):
                time.sleep(5)  # a failed worker never stops the survivor
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        status = {arm: dict(status.get(arm, {}), exit_code=p.returncode) for arm, p in procs.items()}
        gates = {job["arm"]: [f for f in ("gate1.json", "gate2.json", "gate3_exrbf.json") if (output / job["arm"] / f).is_file()]
                 for job in jobs}
        (output / "status.json").write_text(json.dumps(dict(status=status, gates=gates, elapsed_s=time.time() - started,
                                                            paused=any(s["exit_code"] == 2 for s in status.values())), indent=2))
        if any(s["exit_code"] not in (0, 2) for s in status.values()):
            raise RuntimeError(f"Worker failed: {status}")
