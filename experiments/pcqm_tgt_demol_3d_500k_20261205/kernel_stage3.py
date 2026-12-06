"""Stage 3 Kaggle bootstrap for two D3_full seeds."""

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

ARM = "D3_full"
SEEDS = (42, 43)
WALL_CAP_S = 8.5 * 3600
SLACK_S = 1800
OUTPUT_NAME = "tgt_demol3d_s3_500k"
CLOUD_FIELDS = (
    "mae_k1_single_meV",
    "mae_k8_sample_m1_only_dropout_mean_meV",
    "mae_k8_sample_m1_m2_dropout_mean_meV",
    "m1_unchanged",
)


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


def mount(ref, *witnesses):
    owner, slug = ref.split("/")
    root = Path("/kaggle/input")
    picked = [p for p in (root / "datasets" / owner / slug, root / slug)
              if any((p / witness).is_file() for witness in witnesses)]
    if len(picked) != 1:
        raise ValueError(f"Expected one account-owned mount for {ref}: {picked}")
    return picked[0]


def restore_checkpoints(resume, output):
    for seed in SEEDS:
        arm = resume / f"seed{seed}" / ARM
        paused = arm / "PAUSED.json"
        if not (paused.is_file() or (arm / "gate3_cloud.json").is_file()):
            raise ValueError(f"Resume mount has no terminal status for seed {seed}")
        checkpoint = arm / "last_checkpoint.pt"
        if checkpoint.is_file():
            target = output / f"seed{seed}" / ARM
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint, target / checkpoint.name)
        elif not paused.is_file() or json.loads(paused.read_bytes())["completed"] != 0:
            raise ValueError(f"Missing resume checkpoint for seed {seed}")


def write_status(output, procs, started):
    status = {label: dict(exit_code=proc.returncode, paused=proc.returncode == 2, gate3_cloud=None)
              for label, proc in procs.items()}
    errors = {}
    for label, state in status.items():
        gate = output / label / ARM / "gate3_cloud.json"
        if state["exit_code"] not in (0, 2):
            errors[label] = f"worker exit code {state['exit_code']}"
        if state["exit_code"] != 0 and not gate.is_file():
            continue
        try:
            report = json.loads(gate.read_bytes())
            state["gate3_cloud"] = {field: report[field] for field in CLOUD_FIELDS}
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.setdefault(label, f"invalid {gate.name}: {error}")
    record = dict(status=status, paused=any(s["paused"] for s in status.values()),
                  elapsed_s=time.monotonic() - started, errors=errors)
    (output / "status.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if errors:
        raise RuntimeError(f"Stage 3 worker failed: {errors}")


def run():
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.monotonic()
    check = len(sys.argv) == 3 and sys.argv[1] == "--check-imports"
    names = []
    if not check:
        names = [n.strip() for n in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()]
        print("GPU allocation:", names, flush=True)
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    scratch = Path(__file__).resolve().parent if check else None
    with tempfile.TemporaryDirectory(prefix="demol3d-", dir=scratch) as path:
        source = Path(path)
        unpack(source)
        experiment = source / RELEASE["experiment"]
        sys.path[:0] = [str(source / "src"), str(experiment)]
        if check:
            import cells, molgap.pcqm_wedge, stage2_train, stage3_train
            from demol3d import DeMol3D
            from m1_models import TGTNet
            import torch

            for full in (True, False):
                DeMol3D(use_through_space=full)
            TGTNet("m1")
            data, slices = torch.load(sys.argv[2], map_location="cpu", weights_only=False, mmap=True)
            if not isinstance(data, molgap.pcqm_wedge.WedgeData) or len(slices["x"]) != 50_001:
                raise ValueError("Unexpected fixed shard payload")
            outside = [n for n, m in sys.modules.items() if n.split(".")[0] == "molgap"
                       and getattr(m, "__file__", None) and not Path(m.__file__).resolve().is_relative_to(source)]
            if outside:
                raise ValueError(f"molgap modules resolved outside the embedded source: {outside[:5]}")
            print("Embedded source imports and fixed 50K shard unpickling verified", flush=True)
            return
        from cells import build_cache, cache_path
        from sidecar import fixed_items, sha256_file

        fixed = mount(RELEASE["datasets"][0], "manifest.json")
        side = mount(RELEASE["datasets"][1], "sidecar_manifest.json")
        m1 = mount(RELEASE["datasets"][2], "m1.pt") / "m1.pt"
        m2 = mount(RELEASE["datasets"][3], "final_ema.pt") / "final_ema.pt"
        for witness, digest_key in (
            (fixed / "manifest.json", "fixed_manifest_sha256"),
            (side / "sidecar_manifest.json", "sidecar_manifest_sha256"),
            (m1, "m1_sha256"),
            (m2, "stage2_checkpoint_sha256"),
            (m2.with_name("gate2.json"), "gate2_sha256"),
        ):
            if sha256_file(witness) != RELEASE[digest_key]:
                raise ValueError(f"Mounted {witness} differs from the release")
        items = fixed_items(fixed)
        if RELEASE["cells_dataset"]:
            cell_root = mount(RELEASE["cells_dataset"], cache_path(Path(), items[0]).name)
            if any(not cache_path(cell_root, item).is_file() for item in items):
                raise ValueError(f"Incomplete mounted cell cache: {cell_root}")
        else:
            cell_root = Path("/kaggle/working/cells")
            print("CELL_BUILD", build_cache(fixed, cell_root, items, workers=4), flush=True)
        output = Path("/kaggle/working") / OUTPUT_NAME
        output.mkdir(parents=True, exist_ok=True)
        if RELEASE["resume_dataset"]:
            resume = mount(RELEASE["resume_dataset"], f"{OUTPUT_NAME}/status.json", "status.json")
            if (resume / OUTPUT_NAME / "status.json").is_file():
                resume /= OUTPUT_NAME
            restore_checkpoints(resume, output)
        provenance = {k: v for k, v in RELEASE.items() if k != "payload"}
        provenance.update(gpus=names, workers={f"seed{seed}": dict(gpu=gpu, seed=seed, arm=ARM)
                                              for gpu, seed in enumerate(SEEDS)})
        (output / "run_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        procs = {}
        try:
            for gpu, seed in enumerate(SEEDS):
                label = f"seed{seed}"
                ready = output / f"{label}.ready"
                ready.unlink(missing_ok=True)
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"), PYTHONHASHSEED=str(seed),
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                wall = max(0.001, WALL_CAP_S - (time.monotonic() - started) - SLACK_S)
                command = [sys.executable, "-u", str(experiment / "stage3_train.py"), "--arm", ARM, "--seed", str(seed),
                           "--fixed", str(fixed), "--sidecar-dir", str(side),
                           "--train-manifest", str(side / "train_manifest.json"), "--dev-dir", str(side),
                           "--dev-manifest", str(side / "dev_manifest.json"), "--out", str(output / label),
                           "--cells", str(cell_root), "--m1", str(m1), "--m2", str(m2),
                           "--passes", str(RELEASE["passes"]), "--wall-seconds", str(wall), "--ready-file", str(ready)]
                print(f"Launching GPU {gpu} {label} {ARM} (wall budget {wall / 3600:.2f} h)", flush=True)
                proc = procs[label] = subprocess.Popen(command, env=env)
                while proc.poll() is None and not ready.is_file():
                    time.sleep(2)
            for proc in procs.values():
                proc.wait()
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs.values():
                proc.wait()
        write_status(output, procs, started)
