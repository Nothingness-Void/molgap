"""Stage 2 Kaggle bootstrap for D3_full and D3_local."""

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

ARMS = ("D3_full", "D3_local")
WALL_CAP_S = 8.5 * 3600
SLACK_S = 900  # Reserve time for final controls and artifact collection.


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

            for arm in ARMS:
                DeMol3D(use_through_space=arm == "D3_full")
            TGTNet("m1")
            import torch
            data, slices = torch.load(sys.argv[2], map_location="cpu", weights_only=False, mmap=True)
            if not isinstance(data, molgap.pcqm_wedge.WedgeData) or len(slices["x"]) != 50_001:
                raise ValueError("Unexpected fixed shard payload")
            outside = [n for n, m in sys.modules.items() if n.split(".")[0] == "molgap"
                       and getattr(m, "__file__", None) and not Path(m.__file__).resolve().is_relative_to(source)]
            if outside:
                raise ValueError(f"molgap modules resolved outside the embedded source: {outside[:5]}")
            print("Embedded source imports and fixed 50K shard unpickling verified", flush=True)
            return
        fixed = mount(RELEASE["datasets"][0], "manifest.json")
        side = mount(RELEASE["datasets"][1], "sidecar_manifest.json")
        if hashlib.sha256((side / "sidecar_manifest.json").read_bytes()).hexdigest() != RELEASE["sidecar_manifest_sha256"]:
            raise ValueError("Sidecar manifest differs from the staged dataset")
        if hashlib.sha256((fixed / "manifest.json").read_bytes()).hexdigest() != RELEASE["fixed_manifest_sha256"]:
            raise ValueError("Fixed dataset manifest differs from the release")
        from cells import build_cache, cache_path
        from sidecar import fixed_items, sha256_file

        m1 = mount(RELEASE["datasets"][2], "m1.pt") / "m1.pt"
        if sha256_file(m1) != RELEASE["m1_sha256"]:
            raise ValueError("Mounted M1 checkpoint differs from the release")
        items = fixed_items(fixed)
        if RELEASE["cells_dataset"]:
            witness = cache_path(Path(), items[0]).name
            cell_root = mount(RELEASE["cells_dataset"], witness)
            if any(not cache_path(cell_root, item).is_file() for item in items):
                raise ValueError(f"Incomplete mounted cell cache: {cell_root}")
        else:
            cell_root = Path("/kaggle/working/cells")
            print("CELL_BUILD", build_cache(fixed, cell_root, items, workers=4), flush=True)
        output = Path("/kaggle/working/tgt_demol3d_500k")
        output.mkdir(parents=True, exist_ok=True)
        if RELEASE["resume_dataset"]:
            resume = mount(RELEASE["resume_dataset"], "tgt_demol3d_500k/status.json") / "tgt_demol3d_500k"
            for arm in ARMS:
                source_arm = resume / arm
                paused = source_arm / "PAUSED.json"
                if not (paused.is_file() or (source_arm / "gate2.json").is_file()):
                    raise ValueError(f"Resume mount has no terminal status for {arm}")
                (output / arm).mkdir(exist_ok=True)
                checkpoint = source_arm / "last_checkpoint.pt"
                if checkpoint.is_file():
                    shutil.copyfile(checkpoint, output / arm / checkpoint.name)
                elif not paused.is_file() or json.loads(paused.read_bytes())["completed"] != 0:
                    raise ValueError(f"Missing resume checkpoint for {arm}")
        (output / "run_provenance.json").write_text(json.dumps(
            {k: v for k, v in RELEASE.items() if k != "payload"} | {"gpus": names, "arms": dict(enumerate(ARMS))}, indent=2))
        procs, status = {}, {}
        try:
            for gpu, arm in enumerate(ARMS):
                ready = output / f"{arm}.ready"
                ready.unlink(missing_ok=True)
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"), PYTHONHASHSEED="42",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                wall = max(0.001, WALL_CAP_S - (time.monotonic() - started) - SLACK_S)
                command = [sys.executable, "-u", str(experiment / "stage2_train.py"), "--arm", arm, "--fixed", str(fixed),
                           "--sidecar-dir", str(side), "--train-manifest", str(side / "train_manifest.json"),
                           "--dev-dir", str(side), "--dev-manifest", str(side / "dev_manifest.json"),
                           "--out", str(output), "--cells", str(cell_root), "--m1", str(m1),
                           "--passes", str(RELEASE["passes"]), "--wall-seconds", str(wall), "--ready-file", str(ready)]
                print(f"Launching GPU {gpu} {arm} (wall budget {wall / 3600:.2f} h)", flush=True)
                procs[arm] = subprocess.Popen(command, env=env)
                deadline = time.time() + 900
                while not ready.exists():  # serialized startup: one data load / cohort build at a time
                    code = procs[arm].poll()
                    if code is not None:
                        status[arm] = dict(failed_at_startup=code)
                        break
                    if time.time() > deadline:  # still loading and healthy: do not mislabel it as failed
                        status[arm] = dict(slow_startup_s=900)
                        break
                    time.sleep(2)
            while any(p.poll() is None for p in procs.values()):
                time.sleep(5)  # a failed worker never stops the survivor
        finally:
            for p in procs.values():
                if p.poll() is None:
                    p.terminate()
                    p.wait()
        status = {arm: dict(status.get(arm, {}), exit_code=p.returncode) for arm, p in procs.items()}
        record = dict(status=status, paused=any(s["exit_code"] == 2 for s in status.values()), gate2={},
                      elapsed_s=time.monotonic() - started)
        (output / "status.json").write_text(json.dumps(record, indent=2))  # first: a bad gate2.json must not lose it
        for arm in ARMS:
            gate = output / arm / "gate2.json"
            record["gate2"][arm] = None
            if not gate.is_file():
                continue
            try:
                passed = json.loads(gate.read_text(encoding="utf-8"))["pass"]
                if not isinstance(passed, bool):
                    raise ValueError("Gate 2 pass must be a boolean")
                record["gate2"][arm] = passed
            except (OSError, ValueError, KeyError, TypeError) as error:
                record["gate2"][arm] = f"UNREADABLE: {type(error).__name__}"
        (output / "status.json").write_text(json.dumps(record, indent=2))
        if all(isinstance(record["gate2"][arm], bool) for arm in ARMS):
            results = [json.loads((output / arm / "gate2.json").read_bytes()) for arm in ARMS]
            record["full_minus_local_clean_meV"] = results[0]["clean_dft_mae_meV"] - results[1]["clean_dft_mae_meV"]
            (output / "status.json").write_text(json.dumps(record, indent=2))
        if any(state["exit_code"] not in (0, 2) for state in status.values()):
            raise RuntimeError(f"Stage 2 worker failed: {status}")
