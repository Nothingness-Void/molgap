"""Embedded Stage 1C launch template. Source and data bindings are set by submit.py."""
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time


def run():
    imports_only = sys.argv[1:] == ["--check-imports"]
    if not imports_only:
        names = [name.strip() for name in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()]
        print("GPU allocation:", names, flush=True)
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Stage 1C requires two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    archive = base64.b85decode(BINDINGS["payload"])
    if hashlib.sha256(archive).hexdigest() != BINDINGS["archive_sha"]:
        raise ValueError("Embedded source SHA256 mismatch")
    source = Path(tempfile.mkdtemp(prefix="stage1c-source-"))
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            path = (source / member.name).resolve()
            if not path.is_relative_to(source) or not member.isfile():
                raise ValueError("Unexpected embedded source member")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.extractfile(member).read())
    experiment = source / BINDINGS["experiment"]
    entry = experiment / "train.py"
    sys.path[:0] = [str(source / "src"), str(experiment)]
    import train
    import torch

    torch.manual_seed(train.SEED)
    observed_init = train.digest(train.JointModel())
    if imports_only:
        if observed_init != BINDINGS["local_init"]:
            raise ValueError("Embedded CPU initialization differs from the paired RTX smoke")
        print("Embedded source and CPU initialization verified", flush=True)
        return

    def mount(ref, witness):
        owner, slug = ref.split("/")
        root = Path("/kaggle/input")
        matches = [path for path in (root / "datasets" / owner / slug, root / slug) if (path / witness).is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one non-empty mount for {ref}")
        return matches[0]

    refs = BINDINGS["datasets"]
    roots = [mount(ref, witness) for ref, witness in zip(
        refs, ("manifest.json", "manifest.json", "coord_manifest.json"))]
    output = Path("/kaggle/working/stage1c")
    output.mkdir()
    workers = dict(zip(("0", "1"), train.ARMS))
    (output / "run_provenance.json").write_text(json.dumps(dict(
        source_commit=BINDINGS["commit"], source_archive_sha256=BINDINGS["archive_sha"],
        local_initialization_sha256=BINDINGS["local_init"], kaggle_initialization_sha256=observed_init,
        coordinate_sha256=BINDINGS["coord_sha"], dataset_mounts=refs, gpus=names,
        torch_version=torch.__version__, gpu_workers=workers)), encoding="utf-8")
    environment = dict(os.environ, PYTHONPATH=str(source / "src"), PYTHONHASHSEED="42",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       MOLGAP_TORCH_THREADS="2")
    command = [sys.executable, "-u", str(entry), "--dev", str(roots[1]), "--output", str(output)]
    active = {}
    try:
        for gpu, arm in workers.items():
            print(f"Launching {arm} on GPU {gpu} ({names[int(gpu)]})", flush=True)
            active[arm] = subprocess.Popen(
                [*command, "--train", str(roots[0]), "--coords", str(roots[2]), "--arm", arm,
                 "--coord-sha256", BINDINGS["coord_sha"], "--initialization-sha256", observed_init],
                env=dict(environment, CUDA_VISIBLE_DEVICES=gpu))
        while active:
            for arm, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                del active[arm]
                if code:
                    raise RuntimeError(f"T4 worker {arm} exited with code {code}")
            if active:
                time.sleep(2)
    finally:
        for process in active.values():
            process.terminate()
        for process in active.values():
            process.wait()
    subprocess.run([*command, "--finalize-only"], env=dict(environment, CUDA_VISIBLE_DEVICES=""), check=True)
    print("Both T4 workers completed. summary.json and decision.json written.", flush=True)


if __name__ == "__main__":
    run()
