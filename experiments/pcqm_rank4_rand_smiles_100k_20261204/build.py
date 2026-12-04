"""Stage the local-only Kaggle 1 dataset and immutable committed source kernel."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import ASSET_FILES, atomic_json, sha256, verified_assets

ROOT = HERE.parents[1]
DESTINATION = Path("D:/molgap-artifacts/rank4-rand-smiles-100k-20261204")
OWNER = "nothingnessvoid"
TITLE = "MolGap R4 Rand SMILES T4x2 100K 20261204"
KERNEL = f"{OWNER}/{re.sub(r'[^a-z0-9]+', '-', TITLE.lower())}"
DATASET = f"{OWNER}/molgap-r4-rand-smiles-100k-assets-v1"
SOURCE = ("tokenizer.py", "data.py", "model.py", "run.py", "build.py", "analyze.py",
          "train_config.json", "protocol.md", "trajectory.json", "costs/planned.json", "verification.json")
CORE = ("__init__.py", "constants.py", "common/__init__.py", "common/io.py", "training_reproducibility.py")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def build(destination):
    if git("status", "--porcelain"):
        raise ValueError("Stage the Kaggle package from a clean, committed checkout")
    commit = git("rev-parse", "HEAD").decode().strip()
    prefix = HERE.relative_to(ROOT).as_posix()
    proof = json.loads(git("show", f"{commit}:{prefix}/verification.json"))
    assets = destination / "dataset"
    pins = proof["asset_sha256"]
    identity = verified_assets(assets, pins)
    if identity != proof["asset_identity"]:
        raise ValueError("Sequence data differs from the proof")
    for arm, instance in proof["gpu"]["arms"].items():
        for name, digest in instance["summary"]["runtime"]["code"].items():
            if sha256(HERE / name) != digest:
                raise ValueError(f"{arm} proof covers different {name} source bytes")

    archive = BytesIO()
    paths = {name: f"{prefix}/{name}" for name in SOURCE}
    paths.update({f"src/molgap/{name}": f"src/molgap/{name}" for name in CORE})
    with ZipFile(archive, "w") as bundle:
        for output, relative in paths.items():
            bundle.writestr(ZipInfo(output), git("show", f"{commit}:{relative}"), compress_type=ZIP_DEFLATED)
        bundle.writestr(ZipInfo("pinned-assets.json"), json.dumps(pins, sort_keys=True), compress_type=ZIP_DEFLATED)
    source = git("show", f"{commit}:{prefix}/kernel.py").decode("utf-8")
    payload = base64.b85encode(archive.getvalue()).decode("ascii")
    source += f"\n\nif __name__ == '__main__':\n    launch({payload!r}, {commit!r}, {DATASET!r})\n"
    compile(source, "kernel.py", "exec")

    kernel = destination / "kernel"
    kernel.mkdir(exist_ok=True)
    (kernel / "kernel.py").write_bytes(source.encode())
    atomic_json(kernel / "kernel-metadata.json", dict(id=KERNEL, title=TITLE, code_file="kernel.py",
                language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False,
                machine_shape="NvidiaTeslaT4", enable_internet=False, dataset_sources=[DATASET],
                competition_sources=[], kernel_sources=[]))
    atomic_json(assets / "dataset-metadata.json", dict(id=DATASET, title="MolGap R4 Rand SMILES 100K Assets v1",
                licenses=[{"name": "CC-BY-4.0"}]))
    files = [assets / name for name in ASSET_FILES + ("dataset-metadata.json",)]
    files.extend(kernel / name for name in ("kernel.py", "kernel-metadata.json"))
    manifest = dict(source_commit=commit, dataset=DATASET, kernel=KERNEL, accelerator="Tesla T4 x2",
                    status="HELD_FOR_PI" if proof["passed"] else "HELD_LOCAL_GATE_FAILED",
                    total_bytes=sum(path.stat().st_size for path in files),
                    files={path.relative_to(destination).as_posix(): sha256(path) for path in files})
    atomic_json(destination / "build.json", manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    build(parser.parse_args().destination)
