"""Assemble the verified commit as a private Kaggle script with two pinned data mounts."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from molgap.training_reproducibility import atomic_json, sha256_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TITLE = "MolGap R1 ValPath T4x2 100K 20261203 s42"
OWNER = "nvoid912"
KERNEL = f"{OWNER}/molgap-r1-valpath-t4x2-100k-20261203-s42"
PATH_ASSETS = f"{OWNER}/molgap-r1-valpath-100k-assets-v1"
MOUNTS = [f"{OWNER}/pcqm4mv2-ogb-fixed-100k-v1",
          f"{OWNER}/pcqm4mv2-ogb-fixed-500k-scnet-v1", PATH_ASSETS]

EXPERIMENT_FILES = ("run.py", "model.py", "data.py", "decision.py", "protocol.md", "trajectory.json")
CORE_FILES = ("__init__.py", "constants.py", "gptrans.py", "gptrans_bond_local.py",
              "gptrans_bond_pair_norm.py", "gptrans_variants.py", "v4_runtime.py",
              "common/__init__.py", "common/io.py", "training/__init__.py", "training/core.py",
              "training_reproducibility.py")
BOOTSTRAP = r"""
import base64
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

names = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
if [name.strip() for name in names] != ["Tesla T4", "Tesla T4"]:
    raise RuntimeError(f"Two Tesla T4 GPUs are required, observed {names}")

print("Source commit", SOURCE_COMMIT, flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "torch-geometric==2.6.1", "ogb==1.3.6"], check=True)
with tempfile.TemporaryDirectory(prefix="molgap-rank1-") as work:
    root = Path(work)
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(SOURCE))) as archive:
        archive.extractall(root)
    environment = os.environ | {"PYTHONPATH": str(root / "src"),
                                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    subprocess.run([sys.executable, "-u", str(root / "run.py"), "kaggle",
                    "--cache", str(root / "topology.pt"),
                    "--pinned-assets", str(root / "pinned-assets.json")], check=True, env=environment)
"""


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def build(package, evidence, asset_proof):
    if git("status", "--porcelain"):
        raise ValueError("Commit the complete experiment before packaging")
    proof = {p: json.loads((evidence / p).read_text(encoding="utf-8"))
             for p in ("cpu_prechecks.json", "smoke/proof.json")}
    if not all(record["passed"] for record in proof.values()):
        raise ValueError("Both local gates must pass before packaging")
    review = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    for name in proof:
        if review["reports_sha256"][name] != sha256_file(evidence / name):
            raise ValueError(f"Committed verification does not bind {name}")
    for name in EXPERIMENT_FILES[:4]:
        if review["verified_source_sha256"][name] != sha256_file(HERE / name):
            raise ValueError(f"Committed verification does not bind {name}")
    assets = json.loads(asset_proof.read_text(encoding="utf-8"))
    if (assets["status"], assets["dataset"], assets["version"], assets["private"]) != (
            "REMOTE_SOURCE_BYTES_VERIFIED", PATH_ASSETS, 1, True):
        raise ValueError("Kaggle path assets require a private version-1 byte round-trip")
    pins = {record["path"]: record["sha256"] for record in assets["files"]}
    if set(pins) != {"gptrans.pt", "paths.bin"} or review["path_assets_roundtrip"] != assets:
        raise ValueError("Committed verification does not bind the path assets")
    commit = git("rev-parse", "HEAD").decode().strip()
    archive = BytesIO()
    paths = {f"src/molgap/{name}": f"src/molgap/{name}" for name in CORE_FILES}
    paths.update({name: f"{HERE.relative_to(ROOT).as_posix()}/{name}" for name in EXPERIMENT_FILES})
    with ZipFile(archive, "w") as bundle:
        for dest, relative in paths.items():
            bundle.writestr(ZipInfo(dest), git("show", f"{commit}:{relative}"),
                            compress_type=ZIP_DEFLATED)
        bundle.writestr(ZipInfo("pinned-assets.json"), json.dumps(pins), compress_type=ZIP_DEFLATED)
    encoded = base64.b85encode(archive.getvalue()).decode("ascii")
    source = f"SOURCE = {encoded!r}\nSOURCE_COMMIT = {commit!r}\n" + BOOTSTRAP
    compile(source, "kernel.py", "exec")
    slug = re.sub(r"[^a-z0-9]+", "-", TITLE.lower())
    if len(TITLE) > 50 or KERNEL != f"{OWNER}/{slug}":
        raise ValueError("Kaggle title and slug disagree")
    package.mkdir(parents=True, exist_ok=False)
    kernel = package / "kernel.py"
    kernel.write_bytes(source.encode("utf-8"))
    atomic_json(package / "kernel-metadata.json", dict(id=KERNEL, title=TITLE, code_file="kernel.py",
        language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False,
        enable_internet=True, dataset_sources=MOUNTS, competition_sources=[], kernel_sources=[]))
    atomic_json(package / "build.json", dict(source_commit=commit, kernel=KERNEL,
        kernel_py_sha256=sha256_file(kernel), dataset_sources=MOUNTS,
        metadata_sha256=sha256_file(package / "kernel-metadata.json"), accelerator="NvidiaTeslaT4"))
    print((package / "build.json").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--asset-proof", type=Path, required=True)
    args = parser.parse_args()
    build(args.package, args.evidence, args.asset_proof)
