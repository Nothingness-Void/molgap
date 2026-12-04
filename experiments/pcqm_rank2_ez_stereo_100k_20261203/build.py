"""Build the private Kaggle package from the committed experiment and local assets."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from molgap.training_reproducibility import atomic_json, sha256_file
from molgap.v4_runtime import normalized_source_sha256


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import WALL_LIMIT, smoke_training_passed

ROOT = HERE.parents[1]
TITLE = "MolGap R2 EZStereo T4x2 100K 20261203 s42"
REQUESTED_TITLE = "MolGap R2 EZ Stereo T4x2 100K 20261203 s42"
OWNER = "nothingnessvoid"
KERNEL = f"{OWNER}/molgap-r2-ezstereo-t4x2-100k-20261203-s42"
EZ_ASSETS = f"{OWNER}/molgap-r2-ezstereo-100k-assets-v1"
MOUNTS = [f"{OWNER}/pcqm4mv2-ogb-fixed-100k-v1", f"{OWNER}/pcqm4mv2-ogb-fixed-500k-scnet-v1", EZ_ASSETS]

EXPERIMENT_FILES = ("run.py", "model.py", "data.py", "decision.py", "cpu.py", "protocol.md", "trajectory.json",
                    "verification.json", "costs/planned.json")
CORE_FILES = ("__init__.py", "constants.py", "gptrans.py", "gptrans_bond_local.py",
              "gptrans_bond_pair_norm.py", "gptrans_variants.py", "v4_runtime.py",
              "common/__init__.py", "common/io.py", "training/__init__.py", "training/core.py",
              "training_reproducibility.py")
ASSET_FILES = ("initialization.pt", "ez_cache.npz", "families.json")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def build(package, evidence):
    if git("status", "--porcelain"):
        raise ValueError("Commit the complete experiment before packaging")
    review = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    for relative, expected in review["reports_sha256"].items():
        if sha256_file(evidence / relative) != expected:
            raise ValueError(f"Committed verification does not bind {relative}")
    cpu, smoke, timing = (json.loads((evidence / path).read_text(encoding="utf-8"))
                          for path in ("cpu_prechecks.json", "smoke/proof.json", "matched_timing.json"))
    if (cpu["passed"] is not True or smoke["passed"] is not True or timing["passed"] is not True
            or not smoke_training_passed(smoke["arms"])
            or not 0 < smoke["projected_T4x2_wall_hours"] * 3600 <= WALL_LIMIT):
        raise ValueError("The CPU and RTX 5060 gates must pass")
    if len({report["topology_sha256"] for report in (cpu, smoke, timing)}) != 1 or not (
            cpu["stereo_cache_sha256"] == smoke["stereo_cache_sha256"] == review["assets_sha256"]["ez_cache.npz"]):
        raise ValueError("CPU and RTX 5060 proofs must cover the verified cache")
    for relative, expected in review["verified_source_sha256"].items():
        if normalized_source_sha256(HERE / relative) != expected:
            raise ValueError(f"Committed verification does not bind {relative}")
    assets = evidence / "assets"
    pins = {name: sha256_file(assets / name) for name in ASSET_FILES}
    if pins != review["assets_sha256"]:
        raise ValueError("Asset bytes differ from the verified cache and initialization")

    commit = git("rev-parse", "HEAD").decode().strip()
    prefix = HERE.relative_to(ROOT).as_posix()
    paths = {f"src/molgap/{name}": f"src/molgap/{name}" for name in CORE_FILES}
    paths.update({name: f"{prefix}/{name}" for name in EXPERIMENT_FILES})
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        for dest, relative in paths.items():
            bundle.writestr(ZipInfo(dest), git("show", f"{commit}:{relative}"), compress_type=ZIP_DEFLATED)
        bundle.writestr(ZipInfo("pinned-assets.json"), json.dumps(pins), compress_type=ZIP_DEFLATED)
    encoded = base64.b85encode(archive.getvalue()).decode("ascii")
    bootstrap = git("show", f"{commit}:{prefix}/kernel.py").decode("utf-8")
    source = f"{bootstrap}\n\nif __name__ == '__main__':\n    launch({encoded!r}, {commit!r})\n"
    compile(source, "kernel.py", "exec")
    slug = re.sub(r"[^a-z0-9]+", "-", TITLE.lower())
    if len(TITLE) > 50 or KERNEL != f"{OWNER}/{slug}":
        raise ValueError("Kaggle title and slug disagree")
    package.mkdir(parents=True, exist_ok=True)
    kernel = package / "kernel.py"
    kernel.write_bytes(source.encode("utf-8"))
    metadata = package / "kernel-metadata.json"
    atomic_json(metadata, dict(id=KERNEL, title=TITLE, code_file="kernel.py",
        language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False,
        machine_shape="NvidiaTeslaT4", enable_internet=True, dataset_sources=MOUNTS,
        competition_sources=[], kernel_sources=[]))
    atomic_json(assets / "dataset-metadata.json", dict(id=EZ_ASSETS,
        title="MolGap R2 EZ Stereo 100K Assets v1", licenses=[{"name": "CC-BY-4.0"}]))
    atomic_json(package / "build.json", dict(source_commit=commit, kernel=KERNEL, title=TITLE,
        requested_title=REQUESTED_TITLE,
        kernel_py_sha256=sha256_file(kernel), dataset_sources=MOUNTS,
        asset_sha256=pins, asset_bytes=sum((assets / name).stat().st_size for name in ASSET_FILES),
        metadata_sha256=sha256_file(metadata), accelerator="NvidiaTeslaT4"))
    print((package / "build.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    build(args.package, args.evidence)
