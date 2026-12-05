"""Build a held local Stage 2 package for the already-staged 500K inputs."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from molgap.distillation import atomic_json_write
from molgap.source_dependencies import discover_source_dependencies

from engine import HERE, LOCAL, SOURCE_FILES, load_config
from eval_gates import M1_DATASET, M1_SHA256
from sidecar import FIXED_SHA, fixed_items

ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT).as_posix()
OWNER = "kaseichou"
FIXED_REF = f"{OWNER}/pcqm4mv2-ogb-fixed-500k-scnet-v1"
DFT_REF = f"{OWNER}/molgap-tgt-dft-sidecar-500k-v1"
DFT_MANIFEST_SHA256 = "7de5ad0338b0d8bb45fa7f9c9033bf49bed99b3c6289fba809792612d3242f8f"
KERNEL = f"{OWNER}/molgap-tgt-demol3d-s2-t4x2-500k-20261205"


def dataset_ref(value):
    if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", value):
        raise argparse.ArgumentTypeError("Expected a Kaggle dataset reference in owner/slug form")
    return value


def build_archive():
    roots = [f"{EXPERIMENT}/{name}" for name in (*SOURCE_FILES, "protocol.md", "trajectory.json")]
    roots.append("src/molgap/pcqm_wedge.py")  # Fixed-shard pickle owner.
    names = sorted(set(discover_source_dependencies(ROOT, roots).source_files) | set(roots))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=9) as bundle:
        for name in names:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "kaggle_stage2")
    parser.add_argument("--resume-dataset", type=dataset_ref)
    parser.add_argument("--cells-dataset", type=dataset_ref)
    args = parser.parse_args()
    root = args.output.resolve()
    if root == HERE or not root.is_relative_to(HERE):
        parser.error("Package output must be a subdirectory of this experiment")
    archive, names = build_archive()
    kernel_dir = root / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    datasets = [FIXED_REF, DFT_REF, M1_DATASET] + [x for x in (args.cells_dataset, args.resume_dataset) if x]
    metadata = dict(id=KERNEL, title="MolGap DeMol3D Stage 2 T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=datasets, competition_sources=[], kernel_sources=[], model_sources=[])
    atomic_json_write(metadata, kernel_dir / "kernel-metadata.json")
    release = dict(datasets=datasets, experiment=EXPERIMENT, archive_sha256=hashlib.sha256(archive).hexdigest(),
                   payload=base64.b85encode(archive).decode("ascii"), base_commit=commit, m1_sha256=M1_SHA256,
                   sidecar_manifest_sha256=DFT_MANIFEST_SHA256, fixed_manifest_sha256=FIXED_SHA,
                   resume_dataset=args.resume_dataset, cells_dataset=args.cells_dataset, passes=load_config("stage2")["passes"])
    kernel = (HERE / "kernel_stage2.py").read_bytes() + f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
    compile(kernel, "kernel.py", "exec")
    script = kernel_dir / "kernel.py"
    script.write_bytes(kernel)
    fixed = Path(LOCAL["fixed"])
    probe = subprocess.run([sys.executable, "-I", "-B", str(script), "--check-imports",
                            str(fixed / fixed_items(fixed)[0]["file"])], capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError(f"Isolated bundle check failed:\n{probe.stdout}\n{probe.stderr}")
    held = dict(status="HELD_FOR_PI", pushed=False, audit="pending", kernel=KERNEL, dataset_sources=datasets,
                base_commit=commit, source_archive_sha256=release["archive_sha256"],
                kernel_sha256=hashlib.sha256(kernel).hexdigest(), files=names, isolated_check=probe.stdout.strip())
    atomic_json_write(held, root / "HELD_FOR_PI.json")
    print(json.dumps(held, indent=2))


if __name__ == "__main__":
    main()

