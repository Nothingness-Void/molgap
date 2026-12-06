"""Build a held local Stage 3 package for the already-staged 500K inputs."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from build_stage2_kaggle import DFT_MANIFEST_SHA256, DFT_REF, EXPERIMENT, FIXED_REF, OWNER, ROOT, build_archive, dataset_ref
from engine import HERE, LOCAL, atomic_json_write, load_config
from eval_gates import M1_DATASET, M1_SHA256
from sidecar import FIXED_SHA, fixed_items

KERNEL = f"{OWNER}/molgap-demol3d-stage-3-t4x2-500k"
STAGE2_REF = f"{OWNER}/molgap-demol3d-s2-d3full-ckpt-v1"
STAGE2_CHECKPOINT_SHA256 = "c71201bd0ccc2475e4ec6e19c05f2e619ccad717784ccdc44f3449b303d66ded"
GATE2_SHA256 = "f267e4d5aa9f4560afac6c68b96cc1fe62614e2dcc029aab89fbf0ee3ec1709d"
DEFAULT_OUTPUT = Path("D:/molgap-artifacts/tgt-demol-3d-500k-20261205/stage3_kaggle_package")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-dataset", type=dataset_ref)
    parser.add_argument("--cells-dataset", type=dataset_ref)
    args = parser.parse_args()
    root = args.output.resolve()
    if root == HERE or (root.is_relative_to(ROOT) and not root.is_relative_to(HERE)):
        parser.error("Package output must be outside the checkout or inside this experiment")
    if root.exists() and not args.overwrite:
        parser.error(f"Package output already exists: {root} (use --overwrite)")

    archive, names = build_archive()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    datasets = [FIXED_REF, DFT_REF, M1_DATASET, STAGE2_REF]
    datasets.extend(x for x in (args.cells_dataset, args.resume_dataset) if x)
    metadata = dict(id=KERNEL, title="MolGap DeMol3D Stage 3 T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=datasets, competition_sources=[], kernel_sources=[], model_sources=[])
    release = dict(datasets=datasets, experiment=EXPERIMENT, archive_sha256=hashlib.sha256(archive).hexdigest(),
                   payload=base64.b85encode(archive).decode("ascii"), base_commit=commit, m1_sha256=M1_SHA256,
                   sidecar_manifest_sha256=DFT_MANIFEST_SHA256, fixed_manifest_sha256=FIXED_SHA,
                   stage2_checkpoint_sha256=STAGE2_CHECKPOINT_SHA256, gate2_sha256=GATE2_SHA256,
                   resume_dataset=args.resume_dataset, cells_dataset=args.cells_dataset, passes=load_config("stage3")["passes"])
    kernel = (HERE / "kernel_stage3.py").read_bytes() + f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
    compile(kernel, "kernel.py", "exec")
    fixed = Path(LOCAL["fixed"])
    fixed_shard = fixed / fixed_items(fixed)[0]["file"]
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stage3-package-", dir=root.parent) as scratch:
        script = Path(scratch) / "kernel.py"
        script.write_bytes(kernel)
        probe = subprocess.run([sys.executable, "-I", "-B", str(script), "--check-imports", str(fixed_shard)],
                               capture_output=True, text=True)
        if probe.returncode:
            raise RuntimeError(f"Isolated bundle check failed:\n{probe.stdout}\n{probe.stderr}")
        held = dict(status="HELD_FOR_PI", pushed=False, audit="pending", kernel=KERNEL, dataset_sources=datasets,
                    base_commit=commit, source_archive_sha256=release["archive_sha256"],
                    kernel_sha256=hashlib.sha256(kernel).hexdigest(), files=names, isolated_check=probe.stdout.strip())
        kernel_dir = root / "kernel"
        kernel_dir.mkdir(parents=True, exist_ok=args.overwrite)
        receipt = root / "HELD_FOR_PI.json"
        receipt.unlink(missing_ok=True)
        script.replace(kernel_dir / script.name)
        atomic_json_write(metadata, kernel_dir / "kernel-metadata.json")
        atomic_json_write(held, receipt)
    print(json.dumps(held, indent=2))


if __name__ == "__main__":
    main()
