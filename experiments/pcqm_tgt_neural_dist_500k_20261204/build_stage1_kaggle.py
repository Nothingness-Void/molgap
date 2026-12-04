"""Stage the Kaggle 2 (kaseichou) Stage 1 dual-T4 package locally. HELD_FOR_PI: this script never contacts Kaggle."""
import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from molgap.distillation import atomic_json_write
from molgap.source_dependencies import discover_source_dependencies

from engine import HERE, LOCAL
from sidecar import FIXED_SHA, SDF_SHA, read_json, sha256_file, sidecar_shards

ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT).as_posix()
OWNER = "kaseichou"
FIXED_REF = f"{OWNER}/pcqm4mv2-ogb-fixed-500k-scnet-v1"
DATASET = f"{OWNER}/molgap-tgt-dft-sidecar-500k-v1"
KERNEL = f"{OWNER}/molgap-tgt-m1-dist-t4x2-500k-s42"
FILES = ("sidecar.py", "noise.py", "models.py", "engine.py", "eval_gates.py", "stage1_train.py", "stage2_train.py",
         "stage3_train.py", "kernel_stage1.py", "train_config.json", "protocol.md", "trajectory.json")
EXTRA_SOURCE_ROOTS = ("src/molgap/pcqm_wedge.py",)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build_dataset(directory):
    directory.mkdir(parents=True)
    records = []
    for path, record in sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"]):
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Shard digest differs from its manifest: {path}")
        shutil.copyfile(path, directory / path.name)
        records.append(dict(file=path.name, sha256=record["sha256"], bytes=path.stat().st_size,
                            role="train" if int(path.stem[-4:]) < 10 else "development"))
    for name, source in (("train_manifest.json", LOCAL["train_manifest"]), ("dev_manifest.json", LOCAL["dev_manifest"])):
        shutil.copyfile(source, directory / name)
    atomic_json_write(dict(format="molgap-tgt-dft-sidecar-500k-v1", shards=records, sdf_archive_sha256=SDF_SHA,
                           fixed_topology_manifest_sha256=FIXED_SHA,
                           train_manifest_sha256=sha256_file(directory / "train_manifest.json"),
                           dev_manifest_sha256=sha256_file(directory / "dev_manifest.json"),
                           rows=dict(train=[0, 500_000], development=[500_000, 550_000])), directory / "sidecar_manifest.json")
    atomic_json_write(dict(id=DATASET, title="molgap-tgt-dft-sidecar-500k-v1", licenses=[dict(name="CC-BY-SA-4.0")]),
                      directory / "dataset-metadata.json")
    return sum(p.stat().st_size for p in directory.iterdir())


def build_archive():
    roots = [f"{EXPERIMENT}/{name}" for name in FILES] + list(EXTRA_SOURCE_ROOTS)
    closure = discover_source_dependencies(ROOT, roots).source_files
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=9) as bundle:
        for name in sorted(set(closure) | set(roots)):
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), sorted(set(closure) | set(roots))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if git("status", "--porcelain") and not args.allow_dirty:
        raise SystemExit("Commit the experiment before staging; the kernel pins the source commit")
    commit = git("rev-parse", "HEAD")
    root = args.output
    if root.exists():
        raise SystemExit(f"Refusing to overwrite {root}")
    dataset_bytes = build_dataset(root / "dataset")
    archive, names = build_archive()
    kernel_dir = root / "kernel"
    kernel_dir.mkdir()
    metadata = dict(id=KERNEL, title="MolGap TGT M1 Dist T4x2 500K s42", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=[FIXED_REF, DATASET], competition_sources=[], kernel_sources=[], model_sources=[])
    atomic_json_write(metadata, kernel_dir / "kernel-metadata.json")
    release = dict(owner=OWNER, datasets=metadata["dataset_sources"], experiment=EXPERIMENT,
                   payload=base64.b85encode(archive).decode("ascii"), archive_sha256=hashlib.sha256(archive).hexdigest(),
                   source_commit=commit, sidecar_manifest_sha256=sha256_file(root / "dataset/sidecar_manifest.json"),
                   fixed_manifest_sha256=FIXED_SHA, arms=["M1_molmean", "M1_softbin"], passes=60, seed=42)
    kernel = (HERE / "kernel_stage1.py").read_bytes().replace(b"\r\n", b"\n") + \
        f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
    compile(kernel, "kernel.py", "exec")
    (kernel_dir / "kernel.py").write_bytes(kernel)
    probe = subprocess.run([sys.executable, "-I", str(kernel_dir / "kernel.py"), "--check-imports"],
                           capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError(f"Embedded source failed its import check:\n{probe.stdout[-800:]}\n{probe.stderr[-2000:]}")
    atomic_json_write(dict(
        status="HELD_FOR_PI", pushed=False, source_commit=commit, kernel=KERNEL, dataset=DATASET,
        dataset_files=sorted(p.name for p in (root / "dataset").iterdir()), dataset_bytes=dataset_bytes,
        kernel_py_bytes=len(kernel), kernel_py_sha256=hashlib.sha256(kernel).hexdigest(), archive_sha256=release["archive_sha256"],
        embedded_files=names, import_check=probe.stdout.strip(),
        not_run=["shared check_release_inputs probe (needs an ExperimentSpec data declaration)", "Kaggle quota / dataset upload / push"]),
        root / "HELD_FOR_PI.json")
    print(json.dumps(read_json(root / "HELD_FOR_PI.json"), indent=1))


if __name__ == "__main__":
    main()
