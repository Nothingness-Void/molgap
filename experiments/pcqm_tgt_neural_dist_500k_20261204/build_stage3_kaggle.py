"""Stage the Stage 3 Dual-T4 kernel and its private checkpoint dataset locally for Pi."""
import argparse
import base64
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from molgap.source_dependencies import discover_source_dependencies

from build_stage2_kaggle import SHARD_PROBE, git
from engine import HERE, LOCAL, atomic_json_write, load_config
from sidecar import FIXED_SHA, sha256_file

ROOT = HERE.parents[1]
EXPERIMENT = HERE.relative_to(ROOT).as_posix()
ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
DEFAULT_OUTPUT = ARTIFACTS / "kaggle_stage3"
SIDECAR_MANIFEST = ARTIFACTS / "kaggle_stage2" / "dataset" / "sidecar_manifest.json"
FILES = ("sidecar.py", "noise.py", "models.py", "engine.py", "eval_gates.py", "stage2_train.py", "stage3_train.py",
         "kernel_stage3.py", "train_config.json", "protocol.md", "trajectory.json")
EXTRA_SOURCE_ROOTS = ("src/molgap/pcqm_wedge.py",)


def build_archive():
    roots = [f"{EXPERIMENT}/{name}" for name in FILES] + list(EXTRA_SOURCE_ROOTS)
    names = sorted(set(discover_source_dependencies(ROOT, roots).source_files) | set(roots))
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for name in names:
                data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue(), names


def validate_checkpoint(role, path):
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("weights") != "ema" or not isinstance(saved.get("model"), dict):
        raise ValueError(f"{role} checkpoint must be an EMA final_ema.pt: {path}")
    has_dist_in = any(k.startswith("dist_in.") for k in saved["model"])
    if role == "m1" and has_dist_in:
        raise ValueError(f"Expected Stage 1 M1 checkpoint without dist_in, got M2-like weights: {path}")
    if role == "m2" and not has_dist_in:
        raise ValueError(f"Expected Stage 2 M2 checkpoint with dist_in, got M1-like weights: {path}")


def build_dataset(directory, dataset, checkpoints):
    directory.mkdir()
    digests = {}
    for name, source in checkpoints.items():
        validate_checkpoint("m1" if name == "m1.pt" else "m2", source)
        dest = directory / name
        shutil.copyfile(source, dest)
        digests[name] = sha256_file(dest)
    atomic_json_write(dict(format="molgap-tgt-stage3-ckpts-v1", checkpoints=digests), directory / "ckpt_manifest.json")
    atomic_json_write(dict(id=dataset, title=dataset.split("/")[1], licenses=[dict(name="CC-BY-SA-4.0")]),
                      directory / "dataset-metadata.json")
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="nothingnessvoid")
    parser.add_argument("--m1", required=True, type=Path)
    parser.add_argument("--m2-arm0", required=True, type=Path)
    parser.add_argument("--m2-arm1", required=True, type=Path)
    parser.add_argument("--arm0-name", default="M3_sigma020")
    parser.add_argument("--arm1-name", default="M3_sigma015")
    parser.add_argument("--arm0-mode", choices=("argmax", "sample"), default="argmax")
    parser.add_argument("--arm1-mode", choices=("argmax", "sample"), default="argmax")
    parser.add_argument("--passes", type=int, default=None, help="default: train_config stage3.passes")
    parser.add_argument("--ckpt-dataset-slug", default="molgap-tgt-stage3-ckpts-500k-v1")
    parser.add_argument("--kernel-slug", default="molgap-tgt-m3-pure2d-t4x2-500k-s42")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dry-run staging on an uncommitted worktree")
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for value in (args.owner, args.ckpt_dataset_slug, args.kernel_slug, args.arm0_name, args.arm1_name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
            parser.error(f"Invalid owner, slug or arm name: {value!r}")
    if args.arm0_name.casefold() == args.arm1_name.casefold():
        parser.error("Arm names must be distinct")
    config = load_config("stage3")
    passes = config["passes"] if args.passes is None else args.passes
    if passes < 1:
        parser.error("--passes must be positive")

    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    fixed = Path(LOCAL["fixed"])
    if sha256_file(fixed / "manifest.json") != FIXED_SHA:
        raise ValueError("Local fixed manifest differs from the 500K contract")
    sidecar_bytes = SIDECAR_MANIFEST.read_bytes()
    if json.loads(sidecar_bytes)["fixed_topology_manifest_sha256"] != FIXED_SHA:
        raise ValueError("Stage 2 sidecar manifest binds different fixed topology")
    sidecar_sha = hashlib.sha256(sidecar_bytes).hexdigest()
    fixed_ref = f"{args.owner}/pcqm4mv2-ogb-fixed-500k-scnet-v1"
    sidecar_ref = f"{args.owner}/molgap-tgt-dft-sidecar-500k-v1"
    dataset = f"{args.owner}/{args.ckpt_dataset_slug}"
    if dataset in (fixed_ref, sidecar_ref):
        parser.error("Checkpoint dataset slug must differ from the existing dataset slugs")
    kernel_ref = f"{args.owner}/{args.kernel_slug}"
    archive, names = build_archive()
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal", "--", *names))
    if dirty and not args.allow_dirty:
        raise SystemExit("Commit the experiment before staging; the kernel pins the source commit (pass --allow-dirty for dry runs)")
    checkpoints = {"m1.pt": args.m1, "m2_arm0.pt": args.m2_arm0, "m2_arm1.pt": args.m2_arm1}
    arms = [dict(name=args.arm0_name, train_dist_mode=args.arm0_mode),
            dict(name=args.arm1_name, train_dist_mode=args.arm1_mode)]
    title = "MolGap TGT M3 Pure2D T4x2 500K s42" if args.kernel_slug == "molgap-tgt-m3-pure2d-t4x2-500k-s42" else args.kernel_slug
    metadata = dict(id=kernel_ref, title=title, code_file="kernel.py",
                    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False,
                    enable_internet=True, dataset_sources=[fixed_ref, sidecar_ref, dataset], competition_sources=[],
                    kernel_sources=[], model_sources=[])

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage3-", dir=output.parent) as temporary:
        root = Path(temporary) / "package"
        root.mkdir()
        dataset_dir, kernel_dir = root / "dataset", root / "kernel"
        digests = build_dataset(dataset_dir, dataset, checkpoints)
        release = dict(owner=args.owner, datasets=metadata["dataset_sources"], experiment=EXPERIMENT,
                       payload=base64.b85encode(archive).decode("ascii"), archive_sha256=hashlib.sha256(archive).hexdigest(),
                       source_commit=commit, source_worktree_dirty=dirty, fixed_manifest_sha256=FIXED_SHA,
                       sidecar_manifest_sha256=sidecar_sha, ckpt_manifest_sha256=sha256_file(dataset_dir / "ckpt_manifest.json"),
                       arms=arms, passes=passes, seed=config["seed"])
        kernel_dir.mkdir()
        atomic_json_write(metadata, kernel_dir / "kernel-metadata.json")
        template = (HERE / "kernel_stage3.py").read_bytes().replace(b"\r\n", b"\n")
        kernel = template + f"\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n    run()\n".encode()
        compile(kernel, "kernel.py", "exec")
        kernel_path = kernel_dir / "kernel.py"
        kernel_path.write_bytes(kernel)

        probe = subprocess.run([sys.executable, "-I", str(kernel_path), "--check-imports"], capture_output=True, text=True)
        if probe.returncode:
            raise RuntimeError(f"Embedded source failed its import check:\n{probe.stdout}\n{probe.stderr}")
        unpickle_checks = []
        for shard in (fixed / "train" / "train_shard_0000.pt", fixed / "train" / "train_shard_0010.pt"):
            unpickle = subprocess.run([sys.executable, "-I", "-c", SHARD_PROBE, str(kernel_path), str(shard)],
                                      capture_output=True, text=True)
            if unpickle.returncode:
                raise RuntimeError(f"Embedded source failed isolated shard unpickling ({shard.name}):\n{unpickle.stdout}\n{unpickle.stderr}")
            unpickle_checks.append(unpickle.stdout.strip())
        record = {k: v for k, v in release.items() if k != "payload"}
        record.update(status="HELD_FOR_PI", pushed=False, kernel=kernel_ref, dataset=dataset, dataset_private=True,
                      checkpoint_sha256=digests, dataset_files=sorted(p.name for p in dataset_dir.iterdir()),
                      dataset_bytes=sum(p.stat().st_size for p in dataset_dir.iterdir()), kernel_py_bytes=len(kernel),
                      kernel_py_sha256=hashlib.sha256(kernel).hexdigest(), embedded_files=names,
                      import_check=probe.stdout.strip(), unpickling_check="; ".join(unpickle_checks))
        atomic_json_write(record, root / "HELD_FOR_PI.json")
        root.rename(output)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
