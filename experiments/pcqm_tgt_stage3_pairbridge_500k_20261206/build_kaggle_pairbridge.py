"""Build and probe the Experiment E Kaggle 3 package locally."""

import argparse
import base64
import gzip
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pairbridge_train import ARTIFACTS, BASELINE, CHECKPOINTS, HERE, engine, train_config
from kernel_stage3 import mount, unpack, verify_sha
from molgap.common.kaggle import api_for_credentials, platform_error_details
from molgap.source_dependencies import discover_source_dependencies
from sidecar import FIXED_SHA

ROOT = HERE.parents[1]
OWNER = "nvoid912"
KERNEL = f"{OWNER}/molgap-tgt-s3-pairbridge-t4x2-500k"
CREDENTIALS = Path("D:/\u4e0b\u8f7d/Key/.kaggle3_cli/kaggle.json")
OUTPUT = Path("D:/molgap-artifacts/tgt-stage3-pairbridge-500k-20261206/kaggle_package")
DATASETS = [
    f"{OWNER}/pcqm4mv2-ogb-fixed-500k-scnet-v1",
    f"{OWNER}/molgap-tgt-dft-sidecar-500k-v1",
    f"{OWNER}/molgap-tgt-stage3-molmean-ckpts-500k-v1",
]
REQUIRED_DATASET_FILES = (
    {"manifest.json"},
    {"sidecar_manifest.json", "train_manifest.json", "dev_manifest.json"},
    {"ckpt_manifest.json", "m1.pt", "m2_arm1.pt"},
)
SIDECAR_MANIFEST = ARTIFACTS / "kaggle_stage2/dataset/sidecar_manifest.json"
CKPT_MANIFEST = ARTIFACTS / "kaggle_stage3_molmean/dataset/ckpt_manifest.json"
SIDECAR_SHA = "7de5ad0338b0d8bb45fa7f9c9033bf49bed99b3c6289fba809792612d3242f8f"
CKPT_SHA = "be843415a3ed8f6d0b6724d5c76ba283f75a03b209de25e7260a48da1b2918be"


def check_access(credentials):
    with patch.dict(os.environ, {"KAGGLE_CONFIG_DIR": str(credentials.resolve().parent)}):
        api = api_for_credentials(credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError(f"Dataset checks require {OWNER} credentials")
    for ref, expected in zip(DATASETS, REQUIRED_DATASET_FILES):
        try:
            listing = api.dataset_list_files(ref, page_size=100)
        except Exception as error:
            detail = platform_error_details(error, stage="dataset_list_files", endpoint_class="kaggle_api")
            raise RuntimeError(f"Kaggle dataset access unresolved for {ref}: {detail}") from None
        missing = expected - {item.name for item in listing.files}
        if missing:
            raise ValueError(f"{ref} is missing {sorted(missing)}")
        print(f"KAGGLE_DATASET_ACCESS {ref}: accessible as {OWNER}", flush=True)


def build_archive():
    paths = [BASELINE / name for name in (*engine.SOURCE_FILES, "stage2_train.py")]
    paths += [HERE / name for name in ("pairbridge_train.py", "train_config.json", "trajectory.json", "costs/planned.json")]
    paths.append(ROOT / "src/molgap/pcqm_wedge.py")  # Required to unpickle the staged graph shards.
    names = discover_source_dependencies(ROOT, [path.relative_to(ROOT).as_posix() for path in paths]).source_files
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name in names:
                data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return buffer.getvalue(), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-access", action="store_true")
    parser.add_argument("--credentials", type=Path, default=CREDENTIALS)
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() and (not output.is_dir() or not args.overwrite):
        parser.error(f"--out must be a new directory or an existing directory with --overwrite: {output}")

    verify_sha(SIDECAR_MANIFEST, SIDECAR_SHA)
    verify_sha(CKPT_MANIFEST, CKPT_SHA)
    if json.loads(SIDECAR_MANIFEST.read_bytes())["fixed_topology_manifest_sha256"] != FIXED_SHA:
        raise ValueError("Sidecar manifest binds different fixed topology")
    checkpoint_sha = {"m1.pt": CHECKPOINTS["m1"][1], "m2_arm1.pt": CHECKPOINTS["m2"][1]}
    manifest_sha = json.loads(CKPT_MANIFEST.read_bytes())["checkpoints"]
    if any(manifest_sha[name] != digest for name, digest in checkpoint_sha.items()):
        raise ValueError("Checkpoint manifest does not bind the accepted M1 and M2")

    config = train_config()
    archive, names = build_archive()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    template = HERE / "kernel_pairbridge.py"
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--", *names, str(template), str(BASELINE / "kernel_stage3.py"),
         str(Path(__file__).resolve())], cwd=ROOT, text=True).strip())
    release = dict(owner=OWNER, datasets=DATASETS, experiment=HERE.relative_to(ROOT).as_posix(),
                   baseline=BASELINE.relative_to(ROOT).as_posix(), payload=base64.b85encode(archive).decode("ascii"),
                   archive_sha256=hashlib.sha256(archive).hexdigest(), source_commit=commit, source_worktree_dirty=dirty,
                   fixed_manifest_sha256=FIXED_SHA, sidecar_manifest_sha256=SIDECAR_SHA,
                   ckpt_manifest_sha256=CKPT_SHA, checkpoint_sha256=checkpoint_sha,
                   arms=list(config["arms"]), config=config)
    metadata = dict(id=KERNEL, title="MolGap TGT Stage 3 PairBridge T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=DATASETS, competition_sources=[], kernel_sources=[], model_sources=[])
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (unpack, mount, verify_sha))
    kernel = (f"{template.read_text(encoding='utf-8')}\n\n{helpers}\n\nRELEASE = {release!r}\n\n"
              "if __name__ == '__main__':\n    run_pairbridge(RELEASE, unpack, mount, verify_sha)\n").encode()
    compile(kernel, "kernel.py", "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-pairbridge-", dir=output.parent) as directory:
        package = Path(directory) / "package"
        package.mkdir()
        kernel_path = package / "kernel.py"
        kernel_path.write_bytes(kernel)
        (package / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        probe = subprocess.run([sys.executable, "-I", "-B", str(kernel_path), "--check-imports"],
                               capture_output=True, text=True, check=False)
        if probe.returncode:
            raise RuntimeError(f"Embedded source import check failed:\n{probe.stdout}\n{probe.stderr}")
        print(probe.stdout.strip(), flush=True)
        if args.check_access:
            check_access(args.credentials)
        receipt = {key: value for key, value in release.items() if key != "payload"}
        receipt.update(kernel=KERNEL, kernel_py_sha256=hashlib.sha256(kernel).hexdigest(), accelerator="NvidiaTeslaT4",
                       embedded_files=names, import_check=probe.stdout.strip(), dataset_access_checked=args.check_access,
                       pushed=False)
        (package / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            previous = output.rename(Path(directory) / "previous")
            try:
                package.rename(output)
            except OSError:
                previous.rename(output)
                raise
        else:
            package.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
