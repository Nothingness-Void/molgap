"""Build an offline Kaggle 3 package for the two Experiment C arms."""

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.path[:0] = [str(ROOT / "src"), str(BASELINE), str(HERE)]

from kernel_stage3 import mount, unpack, verify_sha
from molgap.common.kaggle import api_for_credentials, platform_error_details
from molgap.source_dependencies import discover_source_dependencies

OWNER = "nvoid912"
KERNEL = "nvoid912/molgap-tgt-s3-exrbf-t4x2-500k"
CREDENTIALS = Path("D:/\u4e0b\u8f7d/Key/.kaggle3_cli/kaggle.json")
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
ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
SIDECAR_MANIFEST = ARTIFACTS / "kaggle_stage2/dataset/sidecar_manifest.json"
CKPT_MANIFEST = ARTIFACTS / "kaggle_stage3_molmean/dataset/ckpt_manifest.json"
CONTRACT = dict(passes=20, batch_size=256, seed=42, precision="fp32")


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


def build_archive(baseline_files):
    paths = [BASELINE / name for name in baseline_files]
    paths += [HERE / name for name in ("exrbf_train.py", "runtime.py", "infer_diag.py", "train_config.json")]
    paths.append(ROOT / "src/molgap/pcqm_wedge.py")  # Required when loading the fixed graph shards.
    roots = [path.relative_to(ROOT).as_posix() for path in paths]
    names = discover_source_dependencies(ROOT, roots).source_files
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name in names:
                data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return buffer.getvalue(), list(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "kaggle_package")
    parser.add_argument("--check-access", action="store_true", help="Check dataset file listings as Kaggle 3")
    parser.add_argument("--credentials", type=Path, default=CREDENTIALS)
    parser.add_argument("--sidecar-manifest", type=Path, default=SIDECAR_MANIFEST)
    parser.add_argument("--checkpoint-manifest", type=Path, default=CKPT_MANIFEST)
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        parser.error(f"--out must be a new directory: {output}")

    from exrbf_train import ARMS, SOURCE_FILES, train_config
    from runtime import CHECKPOINTS, FIXED_SHA

    if args.check_access:
        check_access(args.credentials)
    config = train_config()
    if any(config[key] != value for key, value in CONTRACT.items()):
        raise ValueError(f"Experiment C expects {CONTRACT}")
    sidecar_bytes = args.sidecar_manifest.read_bytes()
    if json.loads(sidecar_bytes)["fixed_topology_manifest_sha256"] != FIXED_SHA:
        raise ValueError("Sidecar manifest binds different fixed topology")
    checkpoint_bytes = args.checkpoint_manifest.read_bytes()
    checkpoint_sha = {"m1.pt": CHECKPOINTS["m1"][1], "m2_arm1.pt": CHECKPOINTS["m2"][1]}
    manifest_sha = json.loads(checkpoint_bytes)["checkpoints"]
    if any(manifest_sha[filename] != digest for filename, digest in checkpoint_sha.items()):
        raise ValueError("Checkpoint manifest does not bind the accepted M1 and M2")

    archive, names = build_archive((*SOURCE_FILES, "stage2_train.py", "stage3_train.py", "train_config.json"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    template_path = HERE / "kernel_exrbf.py"
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--", *names, str(template_path), str(BASELINE / "kernel_stage3.py"),
         str(Path(__file__).resolve())], cwd=ROOT, text=True).strip())
    release = dict(owner=OWNER, datasets=DATASETS, experiment=HERE.relative_to(ROOT).as_posix(),
                   baseline=BASELINE.relative_to(ROOT).as_posix(), payload=base64.b85encode(archive).decode("ascii"),
                   archive_sha256=hashlib.sha256(archive).hexdigest(), source_commit=commit, source_worktree_dirty=dirty,
                   fixed_manifest_sha256=FIXED_SHA, sidecar_manifest_sha256=hashlib.sha256(sidecar_bytes).hexdigest(),
                   ckpt_manifest_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(), checkpoint_sha256=checkpoint_sha,
                   arms=list(ARMS), **CONTRACT)
    metadata = dict(id=KERNEL, title="MolGap TGT S3 ExRBF T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=DATASETS, competition_sources=[], kernel_sources=[], model_sources=[])
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (unpack, mount, verify_sha))
    kernel = (f"{template_path.read_text(encoding='utf-8')}\n\n{helpers}\n\nRELEASE = {release!r}\n\n"
              "if __name__ == '__main__':\n    run_exrbf(RELEASE, unpack, mount, verify_sha)\n").encode()
    compile(kernel, "kernel.py", "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-exrbf-", dir=output.parent) as temporary:
        package = Path(temporary) / "package"
        package.mkdir()
        kernel_path = package / "kernel.py"
        kernel_path.write_bytes(kernel)
        (package / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        probe = subprocess.run([sys.executable, "-B", "-I", str(kernel_path), "--check-imports"],
                               capture_output=True, text=True)
        if probe.returncode:
            raise RuntimeError(f"Embedded source import check failed:\n{probe.stdout}\n{probe.stderr}")
        receipt = {key: value for key, value in release.items() if key != "payload"}
        receipt.update(kernel=KERNEL, kernel_py_sha256=hashlib.sha256(kernel).hexdigest(), accelerator="NvidiaTeslaT4",
                       embedded_files=names, import_check=probe.stdout.strip(), dataset_access_checked=args.check_access,
                       pushed=False)
        (package / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        package.rename(output)
    print(output)


if __name__ == "__main__":
    main()
