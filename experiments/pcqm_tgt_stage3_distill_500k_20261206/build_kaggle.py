"""Stage an offline Kaggle 3 package for the two Stage 3 distillation arms."""
import argparse
import base64
import gzip
import hashlib
import inspect
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

from molgap.common.kaggle import api_for_credentials, platform_error_details
from molgap.source_dependencies import discover_source_dependencies

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.path[:0] = [str(BASELINE), str(HERE)]

from build_stage2_kaggle import git
from engine import atomic_json_write, load_config
from kernel_stage3 import mount, unpack, verify_sha
from sidecar import FIXED_SHA, read_json, sha256_file

OWNER = "nothingnessvoid"
KERNEL = f"{OWNER}/molgap-tgt-s3-distill-t4x2-500k"
CREDENTIALS = Path("D:/\u4e0b\u8f7d/Key/.kaggle1_cli/kaggle.json")
DATASET_SLUGS = ("pcqm4mv2-ogb-fixed-500k-scnet-v1", "molgap-tgt-dft-sidecar-500k-v1",
                 "molgap-tgt-stage3-molmean-ckpts-500k-v1")
ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
SIDECAR_MANIFEST = ARTIFACTS / "kaggle_stage2/dataset/sidecar_manifest.json"
CKPT_MANIFEST = ARTIFACTS / "kaggle_stage3_molmean/dataset/ckpt_manifest.json"
BASELINE_FILES = ("models.py", "stage2_train.py", "stage3_train.py", "engine.py", "noise.py",
                  "sidecar.py", "eval_gates.py", "train_config.json")


def add_dataset_args(parser):
    parser.add_argument("--dataset-owner", help="Owner of all three dataset mounts")
    for role in ("fixed", "sidecar", "checkpoint"):
        parser.add_argument(f"--{role}-owner", help=f"Owner override for the {role} mount")
    parser.add_argument("--credentials", type=Path, default=CREDENTIALS)


def dataset_refs(args):
    owners = [override or args.dataset_owner or default for override, default in
              zip((args.fixed_owner, args.sidecar_owner, args.checkpoint_owner), (OWNER, OWNER, OWNER))]
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", owner) for owner in owners):
        raise ValueError("Invalid Kaggle dataset owner")
    return [f"{owner}/{slug}" for owner, slug in zip(owners, DATASET_SLUGS)]


def check_access(credentials, refs):
    with patch.dict(os.environ, {"KAGGLE_CONFIG_DIR": str(credentials.resolve().parent)}):
        api = api_for_credentials(credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError(f"Dataset checks require {OWNER} credentials")
    required = ({"manifest.json"}, {"sidecar_manifest.json", "train_manifest.json", "dev_manifest.json"},
                {"ckpt_manifest.json", "m1.pt", "m2_arm1.pt"})
    failures = []
    for ref, expected in zip(refs, required):
        try:
            listing = api.dataset_list_files(ref, page_size=100)
            missing = expected - {item.name for item in listing.files}
        except Exception as error:
            detail = platform_error_details(error, stage="dataset_list_files", endpoint_class="kaggle_api")
            failures.append(f"{ref}: {detail}")
            continue
        if missing:
            failures.append(f"{ref}: missing {sorted(missing)}")
        else:
            print(f"KAGGLE_DATASET_ACCESS {ref}: accessible as {OWNER}", flush=True)
    if failures:
        raise RuntimeError("Kaggle dataset access unresolved. Use owner overrides for accessible mirrors.\n"
                           + "\n".join(failures))


def build_archive():
    paths = [BASELINE / name for name in BASELINE_FILES]
    paths += [HERE / name for name in ("distill_train.py", "train_config.json")]
    paths.append(ROOT / "src/molgap/pcqm_wedge.py")
    roots = [path.relative_to(ROOT).as_posix() for path in paths]
    names = sorted(set(discover_source_dependencies(ROOT, roots).source_files) | set(roots))
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for name in names:
                data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    return buffer.getvalue(), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(parser)
    parser.add_argument("--check-access", action="store_true", help="Check dataset file listings as Kaggle 3")
    parser.add_argument("--sidecar-manifest", type=Path, default=SIDECAR_MANIFEST)
    parser.add_argument("--checkpoint-manifest", type=Path, default=CKPT_MANIFEST)
    parser.add_argument("--out", type=Path, default=HERE / "kaggle_package")
    args = parser.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(HERE) or output.exists() or not output.parent.is_dir():
        parser.error("--out must be a new directory under this experiment, with an existing parent")

    from distill_train import ARMS, CHECKPOINTS, CONFIG

    refs = dataset_refs(args)
    if args.check_access:
        check_access(args.credentials, refs)
    if read_json(args.sidecar_manifest)["fixed_topology_manifest_sha256"] != FIXED_SHA:
        raise ValueError("Sidecar manifest binds different fixed topology")
    ckpts = read_json(args.checkpoint_manifest)["checkpoints"]
    if {key: ckpts[key] for key in CHECKPOINTS} != CHECKPOINTS:
        raise ValueError("Checkpoint manifest does not bind the accepted M1 and M2")
    archive, names = build_archive()
    config = load_config("stage3")
    release = dict(owner=OWNER, datasets=refs, experiment=HERE.relative_to(ROOT).as_posix(),
                   baseline=BASELINE.relative_to(ROOT).as_posix(), payload=base64.b85encode(archive).decode("ascii"),
                   archive_sha256=hashlib.sha256(archive).hexdigest(), source_commit=git("rev-parse", "HEAD"),
                   source_worktree_dirty=bool(git("status", "--porcelain", "--", *names, str(HERE / "kernel_distill.py"))),
                   fixed_manifest_sha256=FIXED_SHA, sidecar_manifest_sha256=sha256_file(args.sidecar_manifest),
                   ckpt_manifest_sha256=sha256_file(args.checkpoint_manifest), checkpoint_sha256=CHECKPOINTS,
                   arms=[dict(name=name, lambda_feat=value) for name, value in ARMS.items()],
                   passes=config["passes"], seed=config["seed"], train_dist_mode=CONFIG["train_dist_mode"])
    metadata = dict(id=KERNEL, title="MolGap TGT S3 Distill T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=refs, competition_sources=[], kernel_sources=[], model_sources=[])
    template = (HERE / "kernel_distill.py").read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (unpack, mount, verify_sha))
    kernel = (f"{template}\n\n{helpers}\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n"
              "    run_distill(RELEASE, unpack, mount, verify_sha)\n").encode()
    compile(kernel, "kernel.py", "exec")
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output.parent) as temporary:
        package = Path(temporary) / "package"
        package.mkdir()
        (package / "kernel.py").write_bytes(kernel)
        atomic_json_write(metadata, package / "kernel-metadata.json")
        probe = subprocess.run([sys.executable, "-B", "-I", str(package / "kernel.py"), "--check-imports"],
                               capture_output=True, text=True, check=False)
        if probe.returncode:
            raise RuntimeError(f"Embedded source import check failed:\n{probe.stdout}\n{probe.stderr}")
        receipt = {key: val for key, val in release.items() if key != "payload"}
        atomic_json_write(dict(receipt, kernel=KERNEL, kernel_py_sha256=hashlib.sha256(kernel).hexdigest(),
                               accelerator="NvidiaTeslaT4", embedded_files=names, import_check=probe.stdout.strip(),
                               dataset_access_checked=args.check_access, pushed=False), package / "build_receipt.json")
        package.rename(output)
    print(output)


if __name__ == "__main__":
    main()
