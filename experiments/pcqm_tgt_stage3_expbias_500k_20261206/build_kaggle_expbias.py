"""Build the Experiment D Kaggle 1 package and optionally verify read-only dataset access."""
import argparse
import base64
import gzip
import hashlib
import inspect
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))

from expbias_train import ARMS, BASELINE, CHECKPOINTS, CONFIG
from build_stage2_kaggle import git
from engine import atomic_json_write
from kernel_stage3 import mount, unpack, verify_sha
from molgap.common.kaggle import api_for_credentials, platform_error_details
from molgap.source_dependencies import discover_source_dependencies
from sidecar import FIXED_SHA, read_json, sha256_file

OWNER = "nothingnessvoid"
KERNEL = f"{OWNER}/molgap-tgt-s3-expbias-t4x2-500k"
CREDENTIALS = Path("D:/\u4e0b\u8f7d/Key/.kaggle1_cli/kaggle.json")
DATASETS = [f"{OWNER}/{slug}" for slug in ("pcqm4mv2-ogb-fixed-500k-scnet-v1", "molgap-tgt-dft-sidecar-500k-v1",
                                          "molgap-tgt-stage3-molmean-ckpts-500k-v1")]
ARTIFACTS = Path("D:/molgap-artifacts")
OUTPUT = ARTIFACTS / "tgt-stage3-expbias-500k-20261206/kaggle_package"
ACCEPTED = ARTIFACTS / "tgt-neural-dist-500k-20261204"
SIDECAR_MANIFEST = ACCEPTED / "kaggle_stage2/dataset/sidecar_manifest.json"
CKPT_MANIFEST = ACCEPTED / "kaggle_stage3_molmean/dataset/ckpt_manifest.json"
BASELINE_FILES = ("models.py", "stage2_train.py", "stage3_train.py", "engine.py", "noise.py",
                  "sidecar.py", "eval_gates.py", "train_config.json")


def check_access(credentials):
    with patch.dict(os.environ, {"KAGGLE_CONFIG_DIR": str(credentials.resolve().parent)}):
        api = api_for_credentials(credentials)
    if api.get_config_value(api.CONFIG_NAME_USER) != OWNER:
        raise ValueError(f"Dataset checks require {OWNER} credentials")
    required = ({"manifest.json"}, {"sidecar_manifest.json", "train_manifest.json", "dev_manifest.json"},
                {"ckpt_manifest.json", *CHECKPOINTS})
    failures = []
    for dataset, expected in zip(DATASETS, required):
        try:
            listing = api.dataset_list_files(dataset, page_size=100)
        except Exception as error:
            details = platform_error_details(error, stage="dataset_list_files", endpoint_class="kaggle_api")
            failures.append(f"{dataset}: {details}")
            continue
        missing = expected - {item.name for item in listing.files}
        if missing:
            failures.append(f"{dataset}: missing {sorted(missing)}")
        else:
            print(f"KAGGLE_DATASET_ACCESS {dataset}: accessible as {OWNER}", flush=True)
    if failures:
        raise RuntimeError("Kaggle 1 dataset access unresolved.\n" + "\n".join(failures))


def build_archive():
    paths = [BASELINE / name for name in BASELINE_FILES]
    paths += [HERE / name for name in ("expbias_train.py", "train_config.json", "trajectory.json")]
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
    parser.add_argument("--credentials", type=Path, default=CREDENTIALS)
    parser.add_argument("--check-access", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if OUTPUT.resolve() != OUTPUT.absolute():
        parser.error(f"Package path must not resolve outside its named directory: {OUTPUT}")
    if OUTPUT.exists() and (not args.overwrite or not OUTPUT.is_dir()):
        parser.error(f"Package path already exists: {OUTPUT}. Use --overwrite to replace a package directory.")

    if args.check_access:
        check_access(args.credentials)
    sidecar = read_json(SIDECAR_MANIFEST)
    if sidecar["fixed_topology_manifest_sha256"] != FIXED_SHA:
        raise ValueError("Sidecar manifest binds different fixed topology")
    for role in ("train", "dev"):
        verify_sha(SIDECAR_MANIFEST.with_name(f"{role}_manifest.json"), sidecar[f"{role}_manifest_sha256"])
    checkpoint_manifest = read_json(CKPT_MANIFEST)["checkpoints"]
    if {key: checkpoint_manifest[key] for key in CHECKPOINTS} != CHECKPOINTS:
        raise ValueError("Checkpoint manifest does not bind the accepted M1 and M2")
    archive, names = build_archive()
    template_path = HERE / "kernel_expbias.py"
    release = dict(owner=OWNER, datasets=DATASETS, experiment=HERE.relative_to(ROOT).as_posix(),
                   baseline=BASELINE.relative_to(ROOT).as_posix(), payload=base64.b85encode(archive).decode("ascii"),
                   archive_sha256=hashlib.sha256(archive).hexdigest(), source_commit=git("rev-parse", "HEAD"),
                   source_worktree_dirty=bool(git("status", "--porcelain", "--untracked-files=all", "--", *names,
                                                  template_path.relative_to(ROOT).as_posix())),
                   fixed_manifest_sha256=FIXED_SHA, sidecar_manifest_sha256=sha256_file(SIDECAR_MANIFEST),
                   ckpt_manifest_sha256=sha256_file(CKPT_MANIFEST), checkpoint_sha256=CHECKPOINTS,
                   arms=[dict(name=name, gpu=gpu, **arm) for gpu, (name, arm) in enumerate(ARMS.items())],
                   passes=CONFIG["passes"], seed=CONFIG["seed"], train_dist_mode=CONFIG["train_dist_mode"])
    metadata = dict(id=KERNEL, title="MolGap TGT Stage 3 ExpBias T4x2 500K", code_file="kernel.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    dataset_sources=DATASETS, competition_sources=[], kernel_sources=[], model_sources=[])
    template = template_path.read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (unpack, mount, verify_sha))
    kernel = (f"{template}\n\n{helpers}\n\nRELEASE = {release!r}\n\nif __name__ == '__main__':\n"
              "    run_expbias(RELEASE, unpack, mount, verify_sha)\n").encode()
    compile(kernel, "kernel.py", "exec")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=OUTPUT.parent) as temporary:
        package = Path(temporary) / "package"
        package.mkdir()
        (package / "kernel.py").write_bytes(kernel)
        atomic_json_write(metadata, package / "kernel-metadata.json")
        probe = subprocess.run([sys.executable, "-I", "-B", str(package / "kernel.py"), "--check-imports"],
                               capture_output=True, text=True, check=False)
        if probe.returncode:
            raise RuntimeError(f"Embedded source import check failed:\n{probe.stdout}\n{probe.stderr}")
        print(probe.stdout.strip(), flush=True)
        receipt = {key: val for key, val in release.items() if key != "payload"}
        atomic_json_write(dict(receipt, kernel=KERNEL, kernel_py_sha256=hashlib.sha256(kernel).hexdigest(),
                               accelerator="NvidiaTeslaT4", embedded_files=names, import_check=probe.stdout.strip(),
                               dataset_access_checked=args.check_access, pushed=False), package / "build_receipt.json")
        if OUTPUT.exists():
            if not args.overwrite:
                raise FileExistsError(OUTPUT)
            previous = OUTPUT.rename(Path(temporary) / "previous")
            try:
                package.rename(OUTPUT)
            except OSError:
                previous.rename(OUTPUT)
                raise
        else:
            package.rename(OUTPUT)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
