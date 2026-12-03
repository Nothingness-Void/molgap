"""Assemble one self-contained Kaggle kernel (models.py + run.py) and its metadata. Submit it with
platforms/kaggle/push_kernel_with_accelerator.py (see README.md); this script never contacts Kaggle."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = ("pcqm4mv2-ogb-fixed-100k-v1", "pcqm4mv2-ogb-fixed-500k-scnet-v1")
ACCELERATOR = "NvidiaTeslaT4"
# kernel -> (account, arm chain per GPU of one T4x2 session). A hold arm follows its base arm on the same GPU.
KERNELS = {"a": ("kaseichou", [["primitive", "primitive_hold"], ["atom", "atom_hold"]])}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def build(output, key, resume_of=None, account=None, attempt="r2"):
    receipts = HERE / "receipts"
    if git("status", "--porcelain", "--", ":!" + receipts.name):
        raise SystemExit("Commit every change first: the kernel must match one commit")
    owner, arms = KERNELS[key]
    if account is not None and account != owner:
        raise ValueError(f"Kernel {key} is pinned to {owner}")
    source = (HERE / "models.py").read_text(encoding="utf-8") + "\n\n" + (HERE / "run.py").read_text(encoding="utf-8")
    assert source.count("KERNEL_GPUS = None") == source.count("KERNEL_RESUME_OF = None") == 1
    source = source.replace("KERNEL_GPUS = None", f"KERNEL_GPUS = {arms!r}")
    source = source.replace("KERNEL_RESUME_OF = None", f"KERNEL_RESUME_OF = {resume_of!r}")
    suffix = f"-{attempt}" if resume_of else ""
    slug = f"molgap-hardmol-backbone-100k-20261203-{key}{suffix}"
    metadata = dict(id=f"{owner}/{slug}", title=f"MolGap hardmol backbone 100K 1203 {key}{suffix}"[:50],
                    code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                    enable_gpu=True, enable_internet=False, machineShape=ACCELERATOR,
                    dataset_sources=[f"{owner}/{slug}" for slug in DATA],
                    competition_sources=[], kernel_sources=[resume_of] if resume_of else [])
    compile(source, "kernel.py", "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / "kernel.py").write_bytes(source.encode("utf-8"))
    metadata_bytes = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    (output / "kernel-metadata.json").write_bytes(metadata_bytes)
    receipts.mkdir(exist_ok=True)
    receipt = dict(kernel=metadata["id"], title=metadata["title"], machineShape=ACCELERATOR,
                   dataset_sources=metadata["dataset_sources"], arms=arms, source_commit=git("rev-parse", "HEAD"),
                   kernel_metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
                   kernel_py_sha256=hashlib.sha256((output / "kernel.py").read_bytes()).hexdigest(), resume_of=resume_of)
    (receipts / f"build-{key}{suffix}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("kernel", choices=KERNELS)
    parser.add_argument("--resume-of", help="owner/slug of the paused kernel whose output holds the checkpoints")
    parser.add_argument("--attempt", default="r2", help="slug suffix of a resume kernel (with --resume-of)")
    parser.add_argument("--account", choices=["kaseichou"], help="Confirm the pinned Kaggle 2 account")
    args = parser.parse_args()
    build(args.output, args.kernel, args.resume_of, args.account, args.attempt)
