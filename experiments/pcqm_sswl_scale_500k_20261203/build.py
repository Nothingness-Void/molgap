"""Assemble one self-contained Kaggle kernel (models.py + run.py) and its metadata. Submit it with
platforms/kaggle/push_kernel_with_accelerator.py (see README.md); this script never contacts Kaggle."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "pcqm4mv2-ogb-fixed-500k-scnet-v1"
# kernel -> (account, arm chain per GPU of one T4x2 session). A hold arm follows its base arm on the same GPU.
# Default (fp16): GPU 0 runs the GPT-T-class arm then the same-kernel small control; GPU 1 runs the larger arm.
# --fp32 (pre-declared fallback, protocol.md "Fallback"): exact fp32 CUDA-graph path, GPU 1 runs only the small control.
KERNELS = {
    "a": ("kaseichou", [["sswl_m", "sswl_m_hold", "sswl_small", "sswl_small_hold"], ["sswl_x", "sswl_x_hold"]]),
}
FP32_CHAINS = [["sswl_m", "sswl_m_hold"], ["sswl_small", "sswl_small_hold"]]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def build(output, key, resume_of=None, account=None, attempt="r2", fp32=False):
    receipts = HERE / "receipts"
    if git("status", "--porcelain", "--", ":!" + receipts.name):
        raise SystemExit("Commit every change first: the kernel must match one commit")
    owner, arms = KERNELS[key]
    arms = FP32_CHAINS if fp32 else arms
    owner = account or owner
    source = (HERE / "models.py").read_text(encoding="utf-8") + "\n\n" + (HERE / "run.py").read_text(encoding="utf-8")
    assert source.count("KERNEL_GPUS = None") == 1 and source.count("AMP = False") == 1
    source = source.replace("KERNEL_GPUS = None", f"KERNEL_GPUS = {arms!r}").replace("AMP = False", f"AMP = {not fp32}")
    suffix = f"-{attempt}" if resume_of else ""
    suffix += "-fp32" if fp32 else ""
    slug = f"molgap-sswl-scale-500k-1203-{key}{suffix}"
    metadata = dict(id=f"{owner}/{slug}", title=f"MolGap SSWL scale 500K 1203 {key}{suffix}"[:50],
                    code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                    enable_gpu=True, enable_internet=False, dataset_sources=[f"{owner}/{DATA}"],
                    competition_sources=[], kernel_sources=[resume_of] if resume_of else [])
    compile(source, "kernel.py", "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / "kernel.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    receipts.mkdir(exist_ok=True)
    receipt = dict(kernel=metadata["id"], arms=arms, source_commit=git("rev-parse", "HEAD"),
                   kernel_py_sha256=hashlib.sha256((output / "kernel.py").read_bytes()).hexdigest(), resume_of=resume_of, amp=not fp32)
    (receipts / f"build-{key}{suffix}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("kernel", choices=KERNELS)
    parser.add_argument("--resume-of", help="owner/slug of the paused kernel whose output holds the checkpoints")
    parser.add_argument("--attempt", default="r2", help="slug suffix of a resume kernel (with --resume-of)")
    parser.add_argument("--fp32", action="store_true", help="fallback: fp32 CUDA-graph path, chains m + small control")
    parser.add_argument("--account", help="override the default account (dataset mirror must exist there)")
    args = parser.parse_args()
    build(args.output, args.kernel, args.resume_of, args.account, args.attempt, args.fp32)
