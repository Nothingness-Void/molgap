"""Assemble one self-contained Kaggle kernel (models.py + run.py) and its metadata. Submit it with
platforms/kaggle/push_kernel_with_accelerator.py (see README.md); this script never contacts Kaggle."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "pcqm4mv2-ogb-fixed-500k-scnet-v1"
RESUME_DATASET = "nvoid912/molgap-sswl-scale-500k-resume-v1"
RESUME_MANIFEST_SHA = "3109260b8d3094d8723d31fb3182c379beb02c76049c8b94acb574a67ab1baab"
FINISH_DATASET = "nvoid912/molgap-sswl-scale-500k-resume-v2"
FINISH_MANIFEST_SHA = "4c80ae33a5544ad2c7801b27f3791e598a92cbf839a53fdcbc3eef6b9dbba95a"
# Each T4 runs one base arm and its hold stage.
# Default (fp32, same mode as the cited reference): T4 #0 runs sswl_m then its hold stage, T4 #1 runs sswl_x then its hold stage. No reference arm.
# --fp16 (optional, protocol.md "fp16 option"): fp16 fails the 0.5 meV equivalence bar, so the kernel must carry the same-kernel small control.
CHAINS = [["sswl_m", "sswl_m_hold"], ["sswl_x", "sswl_x_hold"]]
KERNELS = {"a": "kaseichou", "b": "nvoid912", "c": "nvoid912"}
FP16_CHAINS = [["sswl_m", "sswl_m_hold", "sswl_small", "sswl_small_hold"], ["sswl_x", "sswl_x_hold"]]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def build(output, key, resume_of=None, account=None, attempt="r2", fp16=False):
    receipts = HERE / "receipts"
    if git("status", "--porcelain", "--", ":!" + receipts.name):
        raise SystemExit("Commit every change first: the kernel must match one commit")
    owner = account or KERNELS[key]
    if key in ("b", "c") and (owner != KERNELS[key] or fp16 or resume_of):
        raise ValueError(f"Kernel {key} requires nvoid912, FP32, and the pinned resume dataset")
    arms = FP16_CHAINS if fp16 else CHAINS
    if key == "c":
        arms = [["sswl_x"], ["sswl_x_hold"]]
    source = (HERE / "models.py").read_text(encoding="utf-8") + "\n\n" + (HERE / "run.py").read_text(encoding="utf-8")
    assert source.count("KERNEL_GPUS = None") == 1 and source.count("AMP = False") == 1
    source = source.replace("KERNEL_GPUS = None", f"KERNEL_GPUS = {arms!r}").replace("AMP = False", f"AMP = {fp16}")
    datasets = [f"{owner}/{DATA}"]
    if key in ("b", "c"):
        dataset, manifest_sha = (FINISH_DATASET, FINISH_MANIFEST_SHA) if key == "c" else (RESUME_DATASET, RESUME_MANIFEST_SHA)
        pins = {"RESUME_MANIFEST_SHA = None": f"RESUME_MANIFEST_SHA = {manifest_sha!r}"}
        if key == "c":
            pins.update({
                f'RESUME_SLUG = "{RESUME_DATASET.split("/")[1]}"': f"RESUME_SLUG = {dataset.split('/')[1]!r}",
                'RESUME_PASSES = {"sswl_m": 33, "sswl_x": 22}': 'RESUME_PASSES = {"sswl_x": 51}',
                'RESUME_EXTRA_FILES = ("dev_targets.npy", "dev_source_idx.npy")':
                    'RESUME_EXTRA_FILES = ("sswl_x/snapshot_pass40.pt",)',
            })
        for placeholder, pin in pins.items():
            assert source.count(placeholder) == 1, placeholder
            source = source.replace(placeholder, pin)
        datasets.append(dataset)
    suffix = f"-{attempt}" if resume_of else ""
    suffix += "-fp16" if fp16 else ""
    slug = f"molgap-sswl-scale-500k-1203-{key}{suffix}"
    title = f"MolGap SSWL Scale 500K 1203 {key.upper()}" if key in ("b", "c") else f"MolGap SSWL scale 500K 1203 {key}{suffix}"[:50]
    metadata = dict(id=f"{owner}/{slug}", title=title,
                    code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                    enable_gpu=True, enable_internet=False, dataset_sources=datasets,
                    competition_sources=[], kernel_sources=[resume_of] if resume_of else [])
    compile(source, "kernel.py", "exec")
    output.mkdir(parents=True, exist_ok=False)
    (output / "kernel.py").write_bytes(source.encode("utf-8"))
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    receipt = dict(kernel=metadata["id"], arms=arms, source_commit=git("rev-parse", "HEAD"),
                   kernel_py_sha256=hashlib.sha256((output / "kernel.py").read_bytes()).hexdigest(), resume_of=resume_of, amp=fp16)
    if key in ("b", "c"):
        predecessor = "a" if key == "b" else "b"
        receipt.update(resume_of=f"nvoid912/molgap-sswl-scale-500k-1203-{predecessor}", resume_version=1,
                       resume_dataset=dataset, resume_manifest_sha256=manifest_sha)
        receipt_path = output.with_name(f"{output.name}-receipt.json")
    else:
        receipts.mkdir(exist_ok=True)
        receipt_path = receipts / f"build-{key}{suffix}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("kernel", choices=KERNELS)
    parser.add_argument("--resume-of", help="owner/slug of the paused kernel whose output holds the checkpoints")
    parser.add_argument("--attempt", default="r2", help="slug suffix of a resume kernel (with --resume-of)")
    parser.add_argument("--fp16", action="store_true", help="optional fp16 path; adds the same-kernel small control chain")
    parser.add_argument("--account", help="override the default account (dataset mirror must exist there)")
    args = parser.parse_args()
    build(args.output, args.kernel, args.resume_of, args.account, args.attempt, args.fp16)
