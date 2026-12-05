"""Link the authorized Kaggle inputs into a --bundle directory for Colab or Kaggle.

From a checkout with Kaggle access and a CUDA PyTorch install:
  pip install kagglehub torch-geometric==2.6.1 ogb==1.3.6
  python kaggle_500k_inputs.py /content/tgt500k
  python infer_diag.py --bundle /content/tgt500k --out /content/diag --allow-platform-drift
  python exrbf_train.py --bundle /content/tgt500k --out /content/train
On Kaggle, attach the input datasets and the Stage 3 v1 notebook output.
"""

import argparse
import time
from pathlib import Path

import runtime as rt

from sidecar import FIXED_SHA, read_json, sha256_file

DEFAULT_DATASET_OWNER = "nothingnessvoid"
SIDECAR_SHA = "7de5ad0338b0d8bb45fa7f9c9033bf49bed99b3c6289fba809792612d3242f8f"
NOTEBOOK = "kaseichou/molgap-tgt-m3-molmean-t4x2-500k-s42/versions/1"
M3_FILE = "tgt_m3_500k/M3_molmean_s015_sample/final_ema.pt"


def link_verified(download, handle, name, target, expected):
    if not target.exists():
        cached = Path(download(handle, path=name)).resolve(strict=True)
        if sha256_file(cached) != expected:
            raise ValueError(f"Unexpected digest for {handle}/{name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(cached)
    elif sha256_file(target) != expected:
        raise ValueError(f"Unexpected digest for existing bundle file {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--dataset-owner", default=DEFAULT_DATASET_OWNER,
                        help="Kaggle owner for the three input datasets (default: %(default)s).")
    args = parser.parse_args()
    from kagglehub import dataset_download, notebook_output_download

    start = time.monotonic()
    fixed_handle = f"{args.dataset_owner}/pcqm4mv2-ogb-fixed-500k-scnet-v1"
    sidecar_handle = f"{args.dataset_owner}/molgap-tgt-dft-sidecar-500k-v1"
    ckpt_handle = f"{args.dataset_owner}/molgap-tgt-stage3-molmean-ckpts-500k-v1"
    fixed, side, ckpts = (args.bundle / name for name in ("fixed", "sidecar", "checkpoints"))
    fixed_manifest = fixed / "manifest.json"
    side_manifest = side / "sidecar_manifest.json"
    link_verified(dataset_download, fixed_handle, "manifest.json", fixed_manifest, FIXED_SHA)
    link_verified(dataset_download, sidecar_handle, "sidecar_manifest.json", side_manifest, SIDECAR_SHA)
    side_pin = read_json(side_manifest)
    train_manifest, dev_manifest = side / "train_manifest.json", side / "dev_manifest.json"
    for role, manifest in (("train", train_manifest), ("dev", dev_manifest)):
        link_verified(dataset_download, sidecar_handle, manifest.name, manifest, side_pin[f"{role}_manifest_sha256"])

    fixed_rows = [record for record in read_json(fixed_manifest)["geometry_shards"]
                  if record["role"] in ("train", "development")]
    files = [(dataset_download, fixed_handle, record["file"], fixed / record["file"], record["sha256"])
             for record in fixed_rows]
    files.extend((dataset_download, sidecar_handle, path.name, path, record["sha256"])
                 for path, record in rt.sidecar_shards(side, train_manifest, dev_manifest))
    for role, name in (("m1", "m1.pt"), ("m2", "m2_arm1.pt")):
        files.append((dataset_download, ckpt_handle, name, ckpts / f"{role}.pt", rt.CHECKPOINTS[role][1]))
    files.append((notebook_output_download, NOTEBOOK, M3_FILE, ckpts / "m3.pt", rt.CHECKPOINTS["m3"][1]))
    for item in files:
        link_verified(*item)
    print(f"Bundle ready at {args.bundle.resolve()} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
