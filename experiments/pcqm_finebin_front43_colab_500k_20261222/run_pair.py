"""Run both arms one after the other from the unpacked bundle. Rerun the same command after a disconnect: it resumes.

  run_pair.py --out DIR --check     hashes, then a two-pass crash check of both arms (writes nothing to DIR)
  run_pair.py --out DIR             both full trainings, then DIR/results.zip
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
RESULT_FILES = ("dev_predictions.npz", "gate3_cloud.json", "final_ema.pt", "train_log.jsonl", "completion.json")


def verify():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        with open(ROOT / name, "rb") as handle:
            found = hashlib.sha256()
            while block := handle.read(1 << 22):
                found.update(block)
        if found.hexdigest() != digest:
            raise SystemExit(f"STOP: {name} is damaged. Unpack the bundle again.")
    print("Files OK", flush=True)


def machine(out):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU. Choose Runtime > Change runtime type > GPU.")
    now = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    print(now, flush=True)
    if out is not None:
        record = out / "machine.json"
        if record.is_file() and json.loads(record.read_text()) != now:
            raise SystemExit(f"STOP: this run started on {record.read_text()}. Use the same GPU type for both parts.")
        record.write_text(json.dumps(now))


def train(front, out, smoke):
    command = [sys.executable, "-u", str(HERE / "c1_front.py"), "--front", front, "--front-ckpt", str(DATA / f"front_{front}_s43.pt"),
               "--m1", str(DATA / f"front_{front}_s43.pt"), "--m2", str(DATA / "m2.pt"), "--fixed", str(DATA / "fixed"),
               "--sidecar-dir", str(DATA / "sidecar"), "--dev-dir", str(DATA / "sidecar"),
               "--train-manifest", str(DATA / "sidecar/train_manifest.json"), "--dev-manifest", str(DATA / "sidecar/dev_manifest.json"),
               "--out", str(out)] + (["--smoke"] if smoke else [])
    code = subprocess.call(command, env=dict(os.environ, PYTHONUTF8="1"))
    if code:
        raise SystemExit(f"STOP: part {front} ended with code {code}. Run this cell again; if it stops again, send the text above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        verify()
        machine(None)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for front in ("fine", "base"):
                train(front, Path(folder) / front, True)
        print("CHECK PASSED", flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    machine(args.out)
    done = [args.out / front / "C1_exrbf_frozen" for front in ("fine", "base")]
    for front, folder in zip(("fine", "base"), done):
        if (folder / "dev_predictions.npz").is_file() and (folder / "gate3_cloud.json").is_file():
            print(f"Part {front} is already finished", flush=True)
        else:
            train(front, args.out / front, False)
    temp = args.out / "results.zip.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_STORED) as archive:
        archive.write(args.out / "machine.json", "machine.json")
        for folder in done:
            for name in RESULT_FILES:
                if (folder / name).is_file():
                    archive.write(folder / name, f"{folder.parent.name}/{name}")
    shutil.move(temp, args.out / "results.zip")
    print(f"ALL DONE. Send back this file: {args.out / 'results.zip'}", flush=True)


if __name__ == "__main__":
    main()
