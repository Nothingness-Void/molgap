"""Kaggle entry point. build.py embeds the verified source and asset pins."""
import base64
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def launch(source, commit):
    names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    if [name.strip() for name in names] != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError(f"Two Tesla T4 GPUs are required, observed {names}")

    print("Source commit", commit, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "torch-geometric==2.6.1", "ogb==1.3.6"], check=True)
    with tempfile.TemporaryDirectory(prefix="molgap-rank2-") as work:
        root = Path(work)
        with zipfile.ZipFile(io.BytesIO(base64.b85decode(source))) as archive:
            archive.extractall(root)
        environment = os.environ | {"PYTHONPATH": str(root / "src"),
                                    "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        subprocess.run([sys.executable, "-u", str(root / "run.py"), "kaggle",
                        "--cache", str(root / "topology.pt"),
                        "--pinned-assets", str(root / "pinned-assets.json")], check=True, env=environment)
