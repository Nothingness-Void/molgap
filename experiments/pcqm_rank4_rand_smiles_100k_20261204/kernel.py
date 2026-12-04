"""Kaggle 1 entrypoint embedded by build.py."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def launch(source, commit, dataset):
    owner, slug = dataset.split("/")
    mounts = [Path("/kaggle/input") / slug, Path("/kaggle/input/datasets") / owner / slug]
    assets = next((item for item in mounts if (item / "dataset.json").is_file()), None)
    if assets is None:
        raise FileNotFoundError(f"Required sequence dataset {dataset} is missing")
    with TemporaryDirectory(prefix="molgap-rank4-") as work:
        root = Path(work)
        with ZipFile(BytesIO(base64.b85decode(source))) as archive:
            archive.extractall(root)
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "src"))
        os.environ["PYTHONPATH"] = str(root / "src")
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["MKL_NUM_THREADS"] = "2"
        from run import ARMS, supervise, verified_assets

        pins = json.loads((root / "pinned-assets.json").read_text(encoding="utf-8"))
        identity = verified_assets(assets, pins)
        output = Path("/kaggle/working/rank4")
        resume = os.getenv("RANK4_RESUME_ROOT")
        if resume:
            for arm in ARMS:
                saved = Path(resume) / arm / "checkpoint.pt"
                target = output / arm / "checkpoint.pt"
                if saved.is_file() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(".checkpoint.import.tmp")
                    shutil.copyfile(saved, tmp)
                    os.replace(tmp, target)
        print(json.dumps(dict(source_commit=commit, dataset=dataset, asset_identity=identity)), flush=True)
        print(json.dumps(supervise(assets, output, identity)), flush=True)
