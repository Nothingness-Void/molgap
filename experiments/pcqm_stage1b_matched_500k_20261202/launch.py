"""Kaggle bootstrap for an immutable source bundle and one registered dual-T4 pair."""

import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time


def unpack(source):
    archive = base64.b85decode(RELEASE["payload"])
    if hashlib.sha256(archive).hexdigest() != RELEASE["archive_sha256"]:
        raise ValueError("Embedded source archive digest differs")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            path = (source / member.name).resolve()
            if not path.is_relative_to(source) or not member.isfile():
                raise ValueError(f"Unexpected embedded source member: {member.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bundle.extractfile(member).read())


def mount(ref, witness):
    owner, slug = ref.split("/")
    root = Path("/kaggle/input")
    picked = [path for path in (root / "datasets" / owner / slug, root / slug) if (path / witness).is_file()]
    if len(picked) != 1:
        raise ValueError(f"Expected one account-owned mount for {ref}: {picked}")
    return picked[0]


def run():
    check = sys.argv[1:] == ["--check-imports"]
    if not check:
        names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
        names = [name.strip() for name in names]
        print("GPU allocation:", names, flush=True)
        if names != ["Tesla T4", "Tesla T4"]:
            raise RuntimeError(f"Expected exactly two Tesla T4 GPUs, observed {names}")
        for module, wheel in (("torch_geometric", "torch-geometric==2.6.1"), ("ogb", "ogb==1.3.6")):
            if importlib.util.find_spec(module) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", wheel], check=True)
    with tempfile.TemporaryDirectory(prefix="stage1b-matched-") as path:
        source = Path(path)
        unpack(source)
        entry = source / RELEASE["experiment"] / "train.py"
        sys.path[:0] = [str(source / "src"), str(entry.parent)]
        from contract import ACCOUNTS, read, sha
        owner = RELEASE["owner"]
        bank, arms = ACCOUNTS[owner][2], ACCOUNTS[owner][-1]
        if check:
            import torch
            from train import bare_model, state_dict_sha256
            initial = torch.load(io.BytesIO(sys.stdin.buffer.read()), weights_only=True, map_location="cpu")
            model = bare_model()
            model.load_state_dict(initial, strict=True)
            if state_dict_sha256(model.state_dict()) != RELEASE["init_sha256"]:
                raise ValueError("Source package cannot load the smoke-tested initialization")
            print("Embedded source and pinned initialization verified", flush=True)
            return
        refs = RELEASE["datasets"]
        fixed, targets = mount(refs[0], "manifest.json"), mount(refs[1], "target_manifest.json")
        if sha(targets / "target_manifest.json") != RELEASE["target_sha256"]:
            raise ValueError("Target manifest differs from verified version-1 dataset")
        link_root = source / "targets"
        link_root.mkdir()
        (link_root / bank).symlink_to(targets, target_is_directory=True)
        output = Path("/kaggle/working/stage1b_matched_500k")
        output.mkdir(parents=True, exist_ok=True)
        (output / "run_provenance.json").write_text(json.dumps({
            key: value for key, value in RELEASE.items() if key != "payload"
        } | {"gpus": names, "workers": dict(enumerate(arms))}, indent=2), encoding="utf-8")
        workers = []
        try:
            for gpu, arm in enumerate(arms):
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(source / "src"), PYTHONHASHSEED="42",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                command = [sys.executable, "-u", str(entry), "--fixed", str(fixed), "--targets", str(link_root),
                           "--output", str(output), "--owner", owner, "--arm", arm,
                           "--init-sha", RELEASE["init_sha256"], f"--{bank}-sha", RELEASE["target_sha256"]]
                print(f"Launching GPU {gpu} {names[gpu]} {arm}", flush=True)
                workers.append(subprocess.Popen(command, env=env))
            while True:
                statuses = [worker.poll() for worker in workers]
                if any(status not in (None, 0) for status in statuses):
                    raise RuntimeError(f"Dual-T4 worker failure: {dict(zip(arms, statuses))}")
                if statuses == [0, 0]:
                    break
                time.sleep(2)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                    worker.wait()
        from compare import paired_report
        summaries = {arm: read(output / arm / "summary.json") for arm in arms}
        if any(summary["initialization_sha256"] != RELEASE["init_sha256"] or
               summary["target_manifest_sha256"] != RELEASE["target_sha256"] for summary in summaries.values()):
            raise ValueError("Final arm provenance differs from release")
        paired_report(output / arms[1], output / arms[0], output / "paired_pass60.json")
        (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
