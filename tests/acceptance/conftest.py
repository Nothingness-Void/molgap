"""Shared pieces of the submit acceptance matrix: fixture repos from real experiment configs, the unified-entry call, artifact checks."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENTRY = REPO / "platforms/local/run.py"
MAX_FILE_BYTES = 2_000_000


def make_fixture(tmp_path: Path, experiment: str, pause_arm: str | None = None) -> Path:
    """Copy one real experiment's top-level files (config, specs, small scripts; never outputs) into a throwaway git repo.

    The original is only read. pause_arm adds a pause receipt so the fixture looks like a paused run."""
    src, repo = REPO / "experiments" / experiment, tmp_path / "repo"
    dst = repo / "experiments" / experiment
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and f.stat().st_size <= MAX_FILE_BYTES:
            (dst / f.name).write_bytes(f.read_bytes())
    serial = dst / "serial_spec.json"
    if serial.is_file():  # a serial chain's recipes live in sub-folders; the checker re-hashes them
        for item in json.loads(serial.read_text(encoding="utf-8")).get("items", ()):
            recipe = REPO / item["recipe"]
            if recipe.is_file() and recipe.stat().st_size <= MAX_FILE_BYTES:
                (repo / item["recipe"]).parent.mkdir(parents=True, exist_ok=True)
                (repo / item["recipe"]).write_bytes(recipe.read_bytes())
    if pause_arm:
        (dst / pause_arm).mkdir()
        (dst / pause_arm / "pause_receipt.json").write_text(json.dumps({"reason": "quota"}), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def unified_submit(repo: Path, experiment: str, *flags: str) -> dict:
    """Run `run.py -- submit --experiment experiments/<q> --dry-run`; assert exit 0 and one JSON line; return it."""
    cmd = [sys.executable, str(ENTRY), "--", "submit", "--experiment", f"experiments/{experiment}", "--repo-root", str(repo), "--dry-run", *flags]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    tail = (proc.stderr.strip().splitlines() or [""])[-1][:300]
    assert proc.returncode == 0, f"exit {proc.returncode}: {(proc.stdout.strip() or tail)[:300]}"
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise AssertionError(f"no JSON result: {proc.stdout[:200]!r}")
    assert payload.get("ok") is True and payload.get("state") == "DRY_RUN", f"state {payload.get('state')}: {payload.get('next')}"
    return payload


def _load_module(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(path.parent))


def check_artifact(kind: str, payload: dict, repo: Path) -> None:
    """The dry-run must name a submit artifact (payload['artifact']) that its platform's own loader accepts."""
    art = payload.get("artifact")
    assert art, "dry-run produced no submit artifact (JSON has no 'artifact')"
    path = Path(art)
    assert path.is_file(), f"artifact missing: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    if kind == "pair":
        pair = _load_module("kaggle_pair", REPO / "platforms/kaggle/pair.py")
        _, manifest, lanes = pair.load(Namespace(pair=path, repo_root=repo))
        # a lane entry is either an experiment script (copied into the fixture) or a shared platform script from the code checkout
        assert lanes and all((repo / lane["entry"]).is_file() or (REPO / lane["entry"]).is_file() for lane in lanes), "a lane entry is missing"
    elif kind == "sched":
        sched = _load_module("local_sched_accept", REPO / "platforms/local/local_sched.py")
        job = sched.get(path)
        assert job and {"id", "label", "cmd", "cwd", "gpu", "cpus"} <= set(job) and job["cmd"], "not a scheduler job file"
    elif kind == "ims_run":
        launcher = _load_module("ims_launcher", REPO / "platforms/ims/v4_submit/launcher.py")
        base = REPO / "platforms/ims/v4_submit"
        launcher.validate_spec(data, launcher.load_json(base / "dataset_registry.json"), launcher.load_json(base / "runtime_registry.json"))
    elif kind == "ims_serial":
        assert data.get("format") == "molgap-ims-family-serial-v1" and data.get("items"), "not a serial spec"
        from hashlib import sha256
        for item in data["items"]:
            recipe = repo / item["recipe"]
            assert recipe.is_file() and sha256(recipe.read_bytes()).hexdigest() == item["recipe_sha256"], f"recipe {item['recipe']} missing or changed"
    else:
        raise AssertionError(f"unknown artifact kind {kind}")
