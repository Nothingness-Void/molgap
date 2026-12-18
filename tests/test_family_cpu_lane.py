"""A family recipe runs on the CPU (--accelerator cpu), pauses, resumes, and the CPU-test lane carries those flags."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platforms" / "kaggle"), str(ROOT / "src")]
from molgap import family_recipe_run  # noqa: E402
import lanes  # noqa: E402

EXP = ROOT / "experiments" / "infra_cpu_test_family_20261217"
DATA = Path("D:/molgap-data/pcqm_fixed_100k_v1")


def test_cpu_test_config_builds_cpu_family_lane():
    spec = json.loads((EXP / "experiment.json").read_text(encoding="utf-8"))
    cpu = lanes.lane(spec, EXP, ROOT, "demol_cpu")
    args = cpu["args"]
    assert args[args.index("--accelerator") + 1] == "cpu" and args[args.index("--cpus") + 1] == "4"
    assert args[args.index("--training-workers") + 1] == "0" and "--source-commit" in args and "{dataset:fixed}" in args
    assert cpu["data_preset"] == "pcqm100k" and cpu["entry"] == lanes.SHARED_ENTRY
    assert "src/molgap/demol_cin.py" in cpu["extra_source_files"]  # the mode's policy hook is imported by name at run time
    plain = lanes.lane({k: v for k, v in spec.items() if k != "cpu_test"}, EXP, ROOT, "demol_cpu")["args"]
    assert "--accelerator" not in plain and plain[plain.index("--cpus") + 1] == "2"


def test_fixed_root_manifest_needs_no_mount(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    from molgap.family_training_data import DatasetSelection
    assert family_recipe_run._dataset_mount(tmp_path, DatasetSelection("manifest.json", "0" * 64, False), tmp_path / "out") == tmp_path


@pytest.mark.skipif(not (DATA / "manifest.json").is_file(), reason="needs the local fixed 100K dataset")
def test_cpu_run_pauses_and_resumes(tmp_path):
    import torch
    recipe = json.loads((EXP / "recipe.json").read_text(encoding="utf-8"))
    version = str(torch.__version__).split("+", 1)[0]
    recipe["torch_version"] = recipe["execution_policy"]["torch_version"] = version
    (tmp_path / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "src/molgap/family_recipe_run.py"), "--recipe", str(tmp_path / "recipe.json"), "--input-root", str(DATA),
           "--output", str(out), "--phase", "train", "--no-preflight-receipt", "--source-commit", "test", "--cpus", "4",
           "--accelerator", "cpu", "--training-workers", "0"]
    # The packed cell cache is content-keyed (shard bytes, source, torch build), so both runs and later sessions reuse it.
    env = {**os.environ, "MOLGAP_CELL_CACHE": str(Path(tempfile.gettempdir()) / "molgap_cell_cache_test")}
    assert subprocess.run(cmd + ["--max-steps", "2"], cwd=ROOT, env=env).returncode == family_recipe_run.PAUSED
    assert json.loads((out / "pause_receipt.json").read_text())["optimizer_steps"] == 2
    assert (out / "train_log.jsonl").is_file()  # Kaggle's resume contract needs it even before the first pass ends
    assert subprocess.run(cmd + ["--max-steps", "2"], cwd=ROOT, env=env).returncode == 0  # the same command again: past the step, no second pause
    done = json.loads((out / "completion_manifest.json").read_text())
    assert done["status"] == "COMPLETE" and done["optimizer_steps"] == recipe["optimizer_steps"]
