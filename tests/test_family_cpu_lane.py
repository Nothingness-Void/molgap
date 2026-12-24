"""A family recipe runs on the CPU (--accelerator cpu), pauses and resumes."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgap import family_recipe_run  # noqa: E402

EXP = ROOT / "experiments" / "infra_cpu_test_family_20261217"
DATA = Path("D:/molgap-data/pcqm_fixed_100k_v1")


def test_fixed_root_manifest_needs_no_mount(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    from molgap.family_training_data import DatasetSelection
    assert family_recipe_run._dataset_mount(tmp_path, DatasetSelection("manifest.json", "0" * 64, False), tmp_path / "out") == tmp_path


@pytest.mark.parametrize("stop,development", [(3_250_001, False), (100, True)])
def test_train_only_binding_refuses_tail_holdout_rows(tmp_path, stop, development):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"roles": {"train": {"source_idx_start": 0, "source_idx_stop": stop}}}), encoding="utf-8")
    record = {"dataset": {"manifest_sha256": family_recipe_run.sha256(manifest), "development": development}}
    with pytest.raises(ValueError, match="Only unprotected training rows"):
        family_recipe_run.bind_train_only_recipe(record, manifest, tmp_path / "out.json", passes=1)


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
