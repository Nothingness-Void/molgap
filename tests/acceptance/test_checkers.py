"""Positive controls: the acceptance checkers accept a good artifact of each kind and reject a missing one, so a red matrix cell is the product's fault."""
import json
from argparse import Namespace
from hashlib import sha256

import pytest

from .conftest import _load_module, REPO, check_artifact


def test_sched_artifact_is_accepted_and_missing_artifact_is_refused(tmp_path):
    sched = _load_module("local_sched_ctl", REPO / "platforms/local/local_sched.py")
    job = sched.new_job(Namespace(label="ctl", cwd=str(tmp_path), env=[], gpu=False, gpu_mib=None, cpus=1, ram_gb=None, priority=5, after=[],
                                  not_before=None, max_wall_min=None, retries=0, est_min=None, resume_cmd=None, resume_ckpt=None), ["python", "x.py"])
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    check_artifact("sched", {"artifact": str(path)}, tmp_path)
    with pytest.raises(AssertionError, match="no submit artifact"):
        check_artifact("sched", {}, tmp_path)


@pytest.mark.skipif(not (REPO / "platforms/kaggle/platform.json").is_file(), reason="Kaggle platform descriptor is absent in this plugin-removal run")
def test_pair_artifact_is_accepted(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e/run.py").write_text("", encoding="utf-8")
    (tmp_path / "e/arm.json").write_text(json.dumps({"entry": "e/run.py"}), encoding="utf-8")
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({"owner": "o", "slug": "s", "lanes": ["e/arm.json"]}), encoding="utf-8")
    check_artifact("pair", {"artifact": str(pair)}, tmp_path)


def test_serial_artifact_checks_recipe_hash(tmp_path):
    recipe = tmp_path / "r.json"
    recipe.write_text("{}", encoding="utf-8")
    spec = tmp_path / "serial.json"
    item = {"name": "a", "recipe": "r.json", "recipe_sha256": sha256(b"{}").hexdigest(), "budget_s": 60}
    spec.write_text(json.dumps({"format": "molgap-ims-family-serial-v1", "items": [item]}), encoding="utf-8")
    check_artifact("ims_serial", {"artifact": str(spec)}, tmp_path)
    recipe.write_text('{"x":1}', encoding="utf-8")
    with pytest.raises(AssertionError, match="missing or changed"):
        check_artifact("ims_serial", {"artifact": str(spec)}, tmp_path)


def test_submit_accepts_dry_run_and_refuses_it_with_execute():
    from molgap import experiment_cli
    args = experiment_cli._parser().parse_args(["submit", "--experiment", "experiments/a", "--dry-run"])
    assert args.dry_run and not args.execute
    with pytest.raises(ValueError, match="exclusive"):
        experiment_cli._cmd_submit(experiment_cli._parser().parse_args(["submit", "--experiment", "experiments/a", "--dry-run", "--execute"]))
