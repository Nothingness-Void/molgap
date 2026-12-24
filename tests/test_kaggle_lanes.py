"""Kaggle U3: pair files from a config, resume without a pause marker."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "platforms/kaggle"), str(REPO / "src")]
import pair  # noqa: E402

PAIRED, SINGLE = "pcqm_gptrans_bondlocal_pairnorm_100k", "pcqm_k1_swiglu_100k_20261106"


def adapter(repo: Path, experiment: str, *flags: str) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(REPO / "platforms/kaggle/adapter.py"), "submit", "--experiment", f"experiments/{experiment}",
                           "--repo-root", str(repo), *flags], capture_output=True, text=True, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout)


def copy_config(tmp_path: Path, experiment: str) -> Path:
    dst = tmp_path / "experiments" / experiment
    dst.mkdir(parents=True)
    shutil.copy(REPO / "experiments" / experiment / "experiment.json", dst / "experiment.json")
    return tmp_path


def test_generated_pair_loads_with_the_real_recipes_and_writes_nothing_in_the_repo():
    before = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
    code, out = adapter(REPO, PAIRED)
    assert code == 0 and out["state"] == "DRY_RUN"
    _, manifest, lanes = pair.load(Namespace(pair=Path(out["artifact"]), repo_root=REPO))
    assert [a["arm_id"] for a in manifest["arms"]] == ["bond_local", "pair_update_norm"]
    assert all((REPO / x).is_file() for lane in lanes for x in lane["extra_source_files"]), "a lane points at a recipe that does not exist"
    assert subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout == before


def test_resume_without_a_paused_arm_is_blocked(tmp_path):
    code, out = adapter(copy_config(tmp_path, PAIRED), PAIRED, "--resume")
    assert code == 1 and out["state"] == "BLOCKED" and "no paused arm" in out["next"]


def test_submit_field_is_not_part_of_the_frozen_input_identity():
    from molgap.experiment_input import _with_mechanical_defaults
    base = {"experiment_id": "pcqm_x_100k", "format": "molgap-scientific-experiment-v1"}
    assert _with_mechanical_defaults({**base, "submit": {"owner": "acct"}}, REPO) == _with_mechanical_defaults(base, REPO)


def test_a_single_arm_still_needs_allow_idle_gpu_after_the_config_gains_submit(tmp_path):
    """The migration adds `submit`; the one-card guard must look at a real pair file, not at the field."""
    repo = copy_config(tmp_path, SINGLE)
    path = repo / "experiments" / SINGLE / "experiment.json"
    data = json.loads(path.read_text(encoding="utf-8")); data["submit"] = {"owner": "someaccount", "slug": "some-kernel", "pair": f"experiments/{SINGLE}/pair.json"}
    path.write_text(json.dumps(data), encoding="utf-8")
    code, out = adapter(repo, SINGLE)
    assert code == 1 and out["state"] == "BLOCKED" and "allow-idle-gpu" in out["next"]


def test_cpu_test_config_builds_cpu_family_lane():
    import lanes
    EXP = REPO / "experiments/infra_cpu_test_family_20261217"
    spec = json.loads((EXP / "experiment.json").read_text(encoding="utf-8"))
    cpu = lanes.lane(spec, EXP, REPO, "demol_cpu")
    args = cpu["args"]
    assert args[args.index("--accelerator") + 1] == "cpu" and args[args.index("--cpus") + 1] == "4"
    assert args[args.index("--training-workers") + 1] == "0" and "--source-commit" in args and "{dataset:fixed}" in args
    assert cpu["data_preset"] == "pcqm100k" and cpu["entry"] == lanes.SHARED_ENTRY
    assert "src/molgap/demol_cin.py" in cpu["extra_source_files"]  # the mode's policy hook is imported by name at run time
    plain = lanes.lane({k: v for k, v in spec.items() if k != "cpu_test"}, EXP, REPO, "demol_cpu")["args"]
    assert "--accelerator" not in plain and plain[plain.index("--cpus") + 1] == "2"


def test_pair_refuses_reserved_rows_in_a_lane_and_in_an_upload(tmp_path, capsys):
    """rows 3,250,000..3,378,605 and shards 0065-0067 never reach Kaggle; a stop of exactly 3,250,000 is legal."""
    (tmp_path / "p.json").write_text(json.dumps({"owner": "o", "slug": "s", "lanes": ["arm.json"]}), encoding="utf-8")
    load = lambda *args: (tmp_path / "arm.json").write_text(json.dumps({"entry": "t.py", "args": list(args)}), encoding="utf-8") and pair.load(  # noqa: E731
        Namespace(pair=tmp_path / "p.json", repo_root=tmp_path))
    assert load("--train-rows", "3250000", "--dev-range", "500000:550000", "--shards", "0:65", "--shard-size", "50000")
    (tmp_path / "config.json").write_text('{"data": {"train_rows": 3378606}}', encoding="utf-8")
    for bad in (("--train-rows", "3378606"), ("--train-rows", "3400000"), ("--row-start", "3250000"), ("--shard", "shard_0066.pt"),
                ("--shards", "0064", "0065"), ("--dev-range=3200000:3300000",), ("--config", "{source}/config.json"),
                ("--shards", "64", "65"), ("--shards", "66"), ("--num-shards", "68"), ("--shards", "60-70"), ("--shards", "0:68"),
                ("--train-rows", "3,378,606"), ("--rows", "3.3e6")):
        with pytest.raises(ValueError, match="tail holdout"):
            load(*bad)
    from adapter_core import tail_holdout_config
    assert all(map(tail_holdout_config, ({"num_shards": 68}, {"shards": [64, 65]}, {"shard_range": [0, 68]}, {"limit": 3378606})))
    assert not any(map(tail_holdout_config, ({"shards": [0, 64]}, {"shard_range": [0, 65]}, {"memory_limit": 8000000})))
    (tmp_path / "data").mkdir()
    for name, text in (("manifest.json", '{"source_idx_max": 3249999}'), ("rows.pt", "")):
        (tmp_path / "data" / name).write_text(text, encoding="utf-8")
    upload = ["upload-dataset", "--slug", "o/some-name", "--source", str(tmp_path / "data")]
    assert pair.tail_holdout_file(tmp_path / "data/manifest.json") is None
    for name, text in (("manifest.json", '{"source_idx_max": 3299999}'), ("shard_0065.pt", "")):
        (tmp_path / "data" / name).write_text(text, encoding="utf-8")
        assert pair.main(upload) == 2 and "never uploaded" in capsys.readouterr().out
        (tmp_path / "data" / name).write_text('{"source_idx_max": 0}', encoding="utf-8") if name == "manifest.json" else (tmp_path / "data" / name).unlink()
