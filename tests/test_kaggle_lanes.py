"""Kaggle U3: pair files from a config, the config migration, resume without a pause marker."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "platforms/kaggle"), str(REPO / "scripts"), str(REPO / "src")]
import migrate_kaggle_configs as migrate  # noqa: E402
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


def test_migration_adds_only_submit_and_keeps_the_bytes(tmp_path):
    repo = copy_config(tmp_path, PAIRED)
    copy_config(tmp_path, "pcqm_k1_hop_shell_100k")  # a one-line file
    for name in (PAIRED, "pcqm_k1_hop_shell_100k"):  # the repo's configs are already migrated: take the field off again
        f = repo / "experiments" / name / "experiment.json"
        one_line = b"\n" not in f.read_bytes().strip()
        data = json.loads(f.read_bytes().decode()); data.pop("submit", None)
        f.write_text(json.dumps(data) if one_line else json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = repo / "experiments" / PAIRED / "experiment.json"
    old = path.read_bytes()
    assert migrate.main(["--repo-root", str(repo)]) == 0 and path.read_bytes() == old, "a dry run must not write"
    assert migrate.main(["--repo-root", str(repo), "--apply"]) == 0
    new = path.read_bytes()
    assert new.startswith(old.rstrip()[:-1].rstrip()) and json.loads(new.decode()).pop("submit") == {
        "owner": "nvoid912", "slug": "molgap-gptrans-bondlocal-pairnorm-100k-s42"}
    assert {k: v for k, v in json.loads(new.decode()).items() if k != "submit"} == json.loads(old.decode())
    assert b"\n" not in (repo / "experiments/pcqm_k1_hop_shell_100k/experiment.json").read_bytes().strip()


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
