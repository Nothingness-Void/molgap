"""B: explicit machine-local storage and no-clobber streaming migration."""
import json
import sys
import pytest
from molgap.common.paths import MachinePaths

def profile(tmp_path):
    return MachinePaths(python=sys.executable,data_root=tmp_path/"data",
                        artifact_root=tmp_path/"artifacts",scratch_root=tmp_path/"scratch")


def test_machine_paths_bind_run_attempt_without_worktree_storage(tmp_path):
    paths=profile(tmp_path).outside_checkout(tmp_path/"code")
    assert paths.run_directory("run-42","attempt-1")==tmp_path/"artifacts/runs/run-42/attempt-1"
    with pytest.raises(ValueError):paths.run_directory("../code","attempt-1")
    with pytest.raises(ValueError):paths.outside_checkout(tmp_path/"artifacts/code")
    raw={"format":"molgap-machine-paths-v1",**{k:str(getattr(paths,k)) for k in
        ("python","data_root","artifact_root","scratch_root")}}
    f=tmp_path/"profile.json";f.write_text(json.dumps(raw,indent=2)+"\n")
    assert MachinePaths.from_file(f).run_directory("run-42","attempt-1")==paths.run_directory("run-42","attempt-1")
    raw["other_credentials"] = {"demo": str(tmp_path / "key")}
    f.write_text(json.dumps(raw))
    assert MachinePaths.from_file(f).credentials["other"]["demo"] == tmp_path / "key"
    raw["other_credentials"]["demo"] = "relative"
    f.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="absolute"):
        MachinePaths.from_file(f)
    f.write_text('{"format":"x","format":"y"}')
    with pytest.raises(ValueError,match="Duplicate"):MachinePaths.from_file(f)


def test_owner_selection_and_pinned_receipt(tmp_path):
    creds = pytest.importorskip("molgap.kaggle_credentials")
    default = creds._resolve_targets(None, tmp_path)[0][1]
    default.parent.mkdir()
    default.write_text('{"username":"alice","key":"fake"}')
    mapped = tmp_path / "mapped.json"
    mapped.write_bytes(default.read_bytes())
    machine = tmp_path / "profile.json"
    machine.write_text(json.dumps({"kaggle_credentials": {"alice": str(mapped)}}))
    select = creds.resolve_owner_credentials
    assert select("alice", profile_path=machine, key_dir=tmp_path) == mapped
    assert select("alice", default, profile_path=machine) == default
    with pytest.raises(ValueError, match="does not match"):
        select("bob", default)
    mapped.unlink()
    assert select("alice", profile_path=machine, key_dir=tmp_path) == default
