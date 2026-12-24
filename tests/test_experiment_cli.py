"""Local CLI coverage for later execution; never submit or execute a model."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from molgap import experiment_cli as cli
from molgap.experiment_launch import canonical_json
from molgap.experiment_spec import ExperimentSpec, SCHEMA_VERSION_V2
from test_experiment_spec import payload
from test_experiment_terminal import case
from test_experiment_package import package, repo


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs/operations/examples"
SHA = "0" * 64


@pytest.fixture
def spec_file(tmp_path, payload):
    path = tmp_path / "spec.json"
    path.write_bytes(ExperimentSpec(payload).to_json().encode())
    return path


def invoke(capsys, args, expected=0):
    assert cli.main([str(arg) for arg in args]) == expected
    output = capsys.readouterr().out
    value = json.loads(output)
    assert output == canonical_json(value) + "\n"
    return value


@pytest.mark.parametrize("command", [None, "submit", "terminal"])
def test_help(capsys, command):
    with pytest.raises(SystemExit) as error:
        cli.main(([command] if command else []) + ["--help"])
    assert error.value.code == 0
    output = capsys.readouterr().out
    assert output == canonical_json(json.loads(output)) + "\n"
    assert "usage:" in json.loads(output)["help"]


@pytest.mark.parametrize("filename", ["k1_v1.json"])
def test_retired_family_examples_fail_closed(capsys, filename):
    path = EXAMPLES / filename
    assert "no data access authorized" in path.read_text(encoding="utf-8")
    result = invoke(capsys, ["validate-spec", "--spec", path], 2)
    assert result["status"] == "ERROR"
    assert result["error"]["message"] == "Unknown family/version"


def test_active_family_spec_validates(capsys, spec_file):
    spec = ExperimentSpec.from_json(spec_file.read_text())
    result = invoke(capsys, ["validate-spec", "--spec", spec_file])
    assert result == {"spec_identity": spec.identity, "spec": spec.to_dict()}
    assert {(arm["family"]["name"], arm["family"]["version"]) for arm in result["spec"]["arms"]} == {
        ("gptrans_t", "2")}


@pytest.mark.parametrize("change", ["not_json", "duplicate", "pretty"])
def test_bad_or_noncanonical_spec_is_refused(capsys, spec_file, change):
    raw = spec_file.read_text()
    bad = {"not_json": "{", "duplicate": '{"logical_run_id":"hidden",' + raw[1:],
           "pretty": json.dumps(json.loads(raw), indent=2)}[change]
    spec_file.write_bytes(bad.encode())
    assert invoke(capsys, ["validate-spec", "--spec", spec_file], 2)["status"] == "ERROR"


def test_invalid_local_paths(capsys, tmp_path):
    for path in (tmp_path / ".." / "escape.json", tmp_path / "missing.json"):
        invoke(capsys, ["validate-spec", "--spec", path], 2)


def test_release_command_reports_nonpass_and_rejects_duplicate_binding(capsys, monkeypatch, spec_file, tmp_path):
    monkeypatch.setattr(cli, "check_release_inputs", Mock(return_value={
        "status": "RELEASE_INPUTS_FAILED", "errors": [{"check": "initialization"}]}))
    args = ["check-release", "--spec", spec_file, "--package", tmp_path,
            "--expected-package-identity", SHA, "--recipe-file", "arm=recipe.json",
            "--required-module", "molgap.loader"]
    assert invoke(capsys, args, 1)["status"] == "RELEASE_INPUTS_FAILED"
    assert invoke(capsys, args + ["--recipe-file", "arm=other.json"], 2)["status"] == "ERROR"


@pytest.fixture
def v2_spec_file(tmp_path, payload):
    payload["schema_version"] = SCHEMA_VERSION_V2
    payload["prospective"] = {"arms": [
        {"arm_id": arm["arm_id"], "trajectory_id": f"trajectory-{index}",
         "plan_spec_ref": f"experiments/plan-inputs/arm-{index}.json",
         "plan_spec_sha256": SHA, "output": f"experiments/synthetic/arm-{index}"}
        for index, arm in enumerate(payload["arms"])
    ]}
    spec = ExperimentSpec(payload)
    path = tmp_path / "spec-v2.json"
    path.write_bytes(spec.to_json().encode())
    return path, spec


def test_plan_prospective_keeps_library_output_off_stdout(
        capsys, monkeypatch, tmp_path, v2_spec_file):
    path, _ = v2_spec_file

    def noisy_plan(*_):
        print("planning diagnostic")
        return {"status": "PROSPECTIVE_PLANNED_RML_PENDING"}, 0

    monkeypatch.setattr(cli, "plan_prospective", noisy_plan)
    assert cli.main(["plan-prospective", "--spec", str(path),
                     "--repo-root", str(tmp_path)]) == 0
    output = capsys.readouterr()
    assert output.out == canonical_json({
        "status": "PROSPECTIVE_PLANNED_RML_PENDING",
    }) + "\n"
    assert output.err == "planning diagnostic\n"


@pytest.mark.parametrize(("command", "input_option", "input_name"), [("prepare-workflow", "--plan", "plan.json")])
def test_prepare_commands_default_to_compact_report_and_support_verbose(
        capsys, monkeypatch, spec_file, tmp_path, command, input_option, input_name):
    full = {"status": "PREPARED_FOR_PLATFORM", "package_identity": SHA,
            "full_owner_detail": {"release": "retained"}}
    def prepared_dispatch(*_args, **_kwargs):
        (tmp_path / "prepared").mkdir(exist_ok=True)
        (tmp_path / "prepared" / "workflow_report.json").write_text("{}")
        return full, 0
    dispatch = Mock(side_effect=prepared_dispatch)
    monkeypatch.setattr(cli, "_dispatch", dispatch)
    common = [command, "--spec", spec_file, "--repo-root", tmp_path,
              "--output", tmp_path / "prepared", input_option, tmp_path / input_name]

    compact = invoke(capsys, common)
    assert compact["status"] == "PREPARED_FOR_PLATFORM"
    assert compact["package_identity"] == SHA
    assert compact["report"] == str(tmp_path / "prepared" / "workflow_report.json")
    assert "full_owner_detail" not in compact

    assert invoke(capsys, common + ["--verbose"]) == full
    assert dispatch.call_count == 2


@pytest.mark.parametrize("execute", [False, True])
def test_terminal_gate(capsys, monkeypatch, case, spec_file, tmp_path, execute):
    spec, value = case
    descriptor = tmp_path / "descriptor.json"
    descriptor.write_bytes(canonical_json(value).encode())
    translate = Mock(return_value=[{"arm_identifier": "example"}])
    close = Mock(return_value=[{"pipeline_status": "COMPLETE"}])
    monkeypatch.setattr(cli, "translate_terminal_descriptor", translate)
    monkeypatch.setattr(cli, "execute_terminal_descriptor", close)
    args = ["terminal", "--spec", spec_file, "--descriptor", descriptor, "--repo-root", tmp_path]
    result = invoke(capsys, args + (["--execute"] if execute else []))
    assert result["executed"] is execute
    called, forbidden = (close, translate) if execute else (translate, close)
    called.assert_called_once_with(tmp_path, spec, cli.TerminalDescriptor(spec, value))
    forbidden.assert_not_called()


@pytest.mark.parametrize("mutation", ["path", "duplicate"])
def test_terminal_fail_closed(capsys, monkeypatch, case, spec_file, tmp_path, mutation):
    spec, value = case
    close = Mock()
    monkeypatch.setattr(cli, "execute_terminal_descriptor", close)
    if mutation == "path":
        value["arms"][0]["trajectory"] = "../escape.json"
    raw = canonical_json(value)
    if mutation == "duplicate":
        raw = '{"arms":[],' + raw[1:]
    path = tmp_path / "descriptor.json"
    path.write_bytes(raw.encode())
    invoke(capsys, ["terminal", "--spec", spec_file, "--descriptor", path,
                    "--repo-root", tmp_path, "--execute"], 2)
    close.assert_not_called()


@pytest.mark.parametrize("extra", [["--worker", "arbitrary.module:call"], ["--submit"], ["--ready-for-desktop"]])
def test_no_hidden_runner_switches(capsys, spec_file, tmp_path, extra):
    invoke(capsys, ["validate-spec", "--spec", spec_file, *extra], 2)
    assert not (tmp_path / "out").exists()


def test_execute_cannot_be_abbreviated(capsys, monkeypatch, spec_file, tmp_path):
    close = Mock()
    monkeypatch.setattr(cli, "execute_terminal_descriptor", close)
    invoke(capsys, ["terminal", "--spec", spec_file, "--descriptor", tmp_path / "absent",
                    "--repo-root", tmp_path, "--exec"], 2)
    close.assert_not_called()


def test_real_package_and_receipt_outputs(capsys, spec_file, repo, tmp_path):
    directory = tmp_path / "source-package"
    manifest = invoke(capsys, ["package", "--spec", spec_file, "--repo-root", repo,
                               "--output", directory, "--allowlist", "src/example.py"])
    assert manifest["relative_allowlist"] == ["src/example.py"]
    receipts = tmp_path / "receipt-snapshots"
    receipts.mkdir()
    result = invoke(capsys, ["launch-receipt", "--spec", spec_file, "--package", directory,
                            "--expected-package-identity", manifest["package_identity"],
                            "--output-dir", receipts])
    assert result["submission_state"] == "NOT_SUBMITTED"
    assert result["submitter_status"] == "SUBMIT_UNIMPLEMENTED"
    assert (receipts / (result["launch_identity"] + ".json")).read_bytes() == canonical_json(result).encode()
