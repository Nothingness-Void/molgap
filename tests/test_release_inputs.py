"""Synthetic release regressions; no real graph roles or network."""
from dataclasses import replace
import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import torch

from molgap.experiment_package import build_experiment_source_package
from molgap.experiment_preflight import check_release_inputs
from molgap.experiment_spec import ExperimentSpec
from molgap.v4_runtime import state_dict_sha256, inspect_frozen_state_artifact
from test_experiment_package import FIXED_COMMIT_DATES, git, packed
from test_experiment_spec import arm, screen_payload as payload
from test_family_training_kernel import initial_states
from test_family_training_recipe import recipe
from molgap.experiment_source_inventory import SHARED_SOURCE_FILES
from molgap.family_training_runner import build_screen_recipe


@pytest.fixture
def release(tmp_path, payload, request, monkeypatch):
    for name, date in FIXED_COMMIT_DATES.items():
        monkeypatch.setenv(name, date)  # Same commit per content, so each package packs once.
    loader_mode = getattr(request, "param", "generic")
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init")
    git(root, "config", "user.email", "synthetic@example.invalid")
    git(root, "config", "user.name", "Synthetic")
    git(root, "config", "core.autocrlf", "false")
    module = root / "src/molgap"
    module.mkdir(parents=True)
    (module / "__init__.py").write_bytes(b"")
    (module / "loader.py").write_bytes(b"from .child import VALUE\n")
    (module / "child.py").write_bytes(b"VALUE = 1\n")
    (root / "recipe.json").write_bytes(b'{"epochs":10}\r\n')
    allowlist = ["src/molgap/__init__.py", "src/molgap/loader.py", "src/molgap/child.py", "recipe.json"]
    use_loader = loader_mode not in {"generic", "dataset_binding", "broken_dataset_resolver"}
    if loader_mode != "generic":
        owner = Path(__file__).resolve().parents[1]
        for relative in sorted(set(SHARED_SOURCE_FILES) - set(allowlist)):
            if not relative.startswith("src/molgap/"):
                continue
            name = relative.removeprefix("src/molgap/")
            source = (owner / relative).read_bytes()
            if name == "family_training_data.py" and loader_mode == "broken_dataset_resolver":
                source += (b"\ndef resolve_training_manifest(root, selection):\n"
                           b"    raise ValueError('packaged broken dataset resolver')\n")
            if name == "family_training_kernel.py" and loader_mode == "broken":
                source += (b"\ndef load_family_model(recipe, path):\n"
                           b"    raise ValueError('packaged broken GPTrans loader')\n")
            if name == "family_training_runner.py" and loader_mode == "rewrapped_output_io":
                source += (b"\ndef atomic_json(path, value):\n"
                           b"    import json\n    path.parent.mkdir(parents=True, exist_ok=True)\n"
                           b"    path.write_text(json.dumps({'rows': value} if isinstance(value, list) else value))\n")
            destination = module / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source)
            allowlist.append("src/molgap/" + name)
    if use_loader:
        path, digest = request.getfixturevalue("initial_states")["gptrans_t"]
        configuration = replace(recipe(development=False), initialization_sha256=digest)
        record = build_screen_recipe("reference", configuration=configuration,
                                     family=("gptrans_t", "2"), train_role_identity="train")
        (root / "recipe.json").write_text(json.dumps(record), encoding="utf-8")
        payload["arms"][1] = arm("gptrans_t", "2", "gptrans_b")
    dataset_manifests = None
    if loader_mode in {"dataset_binding", "broken_dataset_resolver"}:
        dataset_manifest = tmp_path / "dataset" / "slug" / "manifest.json"
        dataset_manifest.parent.mkdir(parents=True)
        dataset_manifest.write_text('{"fixture":"metadata only"}', encoding="utf-8")
        dataset_sha = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
        recipe_record = {
            "format": "molgap-family-training-recipe-v1",
            "dataset": {
                "manifest": "slug/manifest.json",
                "manifest_sha256": dataset_sha,
                "development": False,
            },
        }
        (root / "recipe.json").write_text(
            json.dumps(recipe_record, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        dataset_manifests = {arm["arm_id"]: dataset_manifest for arm in payload["arms"]}
    git(root, "add", ".")
    git(root, "-c", "commit.gpgsign=false", "commit", "-m", "fixture")
    states = {}
    packaged_recipe = (root / "recipe.json").read_bytes().replace(b"\r\n", b"\n")
    for declaration in payload["arms"]:
        arm_id = declaration["arm_id"]
        if not use_loader:
            state = {"weight": torch.arange(3, dtype=torch.float32)}
            digest = state_dict_sha256(state)
            path = tmp_path / (arm_id + ".pt")
            torch.save(state, path)
        declaration["initialization"]["state_sha256"] = digest
        declaration["training"]["recipe"]["sha256"] = hashlib.sha256(packaged_recipe).hexdigest()
        states[arm_id] = path
    spec = ExperimentSpec(payload)
    package = tmp_path / "package"
    packed(spec, root, allowlist, package)
    manifest = json.loads((package / "package_manifest.json").read_bytes())
    options = {"expected_package_identity": manifest["package_identity"],
        "recipe_files": {a["arm_id"]: "recipe.json" for a in payload["arms"]},
        "initial_states": states, "required_modules": ["molgap.loader"]}
    if dataset_manifests is not None:
        options["dataset_manifests"] = dataset_manifests
    return spec, package, options


@pytest.mark.parametrize("release", ["broken"], indirect=True)
def test_generic_inspector_pass_cannot_hide_broken_packaged_gptrans_loader(release):
    spec, package, options = release
    arm_id = "gptrans_b"
    digest = spec.to_dict()["arms"][1]["initialization"]["state_sha256"]
    assert inspect_frozen_state_artifact(options["initial_states"][arm_id],
                                         expected_state_sha256=digest)["state_sha256"] == digest
    report = check_release_inputs(spec, package, **options)
    assert report["status"] == "RELEASE_INPUTS_FAILED"
    assert report["checks"]["initialization:" + arm_id]["state_sha256"] == digest
    assert report["errors"] == [{"check": "family_initialization", "item": arm_id,
                                  "message": "packaged broken GPTrans loader", "error_type": "ValueError"}]
    assert "family_initialization:" + arm_id not in report["checks"]
    assert report["checks"]["clean_import:package"]["molgap.family_training_runner"] == "src/molgap/family_training_runner.py"


@pytest.mark.parametrize("release", ["repaired"], indirect=True)
def test_packaged_gptrans_loader_accepts_real_wrapper_with_shared_state(release):
    spec, package, options = release
    shared_state = next(iter(options["initial_states"].values()))
    options["initial_states"] = {arm: shared_state for arm in options["initial_states"]}
    report = check_release_inputs(spec, package, **options)
    assert report["status"] == "LOCAL_RELEASE_INPUTS_VERIFIED", report["errors"]
    assert report["errors"] == []
    checks = report["checks"]
    digest = spec.to_dict()["arms"][1]["initialization"]["state_sha256"]
    assert all(checks["initialization:" + arm]["state_sha256"] == digest
               for arm in options["initial_states"])
    assert checks["family_initialization:gptrans_b"] == {
        "state_sha256": digest, "tensor_count": len(torch.load(shared_state, weights_only=True)["model_state"]), "device": "cpu"}
    assert checks["family_output_io:gptrans_b"] == {
        "object_roundtrip": True, "timing_array_roundtrip": True, "device": "cpu"}
    assert "family_initialization:gptrans_t" not in checks
    assert checks["initialization:gptrans_b"]["state_sha256"] == digest
    assert checks["clean_import:package"]["molgap.family_training_runner"] == "src/molgap/family_training_runner.py"
    assert checks["clean_import:package"]["molgap.v4_runtime"] == "src/molgap/v4_runtime.py"


@pytest.mark.parametrize("release", ["rewrapped_output_io"], indirect=True)
def test_initialization_pass_cannot_hide_packaged_output_writer_failure(release):
    spec, package, options = release
    report = check_release_inputs(spec, package, **options)
    assert report["status"] == "RELEASE_INPUTS_FAILED"
    assert "family_initialization:gptrans_b" in report["checks"]
    assert "family_output_io:gptrans_b" not in report["checks"]
    assert any(error["check"] == "family_output_io" and error["item"] == "gptrans_b"
               for error in report["errors"])


def test_lf_recipe_and_isolated_imports_pass(release):
    spec, package, options = release
    report = check_release_inputs(spec, package, **options)
    assert report["status"] == "LOCAL_RELEASE_INPUTS_VERIFIED", report["errors"]
    assert report["errors"] == []
    assert report["checks"]["clean_import:package"]["molgap.child"] == "src/molgap/child.py"
    assert report["checks"]["initialization:gptrans_t"]["device"] == "cpu"


@pytest.mark.parametrize("release", ["dataset_binding"], indirect=True)
def test_shared_family_release_binds_the_dataset_manifest_in_either_layout(release, tmp_path):
    spec, package, options = release
    launch_config = tmp_path / "launch.json"
    launch_config.write_text("{}", encoding="utf-8")

    missing = dict(options)
    missing.pop("dataset_manifests")
    missing_report = check_release_inputs(
        spec, package, **missing, launch_config=launch_config)
    assert any(error["check"] == "dataset_manifest" and
               "requires a pinned dataset manifest" in error["message"]
               for error in missing_report["errors"])

    wrong_manifest = tmp_path / "wrong-manifest.json"
    wrong_manifest.write_text('{"fixture":"wrong identity"}', encoding="utf-8")
    wrong = dict(options)
    wrong["dataset_manifests"] = {
        arm_id: wrong_manifest for arm_id in options["dataset_manifests"]}
    wrong_report = check_release_inputs(
        spec, package, **wrong, launch_config=launch_config)
    assert any(error["check"] == "dataset_manifest" and
               "differs from frozen recipe" in error["message"]
               for error in wrong_report["errors"])

    report = check_release_inputs(spec, package, **options)

    assert report["status"] == "LOCAL_RELEASE_INPUTS_VERIFIED", report["errors"]
    expected_sha = hashlib.sha256(
        next(iter(options["dataset_manifests"].values())).read_bytes()).hexdigest()
    for arm_id in options["dataset_manifests"]:
        assert report["checks"]["dataset_mount_resolution:" + arm_id] == {
            "manifest_sha256": expected_sha,
            "declared_path": "slug/manifest.json",
            "layouts": ["flat", "nested"],
            "scope": "metadata_only_no_shard_decode",
        }


@pytest.mark.parametrize("release", ["broken_dataset_resolver"], indirect=True)
def test_release_rejects_broken_packaged_dataset_resolver(release):
    spec, package, options = release
    report = check_release_inputs(spec, package, **options)

    assert report["status"] == "RELEASE_INPUTS_FAILED"
    assert any(error["check"] == "dataset_mount_resolution" and
               error["message"] == "packaged broken dataset resolver"
               for error in report["errors"])


def test_multiple_release_defects_are_collected_without_unpickling(release, tmp_path):
    spec, package, options = release
    options["recipe_files"]["gptrans_t"] = "missing.json"
    options["initial_states"].pop("neural_atom_k1")
    torch.save({"weight": torch.tensor([float("nan")])}, options["initial_states"]["gptrans_t"])
    # Protocol-2 GLOBAL models the exact WedgeData dependency which imports of
    # the trainer alone do not discover. Reading these pickles never executes them.
    shard = tmp_path / "synthetic.pt"
    with zipfile.ZipFile(shard, "w") as archive:
        archive.writestr("fixture/data.pkl", b"\x80\x02cmolgap.pcqm_wedge\nWedgeData\n.")
    report = check_release_inputs(spec, package, **options, pickle_inputs=[shard])
    assert report["status"] == "RELEASE_INPUTS_FAILED"
    assert {(e["check"], e["item"]) for e in report["errors"]} >= {
        ("recipe", "gptrans_t"), ("initialization", "neural_atom_k1"), ("initialization", "gptrans_t"),
        ("module", "molgap.pcqm_wedge")}
    assert any("non-finite" in e["message"] for e in report["errors"])


def test_recipe_pin_uses_packaged_bytes_and_a_removed_pickled_class_is_reported(release, tmp_path):
    spec, package, options = release
    declaration = spec.to_dict()
    declaration["arms"][0]["training"]["recipe"]["sha256"] = hashlib.sha256(b'{"epochs":10}\r\n').hexdigest()
    # Rebuild a real package with the intentionally wrong recipe pin.
    from molgap.experiment_package import verify_experiment_source_package
    root = package.parent / "repo"
    other = package.parent / "wrong-recipe"
    changed = ExperimentSpec(declaration)
    manifest = build_experiment_source_package(changed, root,
        verify_experiment_source_package(package)["relative_allowlist"], other)
    options["expected_package_identity"] = manifest["package_identity"]
    removed = tmp_path / "removed.pt"
    with zipfile.ZipFile(removed, "w") as archive:
        archive.writestr("fixture/data.pkl", b"\x80\x02cmolgap.loader\nRemovedDataClass\n.")
    report = check_release_inputs(changed, other, **options, pickle_inputs=[removed])
    assert any(e["check"] == "recipe" and "LF bytes" in e["message"] for e in report["errors"])
    assert any(e["check"] == "pickle_symbol" and e["item"] == "molgap.loader.RemovedDataClass"
               for e in report["errors"])


def test_state_with_a_different_tensor_hash_is_rejected(tmp_path):
    path = tmp_path / "state.pt"
    torch.save({"weight": torch.ones(3)}, path)
    with pytest.raises(ValueError, match="tensor SHA"):
        inspect_frozen_state_artifact(path, expected_state_sha256="a" * 64)


def test_missing_transitive_import_does_not_fall_back_to_host(release, monkeypatch):
    spec, package, options = release
    from molgap import experiment_preflight
    unpack = experiment_preflight._unpack
    def incomplete(source, root, **kwargs):
        unpack(source, root, **kwargs)
        (root / "src/molgap/child.py").unlink()
    monkeypatch.setattr(experiment_preflight, "_unpack", incomplete)
    report = check_release_inputs(spec, package, **options)
    assert any(e["check"] == "import" and "molgap.child" in e["message"] for e in report["errors"])


def test_stale_release_report_blocks_push_before_network(release, tmp_path, monkeypatch):
    pytest.importorskip("molgap.kaggle_accelerator_push", reason="Kaggle plugin is not installed")
    from molgap import kaggle_accelerator_push
    spec, package, options = release
    kernel = tmp_path / "kernel"
    kernel.mkdir()
    script = kernel / "script.py"
    original_script = b"print('fixture')\n"
    script.write_bytes(original_script)
    (kernel / "kernel-metadata.json").write_text(json.dumps({"code_file": "script.py"}))
    report = check_release_inputs(spec, package, **options, entry_script=script)
    report_path = tmp_path / "release.json"
    report_path.write_text(json.dumps(report))
    assert kaggle_accelerator_push._verify_release_report(report_path, script)["spec_identity"] == spec.identity
    script.write_bytes(b"print('changed after check')\n")
    from unittest.mock import Mock
    post = Mock()
    monkeypatch.setattr(kaggle_accelerator_push.requests, "post", post)
    with pytest.raises(ValueError, match="changed after verification") as caught:
        kaggle_accelerator_push.push_kernel_with_accelerator(package_dir=kernel,
            credential_path=tmp_path / "not-needed.json", accelerator="NvidiaTeslaT4",
            release_report_path=report_path)
    post.assert_not_called()
    error = caught.value
    assert isinstance(error, kaggle_accelerator_push.ReleaseRecheckError)
    assert error.expected_report == report
    assert error.recheck_kind == "binding_mismatch"
    assert error.changed_checks == ["entry_script:kernel"]
    assert error.observed_report["errors"] == []
    assert error.release_recheck == {"category": "binding_mismatch",
        "changed_checks": ["entry_script"], "changed_fields": [], "failures": []}

    # Reuse this release fixture to check the bytes sent at the final edge:
    # a write after a successful recheck must not replace its verified body.
    metadata_path = kernel / "kernel-metadata.json"
    metadata = {"id": "owner/kernel", "title": "Fixture Kernel", "code_file": "script.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": True, "enable_tpu": False, "dataset_sources": ["owner/data"]}
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    metadata_path.write_bytes(metadata_bytes)
    launch_path = tmp_path / "launch.json"
    prospective_hashes = {}
    for arm in spec.to_dict()["arms"]:
        arm_id = arm["arm_id"]
        trajectory = launch_path.parent / "prospective" / arm_id / "trajectory.json"
        trajectory.parent.mkdir(parents=True, exist_ok=True)
        trajectory.write_bytes(b"{}")
        prospective_hashes[arm_id] = hashlib.sha256(b"{}").hexdigest()
    launch = {"spec_identity": spec.identity, "run_reference": metadata["id"],
              "account": "owner", "dataset_sources": metadata["dataset_sources"],
              "accelerator": "NvidiaTeslaT4", "device_count": spec.to_dict()["platform"]["device_count"],
              "prospective_sha256": prospective_hashes}
    launch_bytes = json.dumps(launch, sort_keys=True, separators=(",", ":")).encode("utf-8")
    launch_path.write_bytes(launch_bytes)
    original_script = (f'EXPECTED_LAUNCH_SHA256 = "{hashlib.sha256(launch_bytes).hexdigest()}"\n'
                       'print("fixture")\n').encode("utf-8")
    script.write_bytes(original_script)
    report = check_release_inputs(spec, package, **options, entry_script=script,
        launch_config=launch_path, kernel_metadata=metadata_path)
    assert report["status"] == "LOCAL_RELEASE_INPUTS_VERIFIED", report["errors"]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"username": "owner", "key": "fixture-key"}), encoding="utf-8")
    response = Mock()
    response.json.return_value = {"error": None, "ref": "owner/kernel", "versionNumber": 1}
    post.reset_mock()
    post.return_value = response
    real_verify = kaggle_accelerator_push._verify_release_report

    def verify_then_mutate(*args, **kwargs):
        result = real_verify(*args, **kwargs)
        script.write_bytes(b"changed after the successful recheck\n")
        metadata_path.write_bytes(json.dumps({**metadata, "title": "Changed after recheck"}).encode("utf-8"))
        return result

    monkeypatch.setattr(kaggle_accelerator_push, "_verify_release_report", verify_then_mutate)
    submitted = kaggle_accelerator_push.push_kernel_with_accelerator(
        package_dir=kernel, credential_path=credentials, accelerator="NvidiaTeslaT4",
        release_report_path=report_path)
    assert submitted["status"] == "submitted"
    request = post.call_args.kwargs["json"]
    assert request["text"].encode("utf-8") == original_script
    assert request["slug"] == metadata["id"] and request["newTitle"] == metadata["title"]
    assert script.read_bytes() != original_script

    # A captured metadata snapshot that disagrees with the report must be
    # rejected even if the file is restored before the real verifier reads it.
    script.write_bytes(original_script)
    metadata_path.write_bytes(metadata_bytes)
    captured_bad_metadata = json.dumps({**metadata, "title": "Unverified snapshot"},
                                       sort_keys=True).encode("utf-8")
    metadata_path.write_bytes(captured_bad_metadata)
    post.reset_mock()

    def restore_then_verify(*args, **kwargs):
        metadata_path.write_bytes(metadata_bytes)
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(kaggle_accelerator_push, "_verify_release_report", restore_then_verify)
    with pytest.raises(kaggle_accelerator_push.ReleaseRecheckError) as captured_error:
        kaggle_accelerator_push.push_kernel_with_accelerator(
            package_dir=kernel, credential_path=credentials, accelerator="NvidiaTeslaT4",
            release_report_path=report_path)
    assert captured_error.value.release_recheck["category"] == "binding_mismatch"
    assert "workflow" in captured_error.value.release_recheck["changed_checks"]
    post.assert_not_called()


def test_staged_source_payload_is_bound_to_the_verified_archive(release, tmp_path):
    import shutil
    spec, package, options = release
    inputs = tmp_path / "input"
    inputs.mkdir()
    for name in ("SOURCE_COMMIT.txt", "SOURCE_ARCHIVE_SHA256.txt", "SOURCE_FILES.json",
                 "experiment_spec.json", "package_manifest.json"):
        shutil.copyfile(package / name, inputs / name)
    shutil.copyfile(package / "source.tar.gz", inputs / "source_payload.bin")
    for arm, path in list(options["initial_states"].items()):
        shutil.copyfile(path, inputs / path.name)
        options["initial_states"][arm] = inputs / path.name
    assert check_release_inputs(spec, package, **options, input_root=inputs)["errors"] == []
    (inputs / "source_payload.bin").write_bytes(b"wrong uploaded archive")
    report = check_release_inputs(spec, package, **options, input_root=inputs)
    assert any(e["check"] == "input_layout" for e in report["errors"])


@pytest.mark.parametrize("release", ["dataset_binding"], indirect=True)
def test_transaction_content_reuse_still_checks_remote_layout_and_initialization_bytes(release, tmp_path):
    import shutil
    from molgap import experiment_preflight as owner
    from molgap.experiment_package import stage_source_inputs, initial_state_paths
    spec, package, options = release
    states = list(options["initial_states"].values())
    shutil.copyfile(states[0], states[1])
    memo = owner._ReleaseContentVerification()
    assert not owner.check_release_inputs(spec, package, **options, _content_verification=memo)["errors"]
    remote = tmp_path / "remote"
    stage_source_inputs(package, remote, options["initial_states"])
    assert len(list((remote / "initial_states").iterdir())) == 1
    target_manifest = remote / "slug" / "manifest.json"
    target_manifest.parent.mkdir(parents=True)
    shutil.copyfile(next(iter(options["dataset_manifests"].values())), target_manifest)
    # Files already verified elsewhere do not count as part of the mounted input.
    outside = owner.check_release_inputs(spec, package, **options, input_root=remote, _content_verification=memo)
    assert any(row["check"] == "initialization" and "outside" in row["message"] for row in outside["errors"])
    changed = dict(options,
        initial_states={arm: remote / relative
                        for arm, relative in initial_state_paths(options["initial_states"]).items()},
        dataset_manifests={arm: target_manifest for arm in options["dataset_manifests"]},
        input_root=remote)
    second = owner.check_release_inputs(spec, package, **changed, _content_verification=memo)
    assert not second["errors"] and second["checks"]["input_layout:mount"] is True
    assert second["inputs"]["input_root"] == str(remote)
    # Local mtime/size never vouch for bytes at a transport boundary.
    sidecar = remote / "SOURCE_COMMIT.txt"
    sidecar.write_bytes(b"0" * 40 + b"\n")
    failed = owner.check_release_inputs(spec, package, **changed, _content_verification=memo)
    assert failed["errors"][0]["check"] == "input_layout"
    shutil.copyfile(package / "SOURCE_COMMIT.txt", sidecar)
    next(iter(changed["initial_states"].values())).write_bytes(b"different serialized initialization")
    failed = owner.check_release_inputs(spec, package, **changed, _content_verification=memo)
    assert any(row["check"] == "initialization" for row in failed["errors"])
