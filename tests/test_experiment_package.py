"""Synthetic source-only package tests. No model, dataset, or remote execution."""
import hashlib
import io
import json
import os
import subprocess
import tarfile

import pytest

from molgap.experiment_package import (
    PACKAGE_FORMAT, _name, build_experiment_source_package,
    inspect_experiment_source_package, verify_experiment_source_package,
)
from molgap.experiment_spec import ExperimentSpec
from molgap.screen_policy import canonical_fingerprint
from test_experiment_spec import payload  # Reuse the existing synthetic fixture.


FIXED_COMMIT_DATES = {name: "2026-01-01T00:00:00Z" for name in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE")}


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True,
                          capture_output=True).stdout.decode().strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.write_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True).encode())


def _build_repo(root):
    git(root, "init")
    git(root, "config", "user.email", "synthetic@example.invalid")
    git(root, "config", "user.name", "Synthetic fixture")
    git(root, "config", "core.autocrlf", "false")
    (root / ".gitattributes").write_bytes(b"* -text -filter -ident -working-tree-encoding\n")
    (root / "src" / "molgap").mkdir(parents=True)
    (root / "src" / "example.py").write_bytes(b"VALUE = 1\r\n")
    (root / "src" / "molgap" / "packed_graph_dataset.py").write_bytes(b"VALUE = 2\r\n")
    (root / "README.md").write_bytes(b"Synthetic source\n")
    git(root, "add", ".")
    git(root, "-c", "commit.gpgsign=false", "commit", "-m", "Synthetic source")


@pytest.fixture
def repo(tmp_path):
    from conftest import copy_template
    return copy_template("package_repo", _build_repo, tmp_path / "repo")


def packed(spec, repo, names, target):
    """Pack each (spec, commit, file list) once per session; every caller gets its own copy."""
    from conftest import copy_template
    key = canonical_fingerprint({"spec": spec.identity, "commit": git(repo, "rev-parse", "HEAD"), "names": names})
    return copy_template("package-" + key[:16],
                         lambda root: build_experiment_source_package(spec, repo, names, root), target)


@pytest.fixture
def package(repo, payload, tmp_path):
    return packed(ExperimentSpec(payload), repo, ["src/example.py", "README.md"], tmp_path / "package")


def resign(package):
    """Update outer hashes so malformed inner structures reach safety checks."""
    manifest_path = package / "package_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["archive_sha256"] = sha((package / "source.tar.gz").read_bytes())
    manifest["inventory_sha256"] = sha((package / "SOURCE_FILES.json").read_bytes())
    (package / "SOURCE_ARCHIVE_SHA256.txt").write_bytes(
        (manifest["archive_sha256"] + "\n").encode())
    manifest.pop("package_identity")
    manifest["package_identity"] = canonical_fingerprint(manifest)
    dump(manifest_path, manifest)


def test_binding_and_reproducibility(package, repo, payload, tmp_path):
    manifest = inspect_experiment_source_package(package, repo)
    other = tmp_path / "another-location"
    rebuilt = build_experiment_source_package(ExperimentSpec(payload), repo,
                                             ["src/example.py", "README.md"], other)
    assert manifest == rebuilt == verify_experiment_source_package(other)
    assert manifest["format"] == PACKAGE_FORMAT
    assert manifest["package_status"] == "source_packaged"
    assert not ({"ready", "replay_ready", "training_success", "cost_measured", "rml_closed"}
                & manifest.keys())
    assert manifest["spec_identity"] == ExperimentSpec(payload).identity
    assert manifest["spec_sha256"] == sha(ExperimentSpec(payload).to_json().encode())
    assert manifest["relative_allowlist"] == ["src/example.py", "README.md"]
    assert manifest["arms"] == [
        {"arm_id": arm["arm_id"], "identity": canonical_fingerprint(arm)}
        for arm in payload["arms"]
    ]
    assert (package / "source.tar.gz").read_bytes() == (other / "source.tar.gz").read_bytes()
    with tarfile.open(package / "source.tar.gz") as archive:
        assert archive.getnames() == ["README.md", "src/example.py"]
        assert archive.extractfile("src/example.py").read() == b"VALUE = 1\n"
    identity_fields = {key: value for key, value in manifest.items() if key != "package_identity"}
    assert manifest["package_identity"] == canonical_fingerprint(identity_fields)


def test_reviewed_source_and_reference_cost_roundtrip(repo, payload, tmp_path):
    name = "src/molgap/packed_graph_dataset.py"
    costs = "experiments/reference/runs/run/prospective/strict_qualification/identity/arm/cost_records.json"
    (repo / costs).parent.mkdir(parents=True)
    (repo / costs).write_bytes(b'[]\n')
    git(repo, "add", costs)
    git(repo, "-c", "commit.gpgsign=false", "commit", "-m", "Retained reference cost metadata")
    output = tmp_path / "reviewed-source"
    manifest = build_experiment_source_package(ExperimentSpec(payload), repo, [name, costs], output)
    assert manifest == verify_experiment_source_package(output, repo)
    assert manifest["relative_allowlist"] == [name, costs]
    with tarfile.open(output / "source.tar.gz") as archive:
        assert archive.extractfile(name).read() == b"VALUE = 2\n"


@pytest.mark.parametrize("name", [
    "src/molgap/family_training_outputs.py", "src/molgap/data/packed_graph.py", "tests/test_data_namespace.py"])
def test_reviewed_python_io_owner_is_source(name):
    assert _name(name) == name


@pytest.mark.parametrize("name", [
    "src/molgap/packed_graph_dataset.py.pt", "src/molgap/PACKED_GRAPH_DATASET.py", "data/family_training_outputs.py",
    "experiments/reference/runs/run/prospective/strict_qualification/identity/credentials/cost_records.json",
    "src/molgap/other_credentials.py", "tests/auth_token.py", "tests/secret.py", "credentials.json", "keys/private.pem",
    ".env", "checkpoints/model.pt", "datasets/sample.json", "../README.md", "C:/README.md", "./README.md",
    "src\\example.py", "src//example.py"])
def test_sensitive_or_unsafe_source_path_is_refused(name):
    with pytest.raises(ValueError):
        _name(name)


def test_worker_runtime_excludes_host_only_and_test_files(tmp_path, monkeypatch):
    from molgap import experiment_source_inventory as inventory
    tracked = {*inventory._TEST_SUPPORT_FILES, "tests/conftest.py", "src/molgap/__init__.py",
               "src/molgap/local_runtime.py", "src/molgap/local_training.py"}
    monkeypatch.setattr("molgap.v4_bundle._tracked_paths", lambda root: tracked)
    runtime = set(inventory.runtime_source_files(tmp_path))
    assert not {"src/molgap/local_runtime.py", "src/molgap/local_training.py"} & runtime
    assert not inventory._HOST_ONLY.intersection(runtime)
    assert not any(path.startswith("tests/") for path in runtime)


@pytest.mark.parametrize("sidecar", ["source.tar.gz", "package_manifest.json"])
def test_any_sidecar_tampering_rejected(package, sidecar):
    path = package / sidecar
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises((ValueError, UnicodeError)):
        verify_experiment_source_package(package)


@pytest.mark.parametrize("change", ["spec", "authority"])
def test_declaration_tampering_rejected(package, change):
    path = package / ("package_manifest.json" if change == "authority" else "experiment_spec.json")
    value = json.loads(path.read_bytes())
    if change == "spec":
        value["logical_run_id"] = "changed"
    else:
        value["replay_ready"] = True
    dump(path, value)
    with pytest.raises(ValueError):
        verify_experiment_source_package(package)


def test_exact_spec_and_forged_snapshot_rejected(repo, payload, tmp_path):
    class Derived(ExperimentSpec):
        pass

    for spec in (payload, Derived(payload)):
        with pytest.raises(TypeError):
            build_experiment_source_package(spec, repo, ["README.md"], tmp_path / "bad")
    spec = ExperimentSpec(payload)
    object.__setattr__(spec, "_canonical_json", json.dumps(payload, indent=2))
    with pytest.raises(ValueError):
        build_experiment_source_package(spec, repo, ["README.md"], tmp_path / "bad")
    payload["arms"][0]["family"]["name"] = "unknown"
    object.__setattr__(spec, "_canonical_json", json.dumps(payload))
    with pytest.raises(ValueError):
        build_experiment_source_package(spec, repo, ["README.md"], tmp_path / "bad")


@pytest.mark.parametrize("names", [[], ["README.md", "README.md"], ["src"]])
def test_invalid_allowlist_rejected(repo, payload, tmp_path, names):
    with pytest.raises((ValueError, RuntimeError)):
        build_experiment_source_package(ExperimentSpec(payload), repo, names, tmp_path / "bad")


@pytest.mark.parametrize("name, state", [("new.py", "untracked"), ("src/example.py", "dirty"),
                                         ("src/example.py", "staged")])
def test_uncommitted_source_rejected(repo, payload, tmp_path, name, state):
    (repo / name).write_bytes(b"changed\n")
    if state == "staged":
        git(repo, "add", name)
    with pytest.raises(RuntimeError):
        build_experiment_source_package(ExperimentSpec(payload), repo, [name], tmp_path / "bad")


def test_nonempty_and_overlapping_output_rejected(package, repo, payload):
    for output in (package, repo, repo / "src", repo / "README.md"):
        with pytest.raises(ValueError):
            build_experiment_source_package(ExperimentSpec(payload), repo,
                                            ["src/example.py", "README.md"], output)


def test_optional_repo_verification_does_not_require_head(package, repo):
    (repo / "unrelated.md").write_bytes(b"Unrelated commit\n")
    git(repo, "add", "unrelated.md")
    git(repo, "-c", "commit.gpgsign=false", "commit", "-m", "Unrelated change")
    manifest = verify_experiment_source_package(package, repo)
    assert manifest["source_commit"] != git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_bytes(b"changed\n")
    verify_experiment_source_package(package)
    with pytest.raises(ValueError, match="payload mismatch"):
        verify_experiment_source_package(package, repo)


def test_commit_blob_is_checked(package, repo):
    original = (repo / "README.md").read_bytes()
    (repo / "README.md").write_bytes(b"changed commit\n")
    git(repo, "add", "README.md")
    git(repo, "-c", "commit.gpgsign=false", "commit", "-m", "Changed source")
    commit = git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_bytes(original)
    (package / "SOURCE_COMMIT.txt").write_bytes((commit + "\n").encode())
    inventory = json.loads((package / "SOURCE_FILES.json").read_bytes())
    inventory["source_commit"] = commit
    dump(package / "SOURCE_FILES.json", inventory)
    manifest = json.loads((package / "package_manifest.json").read_bytes())
    manifest["source_commit"] = commit
    dump(package / "package_manifest.json", manifest)
    resign(package)
    with pytest.raises(ValueError, match="payload mismatch"):
        verify_experiment_source_package(package, repo)


@pytest.mark.parametrize("kind", ["traversal", "symlink", "payload"])
def test_archive_safety_even_with_recomputed_outer_hashes(package, kind):
    members = [("README.md", b"Synthetic source\n"), ("src/example.py", b"VALUE = 1\n")]
    with tarfile.open(package / "source.tar.gz", "w:gz") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if name == "README.md":
                if kind == "traversal":
                    info.name = "../README.md"
                elif kind == "symlink":
                    info.type, info.linkname = tarfile.SYMTYPE, "src/example.py"
                elif kind == "payload":
                    data = b"X" * len(data)
            info.size = len(data) if info.isfile() else 0
            archive.addfile(info, io.BytesIO(data) if info.isfile() else None)
    resign(package)
    with pytest.raises(ValueError):
        verify_experiment_source_package(package)


@pytest.mark.parametrize("change", ["hash", "boolean_size"])
def test_inventory_entry_tampering_even_with_recomputed_identity(package, change):
    path = package / "SOURCE_FILES.json"
    value = json.loads(path.read_bytes())
    if change == "hash":
        value["files"][0]["sha256"] = "0" * 64
    else:
        value["files"][0]["bytes"] = True
    dump(path, value)
    resign(package)
    with pytest.raises(ValueError):
        verify_experiment_source_package(package)


def test_symlinks_rejected(repo, payload, tmp_path, package):
    link = repo / "alias.py"
    try:
        link.symlink_to(repo / "src" / "example.py")
    except OSError:
        pytest.skip("Host does not permit creating symlinks")
    with pytest.raises(ValueError, match="Symlink"):
        build_experiment_source_package(ExperimentSpec(payload), repo, ["alias.py"], tmp_path / "bad")
    directory_link = repo / "alias_dir"
    directory_link.symlink_to(repo / "src", target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        build_experiment_source_package(ExperimentSpec(payload), repo,
                                        ["alias_dir/example.py"], tmp_path / "bad")
    sidecar = package / "SOURCE_COMMIT.txt"
    copy = tmp_path / "commit.txt"
    copy.write_bytes(sidecar.read_bytes())
    sidecar.unlink()
    sidecar.symlink_to(copy)
    with pytest.raises(ValueError, match="Symlink"):
        verify_experiment_source_package(package)


def test_failure_never_publishes_complete_manifest(repo, payload, tmp_path, monkeypatch):
    import molgap.experiment_package as implementation

    def fail(**kwargs):
        (kwargs["output_dir"] / "source.tar.gz").write_bytes(b"partial")
        raise OSError("Synthetic interruption")

    monkeypatch.setattr(implementation, "build_v4_source_bundle", fail)
    output = tmp_path / "interrupted"
    with pytest.raises(OSError, match="interruption"):
        build_experiment_source_package(ExperimentSpec(payload), repo, ["README.md"], output)
    assert not (output / "package_manifest.json").exists()


@pytest.mark.parametrize("name", ["source.tar.gz"])
def test_scoped_verification_detects_same_stat_sidecar_tampering(package, name):
    import molgap.experiment_package as owner

    memo = owner._PackageVerification()
    owner.verify_experiment_source_package(package, _verification=memo)
    target = package / name
    before = target.stat()
    raw = target.read_bytes()
    target.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert target.stat().st_size == before.st_size
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError):
        owner.verify_experiment_source_package(package, _verification=memo)


def test_scoped_verification_never_reuses_repository_comparison(package, repo):
    import molgap.experiment_package as owner

    memo = owner._PackageVerification()
    owner.verify_experiment_source_package(package, repo, _verification=memo)
    (repo / "src" / "example.py").write_bytes(b"VALUE = 2\r\n")
    with pytest.raises(ValueError, match="Repository source payload mismatch"):
        owner.verify_experiment_source_package(package, repo, _verification=memo)


def test_source_staging_publishes_verified_snapshot_when_package_changes(package, tmp_path, monkeypatch):
    import molgap.common.io as io
    import molgap.experiment_package as owner

    expected = {name: (package / name).read_bytes() for name in owner.SIDECARS}
    publish = io.publish_immutable_bytes

    def mutate_after_publish(path, raw):
        result = publish(path, raw)
        (package / "source.tar.gz").write_bytes(b"changed during staging")
        return result

    monkeypatch.setattr(io, "publish_immutable_bytes", mutate_after_publish)
    initial_states = {arm: tmp_path / (arm + ".pt") for arm in ("second", "first", "different")}
    for arm, path in initial_states.items():
        path.write_bytes(b"different state" if arm == "different" else b"identical state")
    staged = owner.stage_source_inputs(package, tmp_path / "staged", initial_states)
    for name, raw in expected.items():
        target = "source_payload.bin" if name == "source.tar.gz" else name
        assert (staged / target).read_bytes() == raw
    assert {path.name for path in (staged / "initial_states").iterdir()} == {"first.pt", "different.pt"}
    assert (staged / "initial_states/first.pt").read_bytes() == b"identical state"
    assert (staged / "initial_states/different.pt").read_bytes() == b"different state"
