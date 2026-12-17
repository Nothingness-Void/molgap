"""U5/F2/F4: what is packed is checked in a clean interpreter against the Kaggle image's public package list."""
from __future__ import annotations

import pickle
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

from molgap import kaggle_unified as ku
from molgap import kaggle_image as package_check


REAL_LIST = package_check.IMAGE_FILE


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in {"src/molgap/__init__.py": "", "src/molgap/pcqm_wedge.py": "", "src/molgap/training_reproducibility.py": "", **files}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def _stage(tmp_path: Path, repo: Path, name="stage", **options):
    manifest = {"owner": "owner", "slug": "probe-kernel", "arms": [{"arm_id": n, "entry": "exp/train.py"} for n in "ab"],
                **options.pop("manifest", {})}
    return ku.stage_dual_t4_bundle(manifest, tmp_path / name, repo_root=repo, allow_dirty=True, **options)


def _image(tmp_path: Path, monkeypatch, *lines: str) -> None:
    listing = tmp_path / "image_packages.txt"
    listing.write_text("# test image\n" + "\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(package_check, "IMAGE_FILE", listing)


def test_a_module_missing_from_the_image_list_is_refused(tmp_path: Path, monkeypatch) -> None:
    repo = _repo(tmp_path / "repo", {"exp/train.py": "import scipy\nimport sklearn\n"})
    _image(tmp_path, monkeypatch, "scipy==1.16.3")  # scikit-learn is not on this list
    with pytest.raises(ValueError, match=r"image_packages.txt.*\['sklearn'\]"):
        _stage(tmp_path, repo, check_imports=False)
    _image(tmp_path, monkeypatch, "scipy==1.16.3", "scikit-learn==1.6.1")  # the alias maps sklearn to its package
    assert _stage(tmp_path, repo, name="ok", check_imports=False)["clean_check"] == {"status": "SKIPPED"}
    real = package_check.image_index(REAL_LIST)  # the committed list: torch_geometric and rdkit are not in the image unless declared
    assert package_check.not_in_image({"scipy", "numpy", "torch", "rdkit", "torch_geometric"}, {"torch_geometric"}, real) == ["rdkit"]


def test_the_import_check_runs_in_a_clean_interpreter_not_this_venv(tmp_path: Path, monkeypatch) -> None:
    import yaml  # noqa: F401  # this venv has it; the clean env below does not
    repo = _repo(tmp_path / "repo", {"exp/train.py": "import yaml\n"})
    _image(tmp_path, monkeypatch, "PyYAML==6.0.5")
    env = tmp_path / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True, capture_output=True)
    monkeypatch.setenv("MOLGAP_KAGGLE_ENV_DIR", str(env))
    monkeypatch.setattr(package_check, "_uv_install", lambda *_: None)  # nothing is installed: the env stays bare
    with pytest.raises(RuntimeError, match="(?s)clean env.*imports yaml"):
        _stage(tmp_path, repo)
    assert (env / "installed.json").is_file() and "PyYAML==6.0.5" in (env / "installed.json").read_text(encoding="utf-8")


def test_a_different_major_version_in_the_clean_env_is_refused(tmp_path: Path, monkeypatch) -> None:
    got = {"torch": "2.8.0+cpu", "numpy": "1.26.4", "torch-geometric": "2.6.1"}  # the list says torch 2.14.1+cu130, numpy 2.4.6
    assert package_check.major_mismatches(["torch==2.14.1+cu130", "numpy==2.4.6", "torch-geometric==2.6.1", "scipy==1.16.3", "tqdm"], got) == [
        "numpy: image lists 2.4.6, clean env has 1.26.4"]  # +cu and minor ignored; absent and unpinned skipped
    env = tmp_path / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(env)], check=True, capture_output=True)
    monkeypatch.setattr(package_check, "_installed", lambda *_: got)
    with pytest.raises(RuntimeError, match="numpy: image lists 2.4.6"):
        package_check.clean_python({"numpy"}, index={"numpy": "numpy==2.4.6"}, env_dir=env, installer=lambda *_: None)


def test_a_stdlib_only_stage_passes_the_clean_check_and_is_the_only_kind_that_may_push(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"exp/train.py": "import json\n", "exp/lost.py": "import json\nimport nosuchmodule_xyz\n"})
    receipt = _stage(tmp_path, repo)
    assert receipt["clean_check"]["status"] == "PASSED" and receipt["clean_check"]["env"] == "stdlib-only"
    assert ku.submit_dual_t4_bundle(tmp_path / "stage")[0]["clean_check"] == "PASSED"
    skipped = _stage(tmp_path, repo, name="skipped", check_imports=False)  # a stage nobody checked
    assert skipped["clean_check"]["status"] == "SKIPPED"
    result, code = ku.submit_dual_t4_bundle(tmp_path / "skipped", execute=True)
    assert (result["status"], code) == ("BLOCKED", 2) and "clean-environment" in result["reason"]


@pytest.mark.parametrize("zipped", [False, True])
def test_shard_pickles_bring_their_project_classes_and_packages(tmp_path: Path, monkeypatch, zipped) -> None:
    mod = types.ModuleType("molgap.newmod")
    mod.Thing, mod.Other = (type(n, (), {"__module__": "molgap.newmod"}) for n in ("Thing", "Other"))
    pyg = types.ModuleType("torch_geometric.data.data")
    pyg.Data = type("Data", (), {"__module__": "torch_geometric.data.data"})
    for name, module in (("molgap.newmod", mod), ("torch_geometric", types.ModuleType("torch_geometric")),
                         ("torch_geometric.data", types.ModuleType("torch_geometric.data")), ("torch_geometric.data.data", pyg)):
        monkeypatch.setitem(sys.modules, name, module)
    blob = pickle.dumps([mod.Thing(), mod.Other(), pyg.Data()], protocol=4)  # the module name is reused: it comes back through the memo
    shard = tmp_path / "data" / "train_shard_0000.pt"
    shard.parent.mkdir()
    if zipped:  # torch.save writes a zip holding <name>/data.pkl
        with zipfile.ZipFile(shard, "w") as archive:
            archive.writestr("train_shard_0000/data.pkl", blob)
    else:
        shard.write_bytes(blob)
    assert package_check.pickle_refs(shard) >= {("molgap.newmod", "Thing"), ("molgap.newmod", "Other"), ("torch_geometric.data.data", "Data")}
    repo = _repo(tmp_path / "repo", {"exp/train.py": "import json\n", "src/molgap/newmod.py": "class Thing: pass\nclass Other: pass\n"})
    monkeypatch.setattr(ku, "DATASET_SOURCES", {})  # the hand-kept list names nothing
    monkeypatch.setattr(ku, "_local_shards", lambda slug: [shard] if slug == "pcqm4mv2-ogb-fixed-100k-v1" else [])
    receipt = _stage(tmp_path, repo, check_imports=False, manifest={"data_preset": "pcqm100k", "extra_source_files": ["src/molgap/newmod.py"]})  # the lane also names it by hand
    assert "src/molgap/newmod.py" in receipt["embedded_files"]
    kernel = (tmp_path / "stage" / "kernel" / "kernel.py").read_text(encoding="utf-8")
    assert "torch-geometric==2.6.1" in kernel  # the pickled package is installed in the kernel without anyone listing it


def test_ims_archive_missing_a_project_module_is_refused(tmp_path: Path) -> None:
    if not (Path(__file__).resolve().parents[1] / "platforms/ims/v4_submit/submit_from_windows.py").is_file():
        pytest.skip("IMS packager is absent from this isolated checkout")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "ims" / "v4_submit"))
    try:
        import submit_from_windows as ims
    finally:
        sys.path.pop(0)
    repo = _repo(tmp_path / "repo", {"exp/run.py": "import hidden_helper\n", "exp/hidden_helper.py": "X = 1\n", "exp/contract.json": "{}", ".gitignore": "hidden_helper.py\n"})
    for step in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *step], check=True, capture_output=True)
    template = tmp_path / "spec.json"
    template.write_text('{"run_id": "probe-run", "contract": {"path": "exp/contract.json"}, "stages": {"train": {"entrypoint": "exp/run.py"}}}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="hidden_helper"):
        ims.package(repo, template, tmp_path / "payload")  # git archive leaves out what .gitignore hides, and the entry needs it
    assert not (tmp_path / "payload").exists()  # a rejected payload is not left to be reused
    (repo / ".gitignore").write_text("", encoding="utf-8")
    for step in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "y"]):
        subprocess.run(["git", "-C", str(repo), *step], check=True, capture_output=True)
    assert ims.package(repo, template, tmp_path / "payload2")["run_id"] == "probe-run"


def test_a_file_named_by_hand_and_by_the_dataset_is_packed_once(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "repo", {"exp/train.py": "import json\n"})  # pcqm500k brings pcqm_wedge.py itself; the lane lists it too, as real lanes do
    receipt = _stage(tmp_path, repo, check_imports=False, manifest={"data_preset": "pcqm500k", "extra_source_files": ["src/molgap/pcqm_wedge.py"]})
    assert receipt["embedded_files"].count("src/molgap/pcqm_wedge.py") == 1
