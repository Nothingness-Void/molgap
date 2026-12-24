"""Test-time import helpers for CLI modules that live outside `src/`.

Reusable logic lives in `src/molgap/`. A few tests still cover helper functions
that belong to a thin CLI (argument parsing, split manifests), and those CLIs sit
under `production/` or `experiments/` rather than in the installed package. This
maps a stable dotted name onto each such file so the tests do not encode the
directory layout, which is the thing most likely to move again.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Do not collect an absent plugin's own integration tests. Installed plugins must import.
collect_ignore_glob = []
for platform, suites in {
    "kaggle": ["test_kaggle_*.py", "test_package_check.py", "test_experiment_workflow_resume.py", "test_family_cpu_lane.py"],
    "ims": ["test_ims_*.py"],
}.items():
    if not (REPO_ROOT / "platforms" / platform / "platform.json").is_file():
        collect_ignore_glob.extend(suites)


# dotted alias -> path relative to the repository root
CLI_MODULES = {
    "cli.train_encoder": "production/03_train/scripts/training/train_encoder.py",
    "cli.build_repaired_2m_schnet_ab_subset": (
        "production/02_graphs/scripts/data/build_repaired_2m_schnet_ab_subset.py"
    ),
    "cli.train_three_gps_embedding_residual": (
        "experiments/_scripts/train_three_gps_embedding_residual.py"
    ),
    "cli.train_hierarchical_2d3d_fusion": (
        "experiments/_scripts/train_hierarchical_2d3d_fusion.py"
    ),
    "cli.build_database": "production/07_database/scripts/build_database.py",
}


def _load(alias: str, relative: str):
    if alias in sys.modules:
        return sys.modules[alias]
    path = REPO_ROOT / relative
    if not path.exists():
        raise FileNotFoundError(f"CLI alias {alias!r} points to missing file: {path}")
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for CLI alias {alias!r}: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(alias, None)
        raise
    return module


_TEMPLATES: dict = {}


def copy_template(key, build, dst):
    """Build `key`'s template once per session, then copy it (with `.git`) into `dst` in milliseconds."""
    if key not in _TEMPLATES:
        _TEMPLATES[key] = tempfile.TemporaryDirectory(prefix=f"molgap-tpl-{key}-")
        build(Path(_TEMPLATES[key].name))
    shutil.copytree(_TEMPLATES[key].name, dst, dirs_exist_ok=True)
    return dst


@pytest.fixture
def cli_module():
    """Only the test asking for a CLI imports it; normal collection stays light."""
    def load(alias):
        return _load(alias, CLI_MODULES[alias])
    return load


@pytest.fixture(autouse=True)
def _no_vault_refresh(monkeypatch, tmp_path_factory):
    # Terminal closure rebuilds the real vault and every submit appends to the real latency log; tests must touch neither.
    monkeypatch.setenv("MOLGAP_VAULT_AUTOREFRESH", "0")
    monkeypatch.setenv("MOLGAP_SUBMIT_LATENCY", str(tmp_path_factory.getbasetemp() / "submit_latency.jsonl"))


# Infra tests that touch no data and no network, kept under ~5 minutes in total (U9). Add a file here only after timing it;
# slow infra files (test_local_storage, test_kaggle_submission, test_modular_experiment_cli, test_experiment_launch, test_experiment_package,
# test_experiment_staging, test_local_testing, test_repository_layout, test_reform_distribution) stay out.
INFRA_FAST_FILES = {
    "test_kaggle_accelerator_push", "test_source_dependencies", "test_kaggle_bootstrap", "test_kaggle_exact_metadata",
    "test_kaggle_fixed_mirror", "test_kaggle_owned_absence", "test_kaggle_quota_monitor", "test_ims_v4_submit", "test_v4_runtime",
    "test_v5_common", "test_machine_paths", "test_experiment_cli", "test_experiment_spec", "test_shared_resume_transport",
    "test_retention", "test_submit_latency", "test_checkers",
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.stem in INFRA_FAST_FILES:
            item.add_marker(pytest.mark.infra_fast)
