"""Constant relocation parity without weights, datasets or model imports."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from molgap import constants


_ROOT = Path(__file__).resolve().parents[1]
_CONSTANTS_FILE = _ROOT / "src/molgap/constants.py"
_BASELINE = "a7bc58de"


def _frozen_source(relative_path):
    return subprocess.check_output(
        ["git", "show", f"{_BASELINE}:{relative_path}"],
        cwd=_ROOT,
    ).decode("utf-8")


@pytest.fixture(scope="module")
def frozen_constants():
    # Use the identical __file__ and inherited environment so REPO_ROOT and
    # environment-dependent inputs cannot masquerade as relocation drift.
    module = ModuleType("_frozen_molgap_constants")
    module.__file__ = str(_CONSTANTS_FILE)
    exec(compile(_frozen_source("src/molgap/constants.py"), module.__file__, "exec"), vars(module))
    return module


def test_registry_still_shares_parameter_objects():
    registry = constants.MODEL_REGISTRY
    assert registry["phase6_schnet"]["params"] is constants.PARAMS_PHASE6
    assert registry["phase7_schnet_300k"]["params"] is constants.PARAMS_SCHNET_300K
    assert registry["repaired_2m_gps7"]["params"] is constants.PARAMS_GPS_2D
    assert registry["tensornet_300k"]["params"] is constants.PARAMS_TENSORNET_300K


def test_explicit_star_and_package_reexports_agree(frozen_constants):
    import molgap

    exports = {}
    exec("from molgap.constants import *", exports)
    for name in vars(frozen_constants):
        if not name.startswith("_"):
            assert exports[name] is getattr(constants, name), name
    assert molgap.PARAMS_PHASE4 is constants.PARAMS_PHASE4
    assert constants.AB_ENCODERS["schnet"]["params"] is constants.PARAMS_AB_SCHNET is not constants.PARAMS_SCHNET_300K


def test_constants_import_stays_lightweight():
    script = """
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "src"))
import molgap.constants
assert "torch" not in sys.modules and "molgap.inference" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-I", "-c", script, str(_ROOT)], check=True, capture_output=True, text=True)
