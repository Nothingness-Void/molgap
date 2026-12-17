"""Compatibility import for historical experiment scripts."""
import os
from pathlib import Path
import sys
from importlib.util import find_spec

if os.environ.get("MOLGAP_GPTRANS_T2") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "archive"))
if find_spec("gptrans_t2") is None:
    raise ImportError("Enable the archived gptrans_t/2 plugin in PowerShell with $env:MOLGAP_GPTRANS_T2='1'")
from gptrans_t2 import submission

sys.modules[__name__] = submission
