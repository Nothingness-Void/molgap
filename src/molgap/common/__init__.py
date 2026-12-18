"""Shared mechanisms for desktop and server; no controller or model registry.

Import the small submodule needed by the operation. Training/state/addon owners
remain at their existing module paths to preserve checkpoint compatibility.
"""

from pathlib import Path as _Path

__path__.extend(str(p) for p in sorted(_Path(__file__).resolve().parents[3].glob("platforms/*/molgap/common")))
