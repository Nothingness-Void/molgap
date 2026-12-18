"""Shared mechanisms for desktop and server; no controller or model registry.

Import the small submodule needed by the operation. Training/state/addon owners
remain at their existing module paths to preserve checkpoint compatibility.
"""

from molgap import __path__ as _roots
from pathlib import Path as _Path

__path__.extend(str(_Path(root, "common")) for root in _roots[1:])
