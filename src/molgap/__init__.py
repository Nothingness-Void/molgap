"""MolGap — OLED molecular property prediction.

Re-exports the cheap path/config constants eagerly. The inference API
(``predict_smiles``, ``load_hybrid``, …) is exposed lazily via ``__getattr__``
so ``import molgap`` does not pull in torch / torch_geometric until you
actually run a prediction.
"""
import os as _os
from pathlib import Path as _Path

# Keep existing import and pickle names for the installed platform modules.
__path__.extend(str(p) for p in sorted(_Path(__file__).resolve().parents[2].glob("platforms/*/molgap")))

_os.environ.setdefault("PYTHONUTF8", "1")  # child Pythons decode and encode UTF-8 whatever the console code page (U1)

from .constants import (
    REPO_ROOT, DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR,
    PRODUCTION_DIR, EXPERIMENTS_DIR, PLATFORMS_DIR,
    TARGET_COLS, METADATA_COLS,
    GRAPHS_PHASE6,
    MODEL_PHASE6,
    PARAMS_PHASE6,
    MODEL_REGISTRY, SEED,
)

_LAZY_CONSTANTS = {"DATA_PHASE3", "DATA_PHASE6_LARGE", "GRAPHS_PHASE4",
                   "MODEL_PHASE4", "PARAMS_PHASE4"}
# Preserve the old star-import surface without importing historical constants
# or expanding it to inference functions (which would eagerly import Torch).
__all__ = [name for name in globals() if not name.startswith("_")] + sorted(_LAZY_CONSTANTS)

# Lazily forwarded to molgap.inference on first access (keeps torch out of import).
_LAZY_API = {
    "predict_smiles",
    "predict_smiles_batch",
    "predict_smiles_batch_hybrid",
    "predict_smiles_batch_hybrid_conformer_ensemble",
    "predict_smiles_batch_repaired_2m_2d",
    "predict_smiles_batch_routed_dual_gps",
    "predict_smiles_ensemble",
    "load_model",
    "load_hybrid",
    "load_repaired_2m_2d",
    "load_routed_dual_gps_hybrid",
}


def __getattr__(name):
    if name in _LAZY_CONSTANTS:
        from . import constants
        return getattr(constants, name)
    if name in _LAZY_API:
        from . import inference
        return getattr(inference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_API | _LAZY_CONSTANTS)
