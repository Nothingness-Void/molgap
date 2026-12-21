"""Build the TGT backbone under a chosen init seed.

The registered models.bare_backbone() calls construct_family_model(None, None). Since U6 (3d2333038) that call reads
recipe.seed and fails on None, so the registered code cannot build a model at the current HEAD without this patch.
make_bond_local_model(seed) is documented as bit-identical to the old fixed backbone at seed 42; verify_local.py checks it
against the pre-U6 function. Only the backbone changes. Head, DistanceInput and all other RNG use are untouched, because the
builder runs under fork_rng and leaves the global generator alone.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REGISTERED = HERE.parent / "pcqm_tgt_325m_s2s3_colab_20261207"
REFERENCE = HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"
sys.path[:0] = [str(REGISTERED), str(REFERENCE)]

import models  # noqa: E402  (the registered module under experiments/pcqm_tgt_neural_dist_500k_20261204)
from molgap.gptrans_bond_pair_norm import construct_family_model  # noqa: E402
from molgap.gptrans_execution_backend import bind_model_layout  # noqa: E402

REGISTERED_INIT_SEED = 42


def seeded_backbone(init_seed):
    model = bind_model_layout(construct_family_model(SimpleNamespace(seed=int(init_seed)), None))
    models.assert_no_batchnorm(model)
    if sum(p.numel() for p in model.parameters()) != models.PARAMS:
        raise ValueError("Backbone parameter count differs")
    return model


def install(init_seed):
    """TGTNet builds its backbone through models.bare_backbone; every TGTNet built after this uses init_seed."""
    models.bare_backbone = lambda: seeded_backbone(init_seed)
