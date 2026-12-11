"""Fixed 500K/50K cohorts (verified sidecar loader of the TGT experiment) with topology prep attached at collation."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TGT = HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"
for p in (HERE, TGT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import topo_prep  # noqa: E402
from sidecar import Cohort, sidecar_shards  # noqa: E402

DATA = dict(fixed="D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed",
            sidecar_dir="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121",
            train_manifest="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/manifest.json",
            dev_dir="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123",
            dev_manifest="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123/manifest.json")


class PrepCohort(Cohort):
    """Cohort whose batches carry the permutation-equivariant topology tensors (topo_prep.attach)."""

    def make_batch(self, rows):
        return topo_prep.attach(super().make_batch(rows))


def load(role, rows=None):
    shards = sidecar_shards(DATA["sidecar_dir"], DATA["train_manifest"], DATA["dev_manifest"], DATA["dev_dir"])
    return PrepCohort(DATA["fixed"], shards, role, rows=rows)
