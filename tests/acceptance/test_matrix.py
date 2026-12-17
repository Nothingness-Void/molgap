"""Submit acceptance matrix: 8 platform x experiment cells, each one real finished config through `run.py -- submit --dry-run`.

A passing cell: exit 0, state DRY_RUN, a submit artifact the platform's own loader accepts. Cells that fail today are
xfail(strict=True) with the pitfall id (see D:/molgap-artifacts/infra_pitfalls_20261217.md); fixing one flips it to XPASS, which fails
the run until the marker is removed."""
import pytest

from .conftest import REPO, check_artifact, make_fixture, unified_submit

CELLS = [  # id, platform, experiment, artifact kind, resume, extra flags, xfail reason
    ("local_queue", "local", "pcqm_c1_capacity_500k_local_20261214", "sched", None, (), "U3: local dry-run emits no scheduler job file (the local adapter runs in the foreground, never queues)"),
    ("local_resume", "local", "pcqm_c1_capacity_500k_local_20261214", "sched", "c1_control", ("--resume",), "U3/W3: unified submit has no resume option"),
    ("kaggle_pair", "kaggle", "pcqm_gptrans_bondlocal_pairnorm_100k", "pair", None, (), "U3: dry-run writes no pair.json (this config has no contract.submit.pair; 66 Kaggle configs lack it)"),
    ("kaggle_single", "kaggle", "pcqm_k1_swiglu_100k_20261106", "pair", None, ("--allow-idle-gpu",), "U3: single-arm needs --allow-idle-gpu and writes no pair.json"),
    ("kaggle_resume", "kaggle", "pcqm_gptrans_bondlocal_pairnorm_lr_500k", "pair", "pairnorm_lr1e3", ("--resume",), "U3/U4: unified submit cannot pass --new-push"),
    ("ims_single", "ims", "pcqm_grit_spse_500k_20261118", "ims_run", None, (), "U3: IMS experiments have run_spec.json, no experiment.json"),
    ("ims_serial", "ims", "pcqm_fast_engine_500k_ims_20261125", "ims_serial", None, (), "U3: IMS serial chain has serial_spec.json, no experiment.json"),
    ("ims_resume", "ims", "pcqm_demol_full_scale_ims_20261129", "ims_serial", "demol-full-s42", ("--resume",), "U3/U4: unified submit has no resume option for IMS"),
]


@pytest.mark.acceptance
@pytest.mark.parametrize("cell", [pytest.param(c, id=c[0]) for c in CELLS
                                  if (REPO / "platforms" / c[1]).is_dir()])
def test_submit_dry_run_cell(cell, tmp_path):
    _, platform, experiment, kind, pause_arm, flags, _ = cell
    repo = make_fixture(tmp_path, experiment, pause_arm)
    payload = unified_submit(repo, experiment, *flags)
    check_artifact(kind, payload, repo)
