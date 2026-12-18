"""Shared pieces of the two GPU jobs: paths, the M2 backbone with a chosen init seed, and the job guards."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEURAL = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
EXRBF = HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206")
sys.path[:0] = [str(HERE), str(NEURAL), str(EXRBF), str(ROOT / "src")]
sys.dont_write_bytecode = True

import engine  # noqa: E402,F401  # sets CUBLAS_WORKSPACE_CONFIG before torch
import models  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from molgap.gptrans import OGBGPTransTiny  # noqa: E402
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans  # noqa: E402
from molgap.gptrans_execution_backend import bind_model_layout  # noqa: E402
from molgap.gptrans_variants import normalized_pair_block  # noqa: E402

INIT_SEED = 43  # the accepted M2 used 42, hard-coded in molgap.gptrans_bond_local.make_bond_local_model
HOST_RAM_PERCENT, MAX_PASS_SECONDS, MAX_RESERVED_GB, MIN_FREE_GB = 85.0, 420.0, 7.5, 4.0
EXIT_NO_VRAM, EXIT_GUARD = 3, 4


def seeded_backbone(init_seed):
    """models.bare_backbone() (make_bond_local_model + pair_update_norm + layout) with the init seed as an argument."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(init_seed)
        model = OGBGPTransTiny()
        with torch.no_grad():
            model.in_degree_encoder.weight.mul_(.0897)
            model.out_degree_encoder.weight.mul_(.0897)
        model.__class__ = BondLocalGPTrans
        model.blocks = nn.ModuleList(BondLocalBlock(block) for block in model.blocks)
    for block in model.blocks:
        block.core = normalized_pair_block(block.core, "pair_update_norm")
    model = bind_model_layout(model)
    models.assert_no_batchnorm(model)
    if sum(p.numel() for p in model.parameters()) != models.PARAMS:
        raise ValueError("Backbone parameter count differs")
    return model


def patch_backbone(init_seed):
    """TGTNet, and so stage2_train, builds its backbone through models.bare_backbone."""
    models.bare_backbone = lambda: seeded_backbone(init_seed)


def require_free_vram():
    """Exit 3 before any data load when the card has too little room; cap this process at 0.9 of the card."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    free_mib = int(out.split()[0])
    if free_mib * 2**20 < MIN_FREE_GB * 1e9:
        print(f"NOT STARTED: {free_mib} MiB VRAM free, need {MIN_FREE_GB} GB", flush=True)
        raise SystemExit(EXIT_NO_VRAM)
    torch.cuda.set_per_process_memory_fraction(0.9)


class Guarded:
    """engine.Engine mixin: host-RAM watchdog, and a clean stop after 2 passes when a pass is slow or the card is full.

    The stop acts at a pass boundary, after the checkpoint is written; rerunning the job resumes it."""

    tripped = None

    def guard(self):
        if psutil.virtual_memory().percent > HOST_RAM_PERCENT:
            raise MemoryError(f"Watchdog: host RAM {psutil.virtual_memory().percent:.1f}% > {HOST_RAM_PERCENT}%")
        super().guard()

    def over_limit(self):
        if self.completed < 2:
            return False
        seconds = self.logs[-1].get("pass_seconds", 0.0)  # missing on a pass restored from a checkpoint
        reserved = torch.cuda.max_memory_reserved() / 1e9
        if seconds <= MAX_PASS_SECONDS and reserved <= MAX_RESERVED_GB:
            return False
        Guarded.tripped = f"pass {seconds:.0f} s, reserved {reserved:.2f} GB"
        print("GUARD " + Guarded.tripped, flush=True)
        return True

    def run(self, batches, passes=None, wall_seconds=0, stop=lambda: False):
        return super().run(batches, passes, wall_seconds, stop=lambda: self.over_limit() or stop())
