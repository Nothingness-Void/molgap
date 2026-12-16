"""One stage of one lane of the polar-H replicate, run by the owner trainers: M2, then a 35-pass M1, then C1.

  --stage m2   stage2_train.py arm M2_sigma015 (50 passes)      -> <out>/M2_sigma015/
  --stage m1   stage1_train.py arm M1_molmean (35 passes)       -> <out>/M1_molmean/
  --stage c1   exrbf_train.py arm C1_exrbf_frozen (20 passes)   -> <out>/C1_exrbf_frozen/   (needs --m1 and --m2)

--polar-h OVERLAY adds explicit N-H / O-H / S-H nodes to every cohort the trainers load. Without it the lane is the
heavy-atom control. Nothing else differs between the lanes. Both use backbone init --init-seed, default 43 (the
accepted models used 42, hard-coded in molgap.gptrans_bond_local). Data flags go to the trainers unchanged.
Exit: 0 done, 2 paused.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEURAL = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
EXRBF = HERE.with_name("pcqm_tgt_stage3_exrbf_500k_20261206")
sys.path[:0] = [str(NEURAL), str(EXRBF), str(ROOT / "src")]
sys.dont_write_bytecode = True

import engine  # noqa: E402,F401  # sets CUBLAS_WORKSPACE_CONFIG before torch
import models  # noqa: E402
import numpy as np  # noqa: E402
import sidecar  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

INIT_SEED, M1_PASSES = 43, 35
DATA_FLAGS = ("fixed", "sidecar-dir", "train-manifest", "dev-manifest", "dev-dir")
H_FEATURES = (0, 0, 1, 5, 0, 0, 5, 0, 0)  # OGB atom features of a bonded hydrogen
H_BOND = (0, 0, 0)


def seeded_backbone():
    """models.bare_backbone() with the backbone init seed set to INIT_SEED (same construction as the queued
    independent-M2 job, pcqm_c1_indep_m2_500k_20261216/indep_common.py)."""
    from molgap.gptrans import OGBGPTransTiny
    from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
    from molgap.gptrans_execution_backend import bind_model_layout
    from molgap.gptrans_variants import normalized_pair_block

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INIT_SEED)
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


def add_polar_h(cohort, overlay):
    """Append one node per polar H after the heavy atoms of its molecule; fix the parent's degree and H count."""
    started = time.monotonic()
    parent, position, pointer = (overlay[k].numpy() for k in ("polar_parent", "polar_pos", "polar_ptr"))
    molecules, offset = len(cohort.labels), cohort.start
    counts = np.diff(pointer[offset:offset + molecules + 1])
    x, edge, bond, pos, xptr, eptr = cohort.x, cohort.edge, cohort.bond, cohort.pos, cohort.xptr, cohort.eptr
    atoms, edges = int(xptr[-1] + counts.sum()), int(eptr[-1] + 2 * counts.sum())
    new_x = np.empty((atoms, x.shape[1]), dtype=x.dtype)
    new_pos = np.empty((atoms, 3), dtype=pos.dtype)
    new_edge = np.empty((2, edges), dtype=edge.dtype)
    new_bond = np.empty((edges, bond.shape[1]), dtype=bond.dtype)
    new_xptr = xptr + np.r_[0, counts.cumsum()]
    new_eptr = eptr + 2 * np.r_[0, counts.cumsum()]
    for row in range(molecules):
        x0, x1, e0, e1 = int(xptr[row]), int(xptr[row + 1]), int(eptr[row]), int(eptr[row + 1])
        n0, m0, heavy, directed, k = int(new_xptr[row]), int(new_eptr[row]), x1 - x0, e1 - e0, int(counts[row])
        new_x[n0:n0 + heavy], new_pos[n0:n0 + heavy] = x[x0:x1], pos[x0:x1]
        new_edge[:, m0:m0 + directed], new_bond[m0:m0 + directed] = edge[:, e0:e1], bond[e0:e1]
        if not k:
            continue
        first = int(pointer[offset + row])
        parents = parent[first:first + k].astype(np.int64)
        new_x[n0 + heavy:n0 + heavy + k] = H_FEATURES
        new_pos[n0 + heavy:n0 + heavy + k] = position[first:first + k]
        for h, p in enumerate(parents):
            new_x[n0 + p, 2] = min(11, int(new_x[n0 + p, 2]) + 1)
            new_x[n0 + p, 4] = max(0, int(new_x[n0 + p, 4]) - 1)
            at = m0 + directed + 2 * h
            new_edge[:, at], new_edge[:, at + 1] = (p, heavy + h), (heavy + h, p)
            new_bond[at:at + 2] = H_BOND
    cohort.x, cohort.pos, cohort.edge, cohort.bond = new_x, new_pos, new_edge, new_bond
    cohort.xptr, cohort.eptr = new_xptr, new_eptr
    print(f"POLAR_H {cohort.role}: rows {offset}+{molecules}, atoms {int(xptr[-1])} -> {atoms} "
          f"({time.monotonic() - started:.0f} s)", flush=True)


def patch(polar_overlay):
    """Both patches act on names the owner trainers look up at call time."""
    models.bare_backbone = seeded_backbone
    if polar_overlay is None:
        return
    overlay = torch.load(polar_overlay, map_location="cpu", weights_only=False)
    if overlay["format"] != "molgap-polar-h-overlay-v1" or overlay["rows"] != 550000:
        raise ValueError(f"Unexpected polar-H overlay: {polar_overlay}")
    load = sidecar.Cohort.__init__

    def load_with_polar_h(self, *args, **kwargs):
        load(self, *args, **kwargs)
        add_polar_h(self, overlay)

    sidecar.Cohort.__init__ = load_with_polar_h


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m2", "m1", "c1"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-seed", type=int, default=INIT_SEED, help="backbone init seed of M2 and M1")
    parser.add_argument("--polar-h", type=Path, help="overlay file; omit for the heavy-atom control")
    parser.add_argument("--m1", type=Path, help="stage c1: the lane's own front")
    parser.add_argument("--m2", type=Path, help="stage c1: the lane's own pretrained back init")
    args, rest = parser.parse_known_args(argv)
    globals()["INIT_SEED"] = args.init_seed
    patch(args.polar_h)
    if args.stage == "m2":
        import stage2_train
        return stage2_train.main(["--arm", "M2_sigma015", "--out", args.out, *rest])
    if args.stage == "m1":
        import stage1_train
        return stage1_train.main(["--arm", "M1_molmean", "--passes", str(M1_PASSES), "--out", args.out, *rest])
    import exrbf_train
    checkpoints = {}
    for role, path in (("m1", args.m1), ("m2", args.m2)):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if role == "m1" and saved["passes"] != M1_PASSES:
            raise ValueError(f"Front has {saved['passes']} passes, expected {M1_PASSES}")
        checkpoints[role] = str(path)
        exrbf_train.rt.CHECKPOINTS[role] = (str(path), exrbf_train.sha256_file(path))  # pins this lane's own file
    return exrbf_train.main(["--arm", "C1_exrbf_frozen", "--m1", checkpoints["m1"], "--m2", checkpoints["m2"],
                             "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
