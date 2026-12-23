"""C1 back end with TGT source dropout instead of attention-element dropout, on the stored 35-pass front (seed 42).

Same owner trainer and inputs as the control (front-short35 C1); only the attention dropout differs, training mode only.
  train_arm.py --out DIR                              local RTX 5060 through local_sched.py
"""
import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = ROOT / "experiments/pcqm_front_short35_500k_20261215/train_short35_chain.py"
CONTROL = Path("D:/molgap-artifacts/front-short35-20261215")
RATE = 0.3  # TGT source dropout
USES = [0]


def source_dropout(module, args):
    """Drop whole source (key) columns, never column 0 (virtual node); element attention dropout is switched off."""
    from molgap.gptrans import GraphPropagationAttention

    if not (isinstance(module, GraphPropagationAttention) and module.training and getattr(module, "back_end", False)):
        return None
    node, pair, mask = args
    module.attention_dropout.p = 0.0
    drop = torch.rand((node.shape[0], 1, 1, node.shape[1]), device=node.device) < RATE
    drop[..., 0] = False
    USES[0] += 1
    return node, pair, mask | drop


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import importlib.util

    spec = importlib.util.spec_from_file_location("short35", OWNER)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    owner.paths()
    import exrbf_train
    import runtime as rt

    import importlib.util
    _spec = importlib.util.spec_from_file_location("polar_chain", ROOT / "experiments/pcqm_polar_h_replicate_500k_20261216/polar_chain.py")
    _chain = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_chain)
    _chain.patch(None)  # the bare backbone builder needs the seed-42 patch every recent run uses
    torch.nn.modules.module.register_module_forward_pre_hook(source_dropout)
    build = exrbf_train.ExpectedTask.__init__

    def mark_back_end(task, *a, **k):
        build(task, *a, **k)
        for module in task.model.modules():
            module.back_end = True
        front = sum(getattr(x, "back_end", False) for x in task.m1.modules())
        print(f"SOURCE_DROPOUT back-end only; front modules marked: {front}", flush=True)
        if front:
            raise RuntimeError("the front shares modules with the back end")

    exrbf_train.ExpectedTask.__init__ = mark_back_end
    m1 = owner.front_checkpoint(CONTROL)
    rt.CHECKPOINTS["m1"] = (str(m1), rt.sha256_file(m1))
    code = exrbf_train.main(["--arm", owner.ARM, "--m1", str(m1), "--out", str(args.out)])
    print(f"SOURCE_DROPOUT calls {USES[0]} rate {RATE}", flush=True)
    if code == 0 and USES[0] == 0:
        raise RuntimeError("source dropout never ran")
    return code


if __name__ == "__main__":
    sys.exit(main())
