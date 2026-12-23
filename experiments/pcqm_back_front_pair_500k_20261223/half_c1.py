"""Arm 2: the unchanged C1 finetune (exrbf_train C1_exrbf_frozen) with the half-size front in place of M1.

Front: DistanceNet('half'), 8 layers x 216 channels, 3.00M parameters, 64 bins (pcqm_stage1_ceiling_push_20261211).
Back: the stored seed-42 M2_sigma015 (sha 00165a4e...), seed 42, batch 256, 20 passes. Only the front differs.

  half_c1.py --front HALF.pt --m2 M2.pt --out DIR [--ready-file F] <exrbf_train data flags>
Writes <out>/C1_exrbf_frozen/. Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
CEIL = HERE.with_name("pcqm_stage1_ceiling_push_20261211")
HALF_SHA = "198a7d5a2c8325b75c80d382507a2b1d4d772c833340d7f0e01ffc3b682026ea"


def patch(front_path):
    """Load the chain owners and swap only the 'm1' role; returns exrbf_train."""
    spec = importlib.util.spec_from_file_location("polar_chain", POLAR)
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)  # puts the owner directories on sys.path; imports engine before torch
    chain.INIT_SEED = 42
    chain.patch(None)  # seed-42 bare backbone; M2 weights are loaded over it
    sys.path.insert(0, str(CEIL))
    import arms
    import exrbf_train as ex

    accepted = ex.rt.accepted_model

    def load_model(role, path):
        if role != "m1":
            return accepted(role, path)
        if ex.sha256_file(path) != HALF_SHA:
            raise ValueError(f"Not the stored half front: {path}")
        return arms.load_model("half", path).core.eval().requires_grad_(False)

    ex.rt.accepted_model = load_model
    return ex


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--m2", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ready-file", type=Path)
    args, rest = parser.parse_known_args(argv)
    ex = patch(args.front)
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    return ex.main(["--arm", "C1_exrbf_frozen", "--m1", str(args.front), "--m2", str(args.m2), "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
