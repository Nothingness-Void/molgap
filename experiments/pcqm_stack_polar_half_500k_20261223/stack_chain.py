"""Explicit polar-H nodes on top of the compiled half front and the compiled FP32 C1, run by the owner scripts.

  stack_chain.py --stage front --seed S --polar-h OVERLAY [train.py data flags] --out DIR            -> DIR/half/
  fast_run.py --compile -- stack_chain.py --stage c1 --seed S --polar-h OVERLAY --front DIR/half/final_ema.pt
              --m2 M2.pt [exrbf_train data flags] --out DIR                                          -> DIR/C1_exrbf_frozen/
front = front_half.py (arm `half`, compiled) for 35 passes; c1 = c1_behind_front.py / half_c1.py, 20 passes, seed 42.
M2 is not trained: the stored polar-H M2 of the same seed is pinned by file hash. Exit: 0 done, 2 paused.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.with_name(name)) for name in (
    "pcqm_fast_half_front_500k_20261223", "pcqm_fast_backbone_500k_20261223", "pcqm_tgt_stage3_exrbf_500k_20261206",
    "pcqm_stage1_ceiling_push_20261211", "pcqm_polar_h_replicate_500k_20261216")]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import torch  # noqa: E402

import engine  # noqa: E402
import polar_chain  # noqa: E402  # only add_polar_h is used; its bare_backbone patch is not applied here
import sidecar  # noqa: E402

OVERLAY_SHA = "85accf49662d9a85952a18ad9bafb360c3668941b52cdd41b60af9ac774301b3"
H_ADDED = dict(train=653965, development=77326)  # overlay polar_ptr over rows [0, 500000) and [500000, 550000)
M2_SHA = {43: "c819cdbf6e6cad1d789c2ef8b17a2a9404fec9d8efe06579314529818ef811f5",  # polar-H replicate, lane polar
          44: "ae258a71779467900ccc53013adc030ffae29941075cf36a5371afd33ca7c452"}  # polar-H replicate, lane polar44
FRONT_PASSES = 35


def add_hydrogens(path):
    """Patch Cohort loading once so train and development both get the H nodes; training refuses to start without both."""
    if sidecar.sha256_file(path) != OVERLAY_SHA:
        raise ValueError(f"Not the registered polar-H overlay: {path}")
    overlay = torch.load(path, map_location="cpu", weights_only=False)
    load, run, applied = sidecar.Cohort.__init__, engine.Engine.run, []

    def load_with_h(self, *args, **kwargs):
        load(self, *args, **kwargs)
        atoms = int(self.xptr[-1])
        polar_chain.add_polar_h(self, overlay)
        added = int(self.xptr[-1]) - atoms
        if added != H_ADDED[self.role] or self.role in applied:
            raise RuntimeError(f"Polar-H nodes of {self.role}: added {added}, expected {H_ADDED[self.role]} once")
        applied.append(self.role)
        print(f"POLAR_H_CHECK {self.role} added={added} expected={H_ADDED[self.role]}", flush=True)

    def run_with_h(self, *args, **kwargs):
        if sorted(applied) != ["development", "train"]:
            raise RuntimeError(f"Polar-H nodes were not added to both cohorts: {applied}")
        return run(self, *args, **kwargs)

    sidecar.Cohort.__init__, engine.Engine.run = load_with_h, run_with_h


def front(args, rest):
    load = engine.load_config
    engine.load_config = lambda stage: dict(load(stage), polar_h=OVERLAY_SHA)  # before setup: it wraps this and train binds it
    import front_half

    train = front_half.setup(args.seed)
    from molgap.v4_runtime import state_dict_sha256

    build = train.Task.__init__

    def logged(task, *a, **k):
        build(task, *a, **k)
        digest = state_dict_sha256(task.model.core.backbone.state_dict())
        print(f"FRONT_INIT seed={args.seed} backbone_sha={digest}", flush=True)

    train.Task.__init__ = logged
    add_hydrogens(args.polar_h)
    ready = ["--ready-file", str(args.ready_file)] if args.ready_file else []
    code = train.main(["--arm", "half", "--seed", str(args.seed), "--passes", str(FRONT_PASSES), *ready, *rest])
    print(f"COMPILE unique_graphs={front_half.fast_backbone.compile_count()}", flush=True)
    return code


def c1(args, rest):
    import c1_behind_front
    import exrbf_train
    import fast_backbone

    identity = torch.load(args.front, map_location="cpu", weights_only=False)["identity"]
    if identity.get("polar_h") != OVERLAY_SHA:
        raise ValueError("The front was not trained with the polar-H nodes")
    if exrbf_train.train_config().get("fast_backbone") != "compile":
        raise ValueError("Run stage c1 through fast_run.py --compile")
    add_hydrogens(args.polar_h)
    if args.ready_file:  # written once the cohorts are built, so the other lane's data build waits for it
        run = engine.Engine.run

        def ready_then_run(self, *a, **k):
            args.ready_file.write_text("ready", encoding="utf-8")
            return run(self, *a, **k)

        engine.Engine.run = ready_then_run
    rt.CHECKPOINTS["m2"] = (str(args.m2), M2_SHA[args.seed])  # accepted_model("m2") checks this file hash
    config = exrbf_train.train_config
    exrbf_train.train_config = lambda: dict(config(), polar_h=OVERLAY_SHA)
    code = c1_behind_front.main(["--front", str(args.front), "--front-seed", str(args.seed), "--m2", str(args.m2), *rest],
                                passes=FRONT_PASSES)
    print(f"COMPILE unique_graphs={fast_backbone.compile_count()}", flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--stage", choices=("front", "c1"), required=True)
    parser.add_argument("--seed", type=int, choices=sorted(M2_SHA), required=True)
    parser.add_argument("--polar-h", type=Path, required=True, help="molgap-polar-h-overlay-v1 file")
    parser.add_argument("--front", type=Path, help="stage c1: this lane's finished front, final_ema.pt")
    parser.add_argument("--m2", type=Path, help="stage c1: the stored polar-H M2 of the same seed")
    parser.add_argument("--ready-file", type=Path)
    args, rest = parser.parse_known_args(argv)
    if args.stage == "c1" and not (args.front and args.m2):
        parser.error("stage c1 needs --front and --m2")
    return {"front": front, "c1": c1}[args.stage](args, rest)


if __name__ == "__main__":
    raise SystemExit(main())
