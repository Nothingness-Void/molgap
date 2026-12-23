"""C1 finetune (20 passes, batch seed 42) with one back-end change set; everything else goes to back_passes unchanged.

  --lane structure   edge gates + degree scaler + distance centrality + RWSE16 (addons.py), all zero-initialised
  --lane recipe      back-end input dropout 0, and train batch members re-drawn every pass (still size-sorted)
Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch(lane):
    """Patch the accepted stage-3 owners; returns the exrbf_train module."""
    import numpy as np
    import runtime as rt
    import exrbf_train as ex

    build = ex.ExpectedTask.__init__
    identity = ex.ExpectedTask.identity
    ex.ExpectedTask.identity = lambda self: dict(identity(self), addons=lane)

    def build_with_lane(task, *a, **k):
        build(task, *a, **k)  # hashes the loaded M1 and M2 init before anything is added
        if lane == "structure":
            owner(HERE / "addons.py", "addons").attach_structure(task.model)
        else:
            task.model.backbone.input_dropout.p = 0.0
            assert all(x.backbone.input_dropout.p > 0 for x in (task.m1,)), "the front must keep its dropout"
        print(f"ADDONS lane={lane} back_parameters={sum(p.numel() for p in task.model.parameters())} "
              f"front_parameters={sum(p.numel() for p in task.m1.parameters())}", flush=True)

    ex.ExpectedTask.__init__ = build_with_lane

    if lane == "recipe":
        class Redrawn(rt.Batches):
            """Same size-sorted batches, but which equal-size molecules share a batch changes every pass."""

            def redraw(self, epoch):
                rows = np.random.default_rng(1_000_003 * 42 + epoch).permutation(self.cohort.num_rows)
                order = rows[np.argsort(self.cohort.sizes()[rows], kind="stable")]
                size = len(self.rows[0])
                self.rows = [order[start:start + size] for start in range(0, len(order), size)]
                print(f"REDRAW pass={epoch + 1} batches={len(self.rows)} first_row={int(self.rows[0][0])}", flush=True)

        run = ex.ExpectedEngine.run

        def run_redrawn(engine, batches, *a, **k):
            batches.__class__ = Redrawn
            seed_pass = engine.seed_pass

            def seed_and_redraw(epoch):
                seed_pass(epoch)
                batches.redraw(epoch)

            engine.seed_pass = seed_and_redraw
            return run(engine, batches, *a, **k)

        ex.ExpectedEngine.run = run_redrawn
    else:
        finalize = ex.finalize

        def finalize_and_report(engine):
            finalize(engine)
            print("ADDON_WEIGHTS " + json.dumps(owner(HERE / "addons.py", "addons_report").magnitudes(engine.task.model)),
                  flush=True)

        ex.finalize = finalize_and_report
    return ex


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lane", choices=("structure", "recipe"), required=True)
    parser.add_argument("--ready-file", type=Path)
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")  # owner directories on sys.path, seed-42 backbone builder
    chain.patch(None)
    patch(args.lane)
    if args.ready_file:
        args.ready_file.write_text("ready")
    return owner(BACK, "back_passes").main(["--passes", "20", "--seed", "42", *rest])


if __name__ == "__main__":
    sys.exit(main())
