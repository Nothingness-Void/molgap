"""One stage of one lane of the triangle-front test, run by the owner trainers (stage1_train.py, exrbf_train.py).

  --stage front   stage1_train.py arm M1_molmean, 35 passes, F_tri front (tri_model.py)  -> <out>/M1_molmean/
  --stage c1      back_passes.py: exrbf_train.py arm C1_exrbf_frozen, 20 passes, frozen F_tri front (--m1) and the accepted
                  M2_sigma015 (--m2)                                                     -> <out>/C1_exrbf_frozen/

--init-seed S sets the backbone init seed of the front (and of its triangle modules); stage c1 checks that the front carries the same S. The batch order and the
dropout stream stay on train_config.json seed 42, as in the polar-H replicate and the independent-M2 runs. Only the front
changes against the control chain: same data, loss, 64 bins, schedule shape and C1 recipe.
--smoke-rows N cuts the train and dev cohorts to their first N molecules (local checks only). Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"
FRONT_PASSES, C1_PASSES = 35, 20


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # imports engine first, then torch
    return module


def smoke_cohorts(rows):
    import sidecar

    load = sidecar.Cohort.__init__

    def cut(self, *args, rows=None, **kwargs):
        load(self, *args, rows=rows or smoke_rows, **kwargs)
        self.labels = self.labels[:self.num_rows]  # the owner trainers score against cohort.labels

    smoke_rows = rows
    sidecar.Cohort.__init__ = cut


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("front", "c1"), required=True)
    parser.add_argument("--init-seed", type=int, default=42)
    parser.add_argument("--passes", type=int, help="smoke only; default 35 (front) or 20 (c1)")
    parser.add_argument("--smoke-rows", type=int)
    parser.add_argument("--m1", type=Path, help="stage c1: the lane's own F_tri front")
    parser.add_argument("--m2", type=Path, help="stage c1: the accepted M2_sigma015 back init")
    parser.add_argument("--out", required=True)
    args, rest = parser.parse_known_args(argv)

    chain = owner(POLAR, "polar_chain")
    chain.INIT_SEED = args.init_seed  # c1 too: M1 and M2 are strict-loaded over this init, so no tensor depends on it
    chain.patch(None)  # models.bare_backbone() needs a recipe since U6
    import tri_model

    tri_model.TRI_SEED = args.init_seed
    tri_model.install()
    if args.smoke_rows:
        smoke_cohorts(args.smoke_rows)

    if args.stage == "front":
        import stage1_train

        task_identity = stage1_train.Stage1Task.identity
        stage1_train.Stage1Task.identity = lambda self: dict(task_identity(self), tri=tri_model.CONFIG,
                                                             init_seed=args.init_seed)
        passes = args.passes or FRONT_PASSES
        return stage1_train.main(["--arm", "M1_molmean", "--passes", str(passes), "--out", args.out, *rest])

    import torch

    front = torch.load(args.m1, map_location="cpu", weights_only=False)
    if args.passes is None and front["passes"] != FRONT_PASSES:
        raise ValueError(f"Front has {front['passes']} passes, expected {FRONT_PASSES}")
    if front["identity"]["task"].get("tri") != tri_model.CONFIG:
        raise ValueError("Front checkpoint is not an F_tri front")
    if front["identity"]["task"].get("init_seed") != args.init_seed:
        raise ValueError(f"Front init seed {front['identity']['task'].get('init_seed')} differs from --init-seed {args.init_seed}")
    return owner(BACK, "back_passes").main(["--passes", str(args.passes or C1_PASSES), "--seed", "42",
                                            "--m1", str(args.m1), "--m2", str(args.m2), "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
