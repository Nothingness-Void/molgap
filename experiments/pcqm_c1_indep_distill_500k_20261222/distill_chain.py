"""C1 finetune (20 passes, batch seed 42) with the train gap target blended toward the three-teacher mean.

  --teacher teacher_mean_train.npy --weight W     target = (1 - W) * label + W * teacher, train rows only
Labels used for normalization and for every dev score stay the true ones. Other flags go to back_passes unchanged.
Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--ready-file", type=Path)
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")  # owner directories on sys.path, seed-42 backbone builder
    chain.patch(None)
    import numpy as np
    import runtime as rt
    import sidecar

    teacher = np.load(args.teacher)
    digest = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    load = sidecar.Cohort.__init__

    def blended(self, fixed_root, shards, role, *a, **k):
        load(self, fixed_root, shards, role, *a, **k)
        self.true_labels = np.array(self.labels, copy=True)
        if role == "train":
            rows = len(self.labels)
            if len(teacher) != 500_000 or rows > len(teacher):
                raise ValueError("Teacher rows do not match the train rows")
            gap = float(np.abs(teacher[:rows] - self.true_labels).mean() * 1000)
            if not gap < 100:  # the teachers fit these rows at about 49 meV; a misaligned file would be near 1000
                raise ValueError(f"Teacher does not align with the labels: {gap} meV")
            self.labels = ((1 - args.weight) * self.true_labels + args.weight * teacher[:rows]).astype(self.true_labels.dtype)
            print("DISTILL " + json.dumps(dict(weight=args.weight, teacher_sha256=digest, teacher_vs_label_meV=gap, rows=rows)), flush=True)

    sidecar.Cohort.__init__ = blended
    normalization = rt.normalization
    rt.normalization = lambda train: normalization(argparse.Namespace(labels=train.true_labels))
    import exrbf_train as ex
    identity = ex.ExpectedTask.identity
    ex.ExpectedTask.identity = lambda self: dict(identity(self), distill=dict(weight=args.weight, teacher_sha256=digest))
    if args.ready_file:
        args.ready_file.write_text("ready")
    return owner(BACK, "back_passes").main(["--passes", "20", "--seed", "42", *rest])


if __name__ == "__main__":
    sys.exit(main())
