"""One stage of one lane of the M2 schedule test (owner trainers; no shared file is edited).

  --stage m2 [--warm-m1 m1_heavy.pt] [--passes N]   stage2_train.py, backbone init seed 44, arm M2_sigma015.
        --warm-m1 copies every weight the front M1 shares with M2 (backbone and head; only dist_in stays new).
  --stage c1                                         back_passes.py, C1 20 passes, batch-order seed 42.
Other flags go to the trainers unchanged. Exit: 0 done, 2 paused.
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
INIT_SEED = 44  # same as control member m2s44


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_warm(path):
    """Copy the front's weights into the fresh M2 before the engine builds its EMA; a resume then overwrites both."""
    import torch
    import stage2_train
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    base = stage2_train.Stage2Task

    class WarmTask(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if unexpected or not missing or any(not key.startswith("dist_in.") for key in missing):
                raise ValueError(f"Warm start key mismatch: missing {missing} unexpected {unexpected}")
            print("M2_WARM " + json.dumps(dict(source_sha256=digest, copied=len(state), new=missing)), flush=True)

        def identity(self):
            return dict(super().identity(), warm_m1_file_sha256=digest)

    stage2_train.Stage2Task = WarmTask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m2", "c1"), required=True)
    parser.add_argument("--warm-m1", type=Path, help="stage m2: front checkpoint to start from")
    parser.add_argument("--out", type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")
    chain.INIT_SEED = INIT_SEED if args.stage == "m2" else 42
    chain.patch(None)
    if args.stage == "m2":
        if args.warm_m1:
            patch_warm(args.warm_m1)
        import stage2_train
        return stage2_train.main(["--arm", "M2_sigma015", "--out", str(args.out), *rest])
    return owner(BACK, "back_passes").main(["--passes", "20", "--seed", "42", "--out", str(args.out), *rest])


if __name__ == "__main__":
    sys.exit(main())
