"""One arm: the C1 finetune (exrbf_train C1_exrbf_frozen, seed 42, 20 passes) with one zero-initialised back-end module.

Nothing in the parent trainer changes: the module is attached to M2 after the parent has hashed and converted it, and
before the optimizer, the EMA and the checkpoint are built.

  back_c1.py --module msgfilter|triangle --m1 M1.pt --m2 M2.pt --out DIR [--ready-file F] <exrbf_train data flags>
Writes <out>/C1_exrbf_frozen/. Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
ARMS = ("msgfilter", "triangle")


def patch(arm):
    """Load the chain owners and add one module to the trained back end; returns (exrbf_train, modules)."""
    spec = importlib.util.spec_from_file_location("polar_chain", POLAR)
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)  # puts the owner directories on sys.path; imports engine before torch
    chain.INIT_SEED = 42
    chain.patch(None)  # seed-42 bare backbone; M1 and M2 weights are loaded over it
    sys.path.insert(0, str(HERE))
    import exrbf_train as ex
    import modules

    init, identity = ex.ExpectedTask.__init__, ex.ExpectedTask.identity
    ex.plain_task_init = init  # check.py builds the unchanged back next to the changed one

    def with_module(self, *args, **kwargs):
        init(self, *args, **kwargs)
        modules.attach(self.model, arm)
        self.back_module = dict(
            arm=arm, blocks=list(modules.BLOCKS[arm]), init_seed=modules.INIT_SEED,
            parameters=self.model.back_modules.parameter_count(),
            source={name: hashlib.sha256(ex.normalized_source_bytes(HERE / name)).hexdigest()
                    for name in ("modules.py", "back_c1.py")})
        print(f"BACK_MODULE {self.back_module}", flush=True)

    ex.ExpectedTask.__init__ = with_module
    ex.ExpectedTask.identity = lambda self: dict(identity(self), **(
        dict(back_module=self.back_module) if hasattr(self, "back_module") else {}))  # absent on check.py's plain task
    return ex, modules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", choices=ARMS, required=True)
    parser.add_argument("--m1", required=True)
    parser.add_argument("--m2", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ready-file", type=Path)
    args, rest = parser.parse_known_args(argv)
    ex, _ = patch(args.module)
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    return ex.main(["--arm", "C1_exrbf_frozen", "--m1", args.m1, "--m2", args.m2, "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
