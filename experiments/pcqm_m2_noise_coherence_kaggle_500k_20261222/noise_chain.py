"""One stage of one lane of the M2 noise-coherence test, run by the owner trainers (no shared file is edited).

  --stage m2   stage2_train.py (50 passes) with a chosen pretraining noise, backbone init --init-seed, arm dir M2_<name>
  --stage c1   back_passes.py: the C1 back end (20 passes, batch-order seed --c1-seed) on the frozen M1 and this lane's M2

Noise flags (stage m2 only; none given = the member recipe, same checkpoint identity as before):
  --noise-type smooth --noise-nu NU --noise-sigma SIGMA     TGT Eq. 7 smoothing with length NU (Angstrom)
  --noise-type torsion --noise-tau-deg TAU                  random torsions of every rotatable bond, N(0, TAU^2)
Every other flag goes to the trainers unchanged. Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"
C1_PASSES = 20


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_noise(chain, args):
    """Route the noise flags into the owner's Stage 2 task. Names are looked up by stage2_train at call time."""
    import torch
    import stage2_train
    coherent = owner(HERE / "coherent_noise.py", "coherent_noise")
    given = {k: v for k, v in dict(noise_type=args.noise_type, noise_nu=args.noise_nu, noise_sigma=args.noise_sigma,
                                   noise_tau_deg=args.noise_tau_deg).items() if v is not None}
    if args.noise_type is None and len(given):
        raise ValueError("Noise parameters need --noise-type")
    if args.noise_type == "smooth" and None in (args.noise_nu, args.noise_sigma):
        raise ValueError("--noise-type smooth needs --noise-nu and --noise-sigma")
    if args.noise_type == "torsion" and args.noise_tau_deg is None:
        raise ValueError("--noise-type torsion needs --noise-tau-deg")
    name = "M2_sigma015" if args.noise_type is None else "M2_tors" if args.noise_type == "torsion" else f"M2_nu{args.noise_nu:g}"
    if args.noise_type:
        stage2_train.ARMS[name] = args.noise_sigma if args.noise_type == "smooth" else 0.0
    load_config = stage2_train.load_config
    stage2_train.load_config = lambda stage: {**load_config(stage), **{k: v for k, v in given.items() if k != "noise_sigma"}}
    base = stage2_train.Stage2Task

    class CoherentTask(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            print("M2_INIT " + json.dumps(dict(init_seed=chain.INIT_SEED, weight_sha256=stage2_train.weight_hash(self.model),
                                               noise=self.cfg.get("noise_type", "member recipe"))), flush=True)

        def identity(self):
            out = super().identity()
            if "noise_type" in self.cfg:  # a changed noise or noise code changes the resume identity
                out["noise_code_sha256"] = coherent.SOURCE_SHA256
            return out

        def distances(self, batch, step):
            if self.sampler is not None or "noise_type" not in self.cfg:
                return super().distances(batch, step)  # member recipe: the owner's code path itself
            self.generator.manual_seed(self.cfg["seed"] * 1_000_003 + step)
            dense, mask = coherent.dense_positions(batch), batch.execution_layout["mask"]
            with torch.autocast("cuda", enabled=False):
                noisy = coherent.noisy_distances_for(self.cfg, batch, dense, mask, self.generator)
            return noisy * batch.valid_mol[:, None, None]

    stage2_train.Stage2Task = CoherentTask
    record = dict(arm=name, **given)
    print("NOISE_RECIPE " + json.dumps(record), flush=True)
    return name, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m2", "c1"), required=True)
    parser.add_argument("--init-seed", type=int, default=42, help="stage m2: backbone init seed")
    parser.add_argument("--c1-seed", type=int, default=42, help="stage c1: batch-order seed")
    parser.add_argument("--noise-type", choices=("smooth", "torsion"), default=None)
    parser.add_argument("--noise-nu", type=float, default=None)
    parser.add_argument("--noise-sigma", type=float, default=None)
    parser.add_argument("--noise-tau-deg", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")  # puts the owner directories on sys.path, imports engine first
    chain.INIT_SEED = args.init_seed if args.stage == "m2" else 42
    chain.patch(None)  # models.bare_backbone() builds the backbone from chain.INIT_SEED; U6 needs a recipe even for C1
    if args.stage == "m2":
        name, record = patch_noise(chain, args)
        import stage2_train
        code = stage2_train.main(["--arm", name, "--out", str(args.out), *rest])
        if code == 0:
            (args.out / name / "noise_recipe.json").write_text(json.dumps(dict(record, init_seed=args.init_seed)), encoding="utf-8")
        return code
    return owner(BACK, "back_passes").main(["--passes", str(C1_PASSES), "--seed", str(args.c1_seed),
                                           "--out", str(args.out), *rest])


if __name__ == "__main__":
    sys.exit(main())
