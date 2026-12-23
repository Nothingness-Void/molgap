"""Local pre-push checks (RTX 5060, triton interpreter). Reads the train prefix and dev rows only; submit through local_sched.

  smoke_stack.py all --out DIR    init, front, c1, eager in that order, each in its own process
  smoke_stack.py back --out DIR   c1 and eager only, behind an existing b/ front
  smoke_stack.py init             CPU: front backbone initial weights differ between seeds 42, 43, 44
  smoke_stack.py front --out DIR  compiled front with H, 3 passes on 2048 / 512 rows: a/ uninterrupted, b/ pause + resume
  smoke_stack.py c1 --out DIR     C1 with H behind b/'s front, 2 passes: a/ uninterrupted, b/ pause + resume, finalize.
                                  Goes through fast_run.py --compile, but with the backend swapped to aot_eager (graph
                                  capture, no code generation): this machine has no C++ compiler, which inductor needs
                                  for the C1 graph. Inductor code generation of C1 is not checked locally.
  smoke_stack.py eager --out DIR  b/'s compiled C1 dev predictions against eager inference of the same weights
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OVERLAY = "D:/molgap-artifacts/polar-h-replicate-20261216/dataset/polar_h_550k.pt"
M2 = "D:/molgap-artifacts/stack-polar-half-20261223/m2_dataset/m2_polar_s43.pt"
FAST_RUN = HERE.with_name("pcqm_fast_backbone_500k_20261223") / "fast_run.py"
ROWS = dict(train=4096, development=512)
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))


def init():
    import stack_chain  # noqa: F401  (puts the owner folders on the path)
    import front_half as fh
    from molgap.v4_runtime import state_dict_sha256

    original, digests = fh.arms.BondLocalGPTrans, {}
    for seed in (42, 43, 44):
        fh.arms.BondLocalGPTrans = original
        fh.seed_backbone(seed)
        fh.torch.manual_seed(seed)
        digests[seed] = state_dict_sha256(fh.arms.DistanceNet("half").core.backbone.state_dict())
    print("CHECK_INIT " + json.dumps(digests))
    assert len(set(digests.values())) == 3


def records(folder):
    return [json.loads(line) for line in (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def front(out):
    command = [sys.executable, "-B", "-u", str(HERE / "stack_chain.py"), "--stage", "front", "--seed", "43",
               "--polar-h", OVERLAY, "--rows", "2048", "--dev-rows", "512", "--passes", "3", "--out"]
    codes = [subprocess.call([*command, str(out / "a")]),
             subprocess.call([*command, str(out / "b"), "--wall-seconds", "1"]),
             subprocess.call([*command, str(out / "b")])]
    a, b = records(out / "a" / "half"), records(out / "b" / "half")
    for name, log in (("a", a), ("b", b)):
        for r in log:
            print(f"CHECK_FRONT {name} " + json.dumps({k: round(r[k], 5) for k in (
                "epoch", "train_ce_molmean", "dev_mode_mae", "pass_seconds", "vram_peak_gb")}))
    print(f"CHECK_FRONT exit_codes={codes}")
    assert codes == [0, 2, 0] and len(a) == len(b) == 3
    assert max(abs(x["train_ce_molmean"] - y["train_ce_molmean"]) for x, y in zip(a, b)) < 0.02


def c1(out, rest):
    """Runs inside fast_run's process: shorten the cohorts and the schedule, then the real stage c1."""
    import stack_chain
    import exrbf_train as ex

    cohort_class, config = ex.Cohort, ex.train_config

    def short(fixed, shards, role):
        cohort = cohort_class(fixed, shards, role, rows=ROWS[role])
        if role == "development":
            cohort.labels = cohort.labels[: ROWS[role]]  # main() reads the truth from the whole array
        return cohort

    ex.Cohort, ex.train_config = short, lambda: dict(config(), passes=2)
    stack_chain.FRONT_PASSES = 3
    return stack_chain.main(["--stage", "c1", "--seed", "43", "--polar-h", OVERLAY,
                             "--front", str(out / "b" / "half" / "final_ema.pt"), "--m2", M2, *rest])


def traced(argv):
    """fast_run.py --compile with `inductor` replaced by `aot_eager`."""
    sys.path.insert(0, str(FAST_RUN.parent))
    import fast_run

    enable = fast_run.fast_backbone.enable
    fast_run.fast_backbone.enable = lambda backend=None, fp16=False: enable(backend and "aot_eager", fp16)
    code = fast_run.main(["--compile", "--", __file__, *argv])
    print(f"CHECK_C1 traced_graphs={fast_run.fast_backbone.compile_count()}", flush=True)
    return code


def run_c1(out):
    command = lambda name, *extra: [sys.executable, "-B", "-u", __file__, "traced", "--out", str(out),
                                    "--c1-out", str(out / name), *extra]
    codes = [subprocess.call(command("c1a")), subprocess.call(command("c1b", "--wall-seconds", "1")),
             subprocess.call(command("c1b"))]
    a, b = records(out / "c1a" / "C1_exrbf_frozen"), records(out / "c1b" / "C1_exrbf_frozen")
    for name, log in (("a", a), ("b", b)):
        for r in log:
            print(f"CHECK_C1 {name} " + json.dumps({k: round(r[k], 5) for k in (
                "epoch", "train_gap_l1", "train_denoise_ce", "dev_k1_mae_meV", "pass_seconds", "vram_peak_gb")}))
    done = (out / "c1b" / "C1_exrbf_frozen" / "dev_predictions.npz").is_file()
    print(f"CHECK_C1 exit_codes={codes} finalize={done}")
    assert codes == [0, 2, 0] and len(a) == len(b) == 2 and done
    assert max(abs(x["train_gap_l1"] - y["train_gap_l1"]) for x, y in zip(a, b)) < 0.02


def eager(out):
    import numpy as np

    import score

    score.setup()
    import arms
    import runtime as rt
    import sidecar
    import stack_chain

    stack_chain.add_hydrogens(Path(OVERLAY))
    args = argparse.Namespace(**{k: Path(v) for k, v in stack_chain.engine.LOCAL.items()})
    cohort = sidecar.Cohort(args.fixed, rt.load_shards(args), "development", rows=ROWS["development"])
    folder = out / "c1b" / "C1_exrbf_frozen"
    pred = score.predict(arms.load_model("half", out / "b" / "half" / "final_ema.pt").core, folder / "final_ema.pt",
                         Path(M2), tuple(score.read(folder / "gate3_cloud.json")["task"]["norm"]),
                         list(rt.Batches(cohort, 256)))
    stored = np.load(folder / "dev_predictions.npz")["k1_single"]
    gap = float(np.abs(pred[: len(stored)] - stored).max())
    print(f"CHECK_EAGER max |eager - compiled| = {gap:.2e} eV over {len(stored)} dev molecules")
    assert gap < 1e-3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("what", choices=("all", "back", "init", "front", "c1", "traced", "eager"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--c1-out", type=Path)
    args, rest = parser.parse_known_args(argv)
    if args.what == "traced":
        return traced(["c1", "--out", str(args.out), "--c1-out", str(args.c1_out), *rest])
    if args.what == "c1" and args.c1_out:
        return c1(args.out, ["--out", str(args.c1_out), *rest])
    if args.what in ("all", "back"):
        for what in (("init", "front") if args.what == "all" else ()) + ("run-c1", "eager"):
            if what == "run-c1":
                run_c1(args.out)
                continue
            subprocess.check_call([sys.executable, "-B", "-u", __file__, what, "--out", str(args.out)])
        print("CHECK_ALL OK")
        return 0
    {"init": init, "front": lambda: front(args.out), "c1": lambda: run_c1(args.out),
     "eager": lambda: eager(args.out)}[args.what]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
