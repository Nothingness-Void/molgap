"""Local pre-push checks (RTX 5060, triton interpreter); submit the GPU part through local_sched.

  smoke.py hashes           CPU: the four stored files are those behind the stored polar C1s (file and weight hashes)
  smoke.py c1 --out DIR     GPU, small: C1 of seed 43 on 2048 / 512 rows at batch 64, 2 passes: a/ uninterrupted,
                            b/ pause + resume + finalize. Through fast_run.py --compile with the backend swapped to
                            aot_eager (this machine has no C++ compiler), so inductor code generation is not checked.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = Path("D:/molgap-artifacts")
OVERLAY = ARTIFACTS / "polar-h-replicate-20261216/dataset/polar_h_550k.pt"
M1 = ARTIFACTS / "c1-polar-lambda-20261223/m1_dataset"
M2 = ARTIFACTS / "stack-polar-half-20261223/m2_dataset"
FAST_RUN = HERE.with_name("pcqm_fast_backbone_500k_20261223") / "fast_run.py"
ROWS = dict(train=2048, development=512)
sys.dont_write_bytecode = True


def scorer():
    spec = importlib.util.spec_from_file_location("score_c1_polar_lambda", HERE / "score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hashes():
    sys.path[:0] = [str(ROOT / "src"), str(HERE)]
    import torch

    from molgap.v4_runtime import state_dict_sha256

    score = scorer()
    stack = score.stack
    for seed in (43, 44):
        task = stack.read(stack.replicate_lane(seed, "polar")[2] / "gate3_cloud.json")["task"]
        for role, folder, want in (("m1", M1, task["m1_sha256"]), ("m2", M2, task["m2_init_sha256"])):
            path = folder / f"{role}_polar_s{seed}.pt"
            arm = json.loads((HERE / f"polar_s{seed}/arm.json").read_text(encoding="utf-8"))
            assert any(path.name in a for a in arm["args"]), path.name
            found = state_dict_sha256(torch.load(path, map_location="cpu", weights_only=False)["model"])
            print(f"CHECK_HASH s{seed} {role} weight={found[:12]} stored={want[:12]}")
            assert found == want


def child(out, rest):
    """Runs inside fast_run's process: shorten the cohorts, batch and schedule, then the real runner."""
    sys.path.insert(0, str(HERE))
    import c1_polar_lambda as runner

    ex = runner.exrbf_train  # rows= only shortens num_rows, so the full-cohort H counts are asserted here too
    cohort_class, config = ex.Cohort, ex.train_config

    def short(fixed, shards, role):
        cohort = cohort_class(fixed, shards, role, rows=ROWS[role])
        if role == "development":
            cohort.labels = cohort.labels[: ROWS[role]]  # main() reads the truth from the whole array
        return cohort

    ex.Cohort, ex.train_config = short, lambda: dict(config(), passes=2, batch_size=64)
    return runner.main(["--seed", "43", "--polar-h", str(OVERLAY), "--m1", str(M1 / "m1_polar_s43.pt"),
                        "--m2", str(M2 / "m2_polar_s43.pt"), *rest])


def traced(argv):
    """fast_run.py --compile with `inductor` replaced by `aot_eager`; it re-enters this file as `child`."""
    sys.path.insert(0, str(FAST_RUN.parent))
    import fast_run

    enable = fast_run.fast_backbone.enable
    fast_run.fast_backbone.enable = lambda backend=None, fp16=False: enable(backend and "aot_eager", fp16)
    return fast_run.main(["--compile", "--", __file__, "child", *argv])


def c1(out):
    def command(name, *extra):
        return [sys.executable, "-B", "-u", __file__, "traced", "--out", str(out / name), *extra]

    codes = [subprocess.call(command("a")), subprocess.call(command("b", "--wall-seconds", "1")),
             subprocess.call(command("b"))]
    logs = {n: [json.loads(x) for x in (out / n / "C1_exrbf_frozen/train_log.jsonl").read_text("utf-8").splitlines()]
            for n in ("a", "b")}
    for name, log in logs.items():
        for r in log:
            print(f"CHECK_C1 {name} " + json.dumps({k: round(r[k], 5) for k in (
                "epoch", "train_gap_l1", "train_denoise_ce", "dev_k1_mae_meV", "pass_seconds", "vram_peak_gb")}))
    record = json.loads((out / "b/C1_exrbf_frozen/gate3_cloud.json").read_text(encoding="utf-8"))
    stored = scorer().stack
    task = stored.read(stored.replicate_lane(43, "polar")[2] / "gate3_cloud.json")["task"]
    found = dict(codes=codes, passes=[len(v) for v in logs.values()], lambda_denoise=record["lambda_denoise"],
                 fast_backbone=record["fast_backbone"],
                 init_match=all(record["task"][k] == task[k] for k in ("m1_sha256", "m2_init_sha256", "source", "data")))
    print("CHECK_C1 " + json.dumps(found))
    assert found == dict(codes=[0, 2, 0], passes=[2, 2], lambda_denoise=0.1, fast_backbone="compile", init_match=True)
    assert max(abs(x["train_gap_l1"] - y["train_gap_l1"]) for x, y in zip(*logs.values())) < 0.02


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("what", choices=("hashes", "c1", "traced", "child"))
    parser.add_argument("--out", type=Path)
    args, rest = parser.parse_known_args(argv)
    if args.what == "hashes":
        hashes()
    elif args.what == "c1":
        c1(args.out)
    elif args.what == "traced":
        return traced(["--out", str(args.out), *rest])
    else:
        return child(args.out, ["--out", str(args.out), *rest])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
