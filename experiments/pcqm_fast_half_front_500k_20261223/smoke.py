"""Local pre-push checks (RTX 5060). Reads train-prefix and dev rows only. Run `all` through platforms/local/local_sched.py.

  smoke.py init               CPU: seed 42 init is bit-identical to the stored recipe's, seed 43 changes the backbone
  smoke.py front --out DIR    triton interpreter: compiled front, 3 passes on 2048 / 512 rows, uninterrupted (a/) and
                              paused after pass 1 then resumed (b/), seed 43
  smoke.py eager --out DIR    b/'s final weights in the unpatched eager model against its compiled dev metrics
  smoke.py c1 --out DIR       eager C1 launcher behind b/'s front, 2 passes on 4096 / 512 rows, to finalize files
  smoke.py all --out DIR --triton-python EXE     the four in order, c1 and eager in this interpreter
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M2 = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt")
STORED_FRONT = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/local/half/half/final_ema.pt")
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))


def init():
    import front_half as fh

    torch, arms, original = fh.torch, fh.arms, fh.arms.BondLocalGPTrans

    def build(cfg_seed, init_seed=None):
        arms.BondLocalGPTrans = original
        if init_seed is not None:
            fh.seed_backbone(init_seed)
        torch.manual_seed(cfg_seed)  # train.main does this before the model is built
        state = arms.DistanceNet("half").state_dict()
        arms.BondLocalGPTrans = original
        return state

    differ = lambda a, b: [k for k in a if not torch.equal(a[k], b[k])]  # noqa: E731
    stored42, patched42, stored43, patched43 = build(42), build(42, 42), build(43), build(43, 43)
    backbone = [k for k in stored42 if ".backbone." in k]
    out = dict(tensors=len(stored42), backbone_tensors=len(backbone),
               seed42_patched_vs_stored=len(differ(stored42, patched42)),
               stored_recipe_seed43_backbone_changed=len([k for k in differ(stored42, stored43) if ".backbone." in k]),
               patched_seed43_backbone_changed=len([k for k in differ(stored42, patched43) if ".backbone." in k]),
               patched_seed43_head_changed=len([k for k in differ(stored42, patched43) if ".head." in k]))
    print("CHECK_INIT " + json.dumps(out))
    assert out["seed42_patched_vs_stored"] == 0 and out["stored_recipe_seed43_backbone_changed"] == 0
    assert out["patched_seed43_backbone_changed"] > len(backbone) // 2


def records(folder):
    return [json.loads(line) for line in (folder / "half" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def front(out):
    command = [sys.executable, "-B", str(HERE / "front_half.py"), "--seed", "43", "--rows", "2048", "--dev-rows", "512",
               "--passes", "3", "--out"]
    codes = [subprocess.call([*command, str(out / "a")]),
             subprocess.call([*command, str(out / "b"), "--wall-seconds", "1"]),
             subprocess.call([*command, str(out / "b")])]
    a, b = records(out / "a"), records(out / "b")
    keys = ("train_ce_molmean", "dev_ce_pair", "dev_mode_mae", "train_seconds", "eval_seconds", "pass_seconds")
    for name, log in (("a", a), ("b", b)):
        for r in log:
            print(f"CHECK_FRONT {name} " + json.dumps({k: round(r[k], 5) for k in ("epoch", *keys)}))
    print(f"CHECK_FRONT exit_codes={codes}")
    assert codes == [0, 2, 0] and len(a) == len(b) == 3 and all("dev_ce_pair" in r for r in a + b)
    assert max(abs(x["train_ce_molmean"] - y["train_ce_molmean"]) for x, y in zip(a, b)) < 0.02


def eager(out):
    import front_half as fh

    train, torch, engine = fh.setup(43, compiled=False), fh.torch, fh.engine
    args = argparse.Namespace(**{k: Path(v) for k, v in engine.LOCAL.items()}, rows=2048, dev_rows=512)
    _, dev, _ = engine.load_data(args)
    task = train.Task("half", dev.batches(256), None)
    saved = torch.load(out / "b" / "half" / "final_ema.pt", map_location="cpu", weights_only=False)
    task.model.load_state_dict(saved["model"], strict=True)
    task.engine = argparse.Namespace(cfg=dict(passes=3), completed=2)
    now, logged = task.evaluate(), records(out / "b")[-1]
    gap = {k: abs(now[k] - logged[k]) for k in ("dev_ce_pair", "dev_mode_mae")}
    print("CHECK_EAGER " + json.dumps(dict(eager=now, compiled={k: logged[k] for k in gap}, difference=gap)))
    assert gap["dev_ce_pair"] < 1e-4 and gap["dev_mode_mae"] < 1e-4


def c1(out):
    import c1_behind_front as cb

    half_c1 = cb.load_half_c1()
    patch = half_c1.patch

    def short_patch(path):
        ex = patch(path)
        load, config = ex.Cohort, ex.train_config
        rows = dict(train=4096, development=512)

        def short(fixed, shards, role):
            cohort = load(fixed, shards, role, rows=rows[role])
            if role == "development":
                cohort.labels = cohort.labels[: rows[role]]  # main() reads the truth from the whole array
            return cohort

        ex.Cohort, ex.train_config = short, lambda: dict(config(), passes=2)
        return ex

    half_c1.patch = short_patch
    try:
        cb.check_front(STORED_FRONT, 42)
    except ValueError as error:
        print(f"CHECK_C1 stored front rejected as intended: {str(error)[:60]}")
    else:
        raise AssertionError("a front without init_seed / fast_backbone was accepted")
    code = cb.main(["--front", str(out / "b" / "half" / "final_ema.pt"), "--front-seed", "43", "--m2", str(M2),
                    "--out", str(out / "c1")], passes=3)
    done = out / "c1" / "C1_exrbf_frozen"
    print(f"CHECK_C1 exit={code} finalize={(done / 'dev_predictions.npz').is_file()}")
    assert code == 0 and (done / "dev_predictions.npz").is_file() and (done / "completion.json").is_file()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("init", "front", "eager", "c1", "all"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--triton-python")
    args = parser.parse_args()
    os.environ.setdefault("TGT_RSS_LIMIT_GB", "9")
    os.environ.setdefault("TGT_VRAM_LIMIT_GB", "7.4")
    if args.what == "all":
        for what, python in (("init", sys.executable), ("front", args.triton_python), ("eager", sys.executable),
                             ("c1", sys.executable)):
            subprocess.check_call([python, "-B", "-u", __file__, what, "--out", str(args.out)])
        print("CHECK_ALL OK")
    else:
        {"init": init, "front": lambda: front(args.out), "eager": lambda: eager(args.out), "c1": lambda: c1(args.out)}[args.what]()
