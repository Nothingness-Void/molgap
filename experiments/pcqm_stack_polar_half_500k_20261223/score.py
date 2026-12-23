"""Frozen scorer (protocol.md owns the rules). Rows: dev [501000,550000) and sel [600000,650000); no tail/official row.

  score.py --step check            GPU: re-predict sel with the stored polar-H seed-43 chain; must match its file
  score.py --step sel --retrieved DIR    GPU: pure-2D sel inference of both stack lanes (cached in WORK)
  score.py --step judge --retrieved DIR [--out result.json]    CPU: apply the rule. DIR = pair.py retrieve destination
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = Path("D:/molgap-artifacts")
REPLICATE = ARTIFACTS / "polar-h-replicate-20261216"
HALF = ARTIFACTS / "fast-half-front-20261223/retrieved/molgap-fast-half-front-500k"
WORK = ARTIFACTS / "stack-polar-half-20261223"
CONTROL = ARTIFACTS / "tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen"
CONTROL_SEL = ARTIFACTS / "acc1-ensemble-20261212/preds/c1@m1_molmean/sel.npz"
SEEDS = {43: "", 44: "44"}  # seed -> lane suffix of the polar-H replicate
HALF_LANE = {43: "front-s43", 44: "front-s42"}  # stored heavy half fronts (no seed-44 lane); report only
ARM = "C1_exrbf_frozen"
FULL_FRONT_PASS_S, FULL_FRONT_PASSES = 327.437, 60  # the current chain's M1 (indep-m1-front seed 42, T4, dual kernel)
ROWS = np.arange(501_000, 550_000)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def log(folder):
    return [json.loads(line) for line in (Path(folder) / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]


def hours(folder, passes):
    rows = log(folder)
    if [r["epoch"] for r in rows] != list(range(1, passes + 1)):
        raise ValueError(f"{folder}: expected passes 1..{passes}, found {len(rows)} rows")
    return sum(r["pass_seconds"] for r in rows) / 3600


def replicate_lane(seed, lane):
    """(A, B, C) folders of a stored heavy or polar chain of the replicate (heavy finished first, polar after resume)."""
    root = REPLICATE / ("out" if lane == "heavy" else "out_resume") / f"s{seed}"
    base = next(root.glob(f"*/{lane}{SEEDS[seed]}"))
    return base / "A/M2_sigma015", base / "B/M1_molmean", base / "C" / ARM


def stack_lane(retrieved, seed):
    """(front, C1) folders of a finished stack lane, else None."""
    found = next(Path(retrieved).rglob(f"stack-s{seed}/front/half/completion.json"), None)
    if found is None:
        return None
    front, c1 = found.parent, found.parents[2] / "c1" / ARM
    if not ((c1 / "completion.json").is_file() and (c1 / "dev_predictions.npz").is_file()):
        return None
    return (front, c1) if read(front / "completion.json")["completed"] == 35 and read(c1 / "completion.json")["completed"] == 20 else None


def sorted_npz(path, key):
    z = np.load(path)
    order = np.argsort(z["source_idx"])
    return z["source_idx"][order], z[key][order].astype(np.float64), z["truth_eV"][order].astype(np.float64)


def dev(folder):
    rows, pred, truth = sorted_npz(Path(folder) / "dev_predictions.npz", "k1_single")
    keep = np.isin(rows, ROWS)
    if not np.array_equal(rows[keep], ROWS):
        raise ValueError(f"Dev rows differ in {folder}")
    return ROWS, pred[keep], truth[keep]


# ---------------------------------------------------------------- sel inference (pure 2D)
def setup():
    sys.path[:0] = [str(ROOT / "experiments" / n) for n in (
        "pcqm_tgt_stage3_exrbf_500k_20261206", "pcqm_fast_backbone_500k_20261223",
        "pcqm_stage1_ceiling_push_20261211")] + [str(ROOT / "src")]
    import runtime  # noqa: F401  (engine before torch)
    import fast_backbone

    fast_backbone.supply_registered_seed()  # bare_backbone() for the stored M1 / M2 shells; forward stays eager
    return module("score_replicate", ROOT / "experiments/pcqm_polar_h_replicate_500k_20261216/score_replicate.py")


def predict(front, back, shell, norm, batches):
    import torch

    import exrbf_train
    import runtime as rt

    m3 = rt.load_ema("m2", shell)  # architecture shell; every weight then comes from the C1 file
    m3.dist_in = exrbf_train.ExpectedRBFDistanceInput.from_pretrained(m3.dist_in)
    m3.load_state_dict(torch.load(back, map_location="cpu", weights_only=False)["model"], strict=True)
    return exrbf_train.predictions(front.eval(), m3.eval(), batches, norm, 1)[0]


def check():
    sr = setup()
    import runtime as rt

    a, b, c = replicate_lane(43, "polar")
    batches, source, labels = sr.sel_batches(True)
    pred = predict(rt.load_ema("m1", b / "final_ema.pt"), c / "final_ema.pt", a / "final_ema.pt",
                   tuple(read(c / "gate3_cloud.json")["task"]["norm"]), batches)
    stored = np.load(REPLICATE / "sel_polar_s43.npz")
    assert np.array_equal(stored["source_idx"], source)
    gap = float(np.abs(pred - stored["pred_eV"]).max())
    mae, old = (float(1000 * np.abs(p - labels).mean()) for p in (pred, stored["pred_eV"]))
    print(f"CHECK polar s43 sel: max |new - stored| = {gap:.2e} eV, MAE {mae:.3f} meV (stored {old:.3f})")
    assert gap < 1e-3 and abs(mae - old) < 0.01  # repeated GPU inference differs by up to about 5e-4 eV per molecule


def sel(args):
    sr = setup()
    import arms

    batches, source, labels = sr.sel_batches(True)
    for seed in SEEDS:
        target = WORK / f"sel_stack_s{seed}.npz"
        found = stack_lane(args.retrieved, seed)
        if target.exists() or found is None:
            print(f"skip s{seed}: {'cached' if target.exists() else 'not finished'}")
            continue
        front, c1 = found
        pred = predict(arms.load_model("half", front / "final_ema.pt").core, c1 / "final_ema.pt",
                       WORK / "m2_dataset" / f"m2_polar_s{seed}.pt",
                       tuple(read(c1 / "gate3_cloud.json")["task"]["norm"]), batches)
        np.savez(target, source_idx=source, pred_eV=pred, truth_eV=labels)
        print(f"SEL stack s{seed}: MAE {1000 * np.abs(pred - labels).mean():.3f} meV")


# ---------------------------------------------------------------- the frozen rule
def judge(args):
    sys.path.insert(0, str(ROOT / "src"))
    from molgap.router import assert_disjoint_split, block_bootstrap_widest

    assert_disjoint_split(np.arange(500_000), ROWS)
    err = lambda p: 1000 * np.abs(p[1] - p[2])

    def compare(a, b):
        for x, y in zip(a, b):
            if not (np.array_equal(x[0], y[0]) and np.allclose(x[2], y[2], atol=1e-6)):
                raise ValueError("Compared predictions do not share rows and labels")
        d = np.mean([err(x) - err(y) for x, y in zip(a, b)], axis=0)  # per molecule, mean over the listed seeds
        ci = block_bootstrap_widest(d, a[0][0], sizes=(500, 1000, 2000))["ci95"]
        return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=[round(float(v), 3) for v in ci])

    control_task = read(CONTROL / "gate3_cloud.json")
    preds = {name: {} for name in ("stack", "heavy", "polar", "stored92", "half")}
    chains, passes = {}, {}
    for seed in SEEDS:
        found = stack_lane(args.retrieved, seed)
        if found is None:
            print(json.dumps(dict(verdict="INCOMPLETE", missing_seed=seed)))
            return
        front, c1 = found
        heavy, polar = replicate_lane(seed, "heavy"), replicate_lane(seed, "polar")
        task, polar_task = read(c1 / "gate3_cloud.json"), read(polar[2] / "gate3_cloud.json")
        assert task["task"]["m2_init_sha256"] == polar_task["task"]["m2_init_sha256"], "not the stored polar M2"
        for key in ("norm", "data", "source"):
            assert task["task"][key] == control_task["task"][key], key
        assert task["source_sha256"] == control_task["source_sha256"] and task["fast_backbone"] == "compile"
        preds["stack"][seed], preds["heavy"][seed] = dev(c1), dev(heavy[2])
        preds["polar"][seed], preds["stored92"][seed] = dev(polar[2]), dev(CONTROL)
        preds["half"][seed] = dev(HALF / HALF_LANE[seed] / "c1" / ARM)
        m2_heavy, m2_polar = hours(heavy[0], 50), hours(polar[0], 50)
        stack = dict(m2=m2_polar, front=hours(front, 35), c1=hours(c1, 20))
        half_front = hours(HALF / "front-s43/front/half", 60)
        chains[seed] = dict(
            stack=stack, stack_total=sum(stack.values()),
            current_total=m2_heavy + FULL_FRONT_PASSES * FULL_FRONT_PASS_S / 3600 + hours(heavy[2], 20),
            half_front_chain_total=m2_heavy + half_front + hours(heavy[2], 20),
            heavy35_total=m2_heavy + hours(heavy[1], 35) + hours(heavy[2], 20),
            polar35_total=m2_polar + hours(polar[1], 35) + hours(polar[2], 20))
        passes[seed] = {name: round(float(np.median([r["pass_seconds"] for r in log(folder)])), 1) for name, folder in
                        (("stack_front", front), ("stack_c1", c1), ("heavy_front", heavy[1]), ("heavy_c1", heavy[2]),
                         ("polar_front", polar[1]), ("polar_c1", polar[2]), ("heavy_m2", heavy[0]), ("polar_m2", polar[0]))}
    pick = lambda name, seeds: [preds[name][s] for s in seeds]
    dev_result = dict(mae_meV={name: {s: round(float(err(p).mean()), 3) for s, p in preds[name].items()} for name in preds})
    for other in ("heavy", "polar", "stored92", "half"):
        dev_result[f"stack_minus_{other}"] = dict(mean=compare(pick("stack", SEEDS), pick(other, SEEDS)),
                                                  **{f"s{s}": compare(pick("stack", [s]), pick(other, [s])) for s in SEEDS})
    sel_result = None
    if all((WORK / f"sel_stack_s{s}.npz").is_file() for s in SEEDS):
        load = lambda path: sorted_npz(path, "pred_eV")
        sel_preds = dict(stack={s: load(WORK / f"sel_stack_s{s}.npz") for s in SEEDS},
                         heavy={s: load(REPLICATE / f"sel_heavy_s{s}.npz") for s in SEEDS},
                         polar={s: load(REPLICATE / f"sel_polar_s{s}.npz") for s in SEEDS},
                         stored92={s: load(CONTROL_SEL) for s in SEEDS})
        sel_result = dict(mae_meV={n: {s: round(float(err(p).mean()), 3) for s, p in sel_preds[n].items()} for n in sel_preds})
        for other in ("heavy", "polar", "stored92"):
            sel_result[f"stack_minus_{other}"] = compare([sel_preds["stack"][s] for s in SEEDS],
                                                         [sel_preds[other][s] for s in SEEDS])
    mean = lambda key: float(np.mean([chains[s][key] for s in SEEDS]))
    primary = dev_result["stack_minus_heavy"]["mean"]
    not_longer = mean("stack_total") <= mean("current_total")
    flags = [name for name, on in (
        ("NOT_BELOW_STORED_92", dev_result["stack_minus_stored92"]["mean"]["delta_meV"] >= 0),
        ("SLOWER_THAN_HALF_FRONT_CHAIN", mean("stack_total") > mean("half_front_chain_total")),
        ("BEHIND_POLAR_FULL_FRONT", dev_result["stack_minus_polar"]["mean"]["delta_meV"] > 0),
        ("SEL_NOT_BELOW_HEAVY", sel_result is not None and sel_result["stack_minus_heavy"]["delta_meV"] >= 0),
        ("SEL_MISSING", sel_result is None)) if on]
    result = dict(
        verdict="ADOPT" if primary["delta_meV"] < 0 and not_longer else "DO_NOT_ADOPT",
        primary=dict(primary, total_time_not_longer=not_longer,
                     claim="interval excludes 0" if primary["ci95_meV"][1] < 0 else "not proven (interval reaches 0)"),
        flags=flags, dev=dev_result, sel=sel_result,
        chain_hours={s: {k: (v if isinstance(v, dict) else round(v, 3)) for k, v in chains[s].items()} for s in SEEDS},
        median_pass_seconds=passes)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=("check", "sel", "judge"), required=True)
    parser.add_argument("--retrieved", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step != "check" and not args.retrieved:
        parser.error("--retrieved is required")
    {"check": lambda: check(), "sel": lambda: sel(args), "judge": lambda: judge(args)}[args.step]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
