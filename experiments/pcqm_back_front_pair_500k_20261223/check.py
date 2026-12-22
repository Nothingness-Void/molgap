"""Local pre-push checks (GPU). Reads train prefix and dev rows only.

  check.py front    the stored half front reproduces its stored dev distance scores
  check.py demol    one-hot input equals the original DeMol3D; full dev: zero-shot argmax and step-0 Expected-RBF MAE
  check.py smoke-half --out DIR    two short passes of arm 2 on 4096 train / 512 dev rows, then finalize
  check.py smoke-demol --out DIR   arm 1 on the same cut: pause after pass 1 (exit 2), resume, finalize
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = Path("D:/molgap-artifacts")
HALF = ART / "stage1-ceiling-push-20261211/local/half/half/final_ema.pt"
D3 = ART / "tgt-demol-3d-500k-20261205/stage2_d3full_dataset/final_ema.pt"
M1 = ART / "tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"
CELLS = ART / "tgt-demol-3d-500k-20261205/stage2_kaggle_output/cells"
sys.dont_write_bytecode = True


def front():
    import half_c1

    half_c1.patch(HALF)
    import arms
    import torch
    from torch.nn import functional as F

    import exrbf_train as ex
    from sidecar import BIN_CENTERS, pair_index, to_device, true_bins

    model = ex.rt.accepted_model("m1", HALF)
    args = argparse.Namespace(**{k: Path(v) for k, v in ex.rt.engine.LOCAL.items()})
    dev = ex.Cohort(args.fixed, ex.rt.load_shards(args), "development")
    total, count, ce = 0.0, 0, 0.0
    with torch.no_grad():
        for cpu, _ in ex.rt.Batches(dev, 256):
            batch = to_device(cpu)
            g, i, j = pair_index(batch)
            distance, bins = true_bins(batch, g, i, j)
            _, pair = model(batch)
            logits = model.logits(pair, g, i, j).float()
            keep = distance < 8.0
            guess = BIN_CENTERS.cuda()[logits.argmax(-1)]
            total += float((guess - distance).abs()[keep].double().sum())
            ce += float(F.cross_entropy(logits[keep], bins[keep], reduction="sum"))
            count += int(keep.sum())
    stored = json.loads((arms_dir(arms) / "results" / "score_half.json").read_text(encoding="utf-8"))
    out = dict(pairs=count, mode_lt8_mae_A=total / count, ce_pair_lt8=ce / count,
               stored_mode_lt8_mae_A=stored["mode"]["lt8"]["mae"], stored_ce_pair_lt8=stored["ce_pair_lt8"],
               parameters=sum(p.numel() for p in model.parameters()))
    print("CHECK_FRONT " + json.dumps(out))
    assert abs(out["mode_lt8_mae_A"] - out["stored_mode_lt8_mae_A"]) < 2e-4
    assert abs(out["ce_pair_lt8"] - out["stored_ce_pair_lt8"]) < 2e-3


def arms_dir(arms):
    return Path(arms.__file__).resolve().parent


def smoke_half(out):
    import half_c1

    ex = half_c1.patch(HALF)
    load, config = ex.Cohort, ex.train_config
    rows = dict(train=4096, development=512)

    def short(fixed, shards, role):
        cohort = load(fixed, shards, role, rows=rows[role])
        if role == "development":
            cohort.labels = cohort.labels[: rows[role]]  # main() reads the truth from the whole array
        return cohort

    ex.Cohort, ex.train_config, half_c1.patch = short, lambda: dict(config(), passes=2), lambda front: ex
    m2 = ART / "tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"
    code = half_c1.main(["--front", str(HALF), "--m2", str(m2), "--out", str(out)])
    assert code == 0 and (out / "C1_exrbf_frozen" / "dev_predictions.npz").is_file()
    print("CHECK_SMOKE_HALF OK")


def smoke_demol(out):
    command = [sys.executable, "-B", str(HERE / "demol_exrbf.py"), "--m1", str(M1), "--m2", str(D3), "--cells", str(CELLS),
               "--out", str(out), "--smoke", "--rows", "4096", "--dev-rows", "512", "--passes", "2"]
    first = subprocess.call([*command, "--pause-after", "1"])
    second = subprocess.call(command)
    done = out / "D3_exrbf"
    print(f"CHECK_SMOKE_DEMOL first={first} second={second}")
    assert first == 2 and second == 0 and (done / "dev_predictions.npz").is_file() and not (done / "PAUSED.json").exists()


def demol():
    import demol_exrbf as D
    import numpy as np
    import torch
    from engine import LOCAL
    from eval_gates import gap_mae_mev, load_sampler
    from sidecar import Cohort, centers_to_distance, pair_index, sidecar_shards, to_device_pure2d

    args = argparse.Namespace(**LOCAL)
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    dev = Cohort(args.fixed, shards, "development", cells=CELLS)
    batches = dev.batches(256)
    truth = dev.labels.copy()
    sampler = load_sampler(M1)
    model, norm = D.load_back(D3)
    model.eval()

    picks = batches[::8] + batches[-1:]
    converted = D.ExpectedDeMol3D.convert(D.load_back(D3)[0]).eval()
    diffs, floor = [], []
    with torch.no_grad():
        zero_shot = gap_mae_mev(model, batches, norm, lambda b: sampler.distances(b, stochastic=False), pure2d=True)
        for cpu, _ in picks:
            batch = to_device_pure2d(cpu)
            hard = sampler.distances(batch, stochastic=False)  # M1 bin centres, chosen once
            mask = batch.execution_layout["mask"]
            graph, i, j = pair_index(batch, only_valid=False)
            bins = (hard[graph, i, j][:, None] - converted.bin_values[None]).abs().argmin(-1)
            dense = converted.dense(torch.nn.functional.one_hot(bins, 64).float(), mask, (graph, i, j))
            # one-hot has entropy 0 and std 0, and the extra columns are still zero: the two models must agree
            before = model(batch, hard)[0]
            diffs.append((converted(batch, dense)[0] - before).abs().cpu())
            floor.append((model(batch, hard)[0] - before).abs().cpu())  # repeat of the same forward
        diffs, floor = torch.cat(diffs) * norm[1] * 1000, torch.cat(floor) * norm[1] * 1000
        model = converted
        pred = D.predictions(model, sampler.m1, batches, norm, 1)[0]
    step0 = float(np.abs(pred.astype(np.float64) - truth).mean() * 1000)
    out = dict(zero_shot_argmax_meV=zero_shot, stored_zero_shot_meV=108.10800641775131,
               onehot_output_diff_meV_max=float(diffs.max()), onehot_output_diff_meV_mean=float(diffs.mean()),
               repeat_diff_meV_max=float(floor.max()), molecules=len(diffs), step0_expected_rbf_meV=step0)
    print("CHECK_DEMOL " + json.dumps(out))
    assert abs(zero_shot - 108.108) < 0.05 and float(diffs.max()) < 0.5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("front", "demol", "smoke-half", "smoke-demol"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(HERE))
    if args.what.startswith("smoke"):
        (smoke_half if args.what == "smoke-half" else smoke_demol)(args.out)
    else:
        front() if args.what == "front" else demol()
