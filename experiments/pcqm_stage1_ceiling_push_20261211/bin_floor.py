"""Zero-training check: how much of M1's dev error comes from the 0.127 A bin width? (report only)"""
import json

import torch

import score as S
from arms import load_predictor

CKPT = {"m1_500k": None}


@torch.no_grad()
def main(ckpt):
    predict = load_predictor("base", ckpt)
    acc = {}
    for cpu, _ in S.dev_cohort().batches(256):
        batch = S.to_device(cpu)
        g, i, j = S.pair_index(batch)
        distance, bins = S.true_bins(batch, g, i, j)
        spd = S.shortest_paths(batch)[g, i, j]
        probs = predict(batch, g, i, j)["probs"]
        reads = S.readouts(probs)
        right = probs.argmax(-1) == bins
        oracle = S.BIN_CENTERS.cuda()[bins]
        for name, mask in (("lt8", distance < 8), ("spd1", spd == 1), ("spd2", spd == 2), ("spd3", spd == 3),
                           ("ge4_lt8", (spd >= 4) & (distance < 8))):
            row = torch.stack([mask.sum(), (right & mask).sum(), (reads["median"] - distance).abs()[mask].sum(),
                               (reads["median"] - distance).abs()[mask & right].sum(),
                               (oracle - distance).abs()[mask].sum()]).double()
            acc[name] = acc.get(name, 0) + row
    out = {k: dict(pairs=int(v[0]), right_bin=float(v[1] / v[0]), median_mae=float(v[2] / v[0]),
                   median_mae_when_right_bin=float(v[3] / v[1]), perfect_bin_center_mae=float(v[4] / v[0]),
                   quantization_share_of_mae=float(v[4] / v[2])) for k, v in acc.items()}
    (S.HERE / "results" / "bin_floor.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {a: round(b, 4) for a, b in v.items()})


if __name__ == "__main__":
    import sys
    torch.cuda.set_per_process_memory_fraction(0.25)
    main(sys.argv[1])
