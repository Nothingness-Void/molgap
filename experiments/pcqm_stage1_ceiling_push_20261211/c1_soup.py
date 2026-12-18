"""Dev gap (K=1) of C1-on-fine seeds: each seed, weight soup, prediction mean. Frozen fine front."""
import json
import sys

import numpy as np
import torch

from score import HERE, OUT, bootstrap, dev_cohort
import c1_eval as E

ROOT_W2 = "D:/molgap-artifacts/stage1-ceiling-push-20261211/retrieved_w2/molgap-s1-ceiling-w2-c1fine/molgap-s1-ceiling-w2-c1fine"
FRONT = sys.argv[1]
SEEDS = [42, 43, 44, 45]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(0.25)
    saved = [load(f"{ROOT_W2}/s{s}/C1_exrbf_frozen/final_ema.pt") for s in SEEDS]
    mean, std = saved[0]["identity"]["task"]["norm"]
    soup = {k: sum(s["model"][k].float() for s in saved) / len(saved) if saved[0]["model"][k].is_floating_point()
            else saved[0]["model"][k] for k in saved[0]["model"]}
    nets = {}
    for name, state in [(f"s{s}", sv["model"]) for s, sv in zip(SEEDS, saved)] + [("soup", soup)]:
        net = E.TGTNet("m2").cuda()
        net.dist_in = E.ExpectedRBFDistanceInput.from_pretrained(net.dist_in)
        net.load_state_dict(state, strict=True)
        nets[name] = net.eval()
    front = E.arms.load_predictor("fine", FRONT)
    dev = dev_cohort()
    pred = {k: np.zeros(dev.num_rows) for k in nets}
    for cpu, rows in dev.batches(256):
        batch = E.to_device_pure2d(cpu)
        idx = E.pair_index(batch, only_valid=False)
        probs = front(batch, *idx)["probs"]
        for k, net in nets.items():
            gap, _ = net(batch, delta=net.dist_in(probs, batch.execution_layout["mask"], idx))
            pred[k][rows] = gap.float().cpu().numpy() * std + mean
    err = {k: np.abs(v - dev.labels) for k, v in pred.items()}
    err["predmean"] = np.abs(np.mean([pred[f"s{s}"] for s in SEEDS], 0) - dev.labels)
    ref = np.load(OUT / "c1_m1_500k.npy")
    out = {k: dict(mae_meV=float(v.mean() * 1000), vs_C1=bootstrap(ref * 1000, v * 1000, np.ones(dev.num_rows)))
           for k, v in err.items()}
    out["C1_ref_mae_meV"] = float(ref.mean() * 1000)
    np.save(OUT / "c1fine_soup.npy", err["soup"])
    (HERE / "results" / "c1fine_w2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


main()
