"""D1 (M1 distance MAE by class), D2 (NLL, two-peak hit rate), D4 (class-restricted true-distance splice into C1).

One pass over dev [500000, 550000), strict FP32, same splice as the original D0 "c1_spl_spd34_z":
true distance (>= 8 A -> 8.2) RBF-encoded into the 64 expected-RBF columns, entropy/std columns set to 0.
"""
import argparse
import time

from common import (BATCH, C1_FILE_SHA, C1_PATH, CLASSES, GROUPS, M1_WEIGHT_SHA, dev_cohort, molecule, np, rt, save,
                    torch, watchdog)

from exrbf_train import ExpectedRBFDistanceInput
from models import RBF_MAX, TGTNet, weight_hash
from molgap.gptrans_execution_hotpath import development_cpu_view
from sidecar import (BIN_CENTERS, NBINS, dense_positions, distance_bins, pair_index, sha256_file, shortest_paths,
                     to_device_pure2d)

ARMS = ("pred_m1", "true_spd34", "true_rigid", "true_rotatable", "true_rest",
        "true_rotatable_spd3", "true_rotatable_spd4")
METRICS = ("n", "mae_mode", "mae_median", "nll", "hit2_exact", "hit2_pm1", "hit1_exact", "hit1_pm1",
           "second_peak_mass", "true_d")


def peak_stats(probs, true_bin):
    """Top-2 local maxima of the 64-bin distribution; hit = true bin equals (or neighbours) a peak bin."""
    left = torch.nn.functional.pad(probs[:, :-1], (1, 0), value=-1.0)
    right = torch.nn.functional.pad(probs[:, 1:], (0, 1), value=-1.0)
    score = torch.where((probs >= left) & (probs > right), probs, torch.full_like(probs, -1.0))
    value, index = score.topk(2, dim=-1)
    valid = value >= 0
    gap = (index - true_bin[:, None]).abs()
    exact, near = (gap == 0) & valid, (gap <= 1) & valid
    return (exact.any(1), near.any(1), exact[:, 0], near[:, 0], value[:, 1].clamp_min(0))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-rows", type=int, default=None, help="smoke: first N dev molecules")
    args = parser.parse_args()
    watchdog()
    started = time.perf_counter()
    dev, _ = dev_cohort()
    if args.dev_rows:
        dev.num_rows = args.dev_rows
    n = dev.num_rows

    m1 = rt.accepted_model("m1", rt.ARTIFACTS / rt.CHECKPOINTS["m1"][0]).eval()
    assert weight_hash(m1) == M1_WEIGHT_SHA
    assert sha256_file(C1_PATH) == C1_FILE_SHA
    saved = torch.load(C1_PATH, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]

    codes = [molecule(dev, r).spd34_codes() for r in range(n)]
    print(f"classified {n} dev molecules in {time.perf_counter() - started:.0f}s", flush=True)

    # accumulator over (spd 3/4, class 7, non-unique 2)
    table = torch.zeros(2 * 7 * 2, len(METRICS), dtype=torch.float64, device="cuda")
    preds = {arm: np.empty(n, dtype=np.float64) for arm in ARMS}
    truth = np.empty(n, dtype=np.float64)
    batches = dev.batches(BATCH)
    centers_rbf = c1.dist_in.centers.float()
    bin_centers = BIN_CENTERS.cuda().double()
    spd_mismatch = 0
    for index, (cpu, rows) in enumerate(batches):
        batch = to_device_pure2d(development_cpu_view(cpu))
        mask = batch.execution_layout["mask"]
        g, i, j = indices = pair_index(batch, only_valid=False)
        size, widest = mask.shape
        dense_code = np.zeros((size, widest, widest), dtype=np.int8)
        for k, r in enumerate(rows):
            m = len(codes[r])
            dense_code[k, :m, :m] = codes[r]
        code = torch.from_numpy(dense_code).cuda().long()[g, i, j]
        spd = shortest_paths(batch)[g, i, j]
        spd34 = (spd == 3) | (spd == 4)
        spd_mismatch += int((spd34 != (code > 0)).sum())

        # DFT coordinates stay outside the model forward; used only as the spliced oracle and as targets
        dft = type("B", (), dict(execution_layout=batch.execution_layout, pos=cpu.pos.cuda().float()))
        dense = dense_positions(dft)
        true_d = (dense[g, i] - dense[g, j]).norm(dim=-1)
        valid = cpu.valid_mol.cuda()[g]

        _, pair = m1(batch)
        logits = m1.logits(pair, *indices)
        probs = logits.softmax(-1)
        feats = c1.dist_in.features(probs)

        sel = valid & spd34
        cls = (code[sel] - 1) % 7
        multi = (code[sel] - 1) // 7
        key = ((spd[sel] - 3) * 7 + cls) * 2 + multi
        d = true_d[sel].double()
        tb = distance_bins(true_d[sel])
        p = probs[sel]
        mode = bin_centers[p.argmax(-1)]
        median = bin_centers[(p.double().cumsum(-1) < 0.5).sum(-1).clamp(max=NBINS - 1)]
        nll = -logits[sel].log_softmax(-1).gather(1, tb[:, None])[:, 0]
        hit2, hit2n, hit1, hit1n, second = peak_stats(p, tb)
        values = torch.stack([torch.ones_like(d), (mode - d).abs(), (median - d).abs(), nll.double(), hit2.double(),
                              hit2n.double(), hit1.double(), hit1n.double(), second.double(), d], 1)
        table.index_add_(0, key, values)

        overflow = torch.where(true_d >= 8.0, torch.full_like(true_d, 8.2), true_d)
        width = RBF_MAX / (len(centers_rbf) - 1)
        rbf = torch.exp(-0.5 * ((overflow.clamp(0.0, RBF_MAX)[:, None] - centers_rbf) / width).square())
        full_code = torch.where(code > 0, (code - 1) % 7, torch.full_like(code, -1))
        masks = dict(pred_m1=None, true_spd34=valid & spd34)
        for name, members in GROUPS.items():
            masks["true_" + name] = valid & spd34 & torch.isin(full_code, torch.tensor(members, device="cuda"))
        for k in (3, 4):
            masks[f"true_rotatable_spd{k}"] = masks["true_rotatable"] & (spd == k)
        for arm, chosen in masks.items():
            x = feats
            if chosen is not None:
                x = feats.clone()
                x[chosen, :64] = rbf[chosen]
                x[chosen, 64:] = 0.0
            encoded = c1.dist_in.mlp(x)
            delta = encoded.new_zeros((*mask.shape, widest, encoded.shape[-1]))
            delta[g, i, j] = encoded
            delta[g, j, i] = encoded
            gap, _ = c1(batch, delta=delta.permute(0, 3, 1, 2))
            preds[arm][rows] = (gap.float() * std + mean).cpu().numpy()
        truth[rows] = cpu.y.numpy()
        if index % 20 == 0:
            print(f"batch {index}/{len(batches)} {time.perf_counter() - started:.0f}s "
                  f"peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)

    assert spd_mismatch == 0, f"SPD disagreement on {spd_mismatch} pairs"
    table = table.cpu().numpy().reshape(2, 7, 2, len(METRICS))

    def summarize(block):
        total = block.reshape(-1, len(METRICS)).sum(0)
        count = total[0]
        return dict(pairs=int(count), **{m: float(total[k] / max(count, 1)) for k, m in enumerate(METRICS) if k})

    names = list(CLASSES)
    cells = {}
    for s, spd_name in ((slice(0, 1), "spd3"), (slice(1, 2), "spd4"), (slice(0, 2), "spd34")):
        out = {}
        for label, members in [(c, [k]) for k, c in enumerate(names)] + list(GROUPS.items()) + [("all", range(7))]:
            for uniq, u in (("any", slice(0, 2)), ("unique", slice(0, 1)), ("multi", slice(1, 2))):
                out[f"{label}|{uniq}"] = summarize(table[s][:, list(members)][:, :, u])
        cells[spd_name] = out

    mae = {arm: float(np.abs(preds[arm] - truth).mean() * 1000) for arm in ARMS}
    base_error = np.abs(preds["pred_m1"] - truth)
    headroom = mae["pred_m1"] - mae["true_spd34"]
    d4 = {}
    for arm in ARMS:
        diff = (base_error - np.abs(preds[arm] - truth)) * 1000
        d4[arm] = dict(mae_meV=mae[arm], gain_meV=float(diff.mean()), gain_se_meV=float(diff.std() / np.sqrt(n)),
                       share_of_spd34_gain=float(diff.mean() / headroom))
    save("d1d2.json", dict(dev_molecules=n, cells=cells))
    save("d4.json", dict(dev_molecules=n, arms=d4, reference=dict(pred_m1=91.6757, true_spd34=66.9452),
                         seconds=time.perf_counter() - started))
    for arm in ARMS:
        print(arm, d4[arm])


if __name__ == "__main__":
    main()
