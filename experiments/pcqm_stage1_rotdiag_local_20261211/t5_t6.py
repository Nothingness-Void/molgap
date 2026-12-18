"""T5 train-vs-dev fit and T6 calibration of M1 on rotatable pairs, from the cached distributions."""
from common import (CACHE, CENTERS, DELTA, HERE, NBINS, RIGID, ROT, SP3SP3, choice_valley, ci, load_shard, np, rate,
                    boot_ratio, save, valley_of, valley_probs)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def t5():
    out, extra = {}, {}
    draws = {}
    for split, shard in (("train50k", 0), ("dev", 10)):
        z = np.load(CACHE / f"{split}.npz")
        spd3 = z["spd"] == 3
        t = {k: z[k][spd3] for k in ("row", "cls", "phi", "d30", "d120", "dist")}
        mode = z["probs"][spd3].argmax(1)
        wrong = choice_valley(mode, t["d30"], t["d120"]) != valley_of(t["phi"])
        error = np.abs(CENTERS[mode] - t["dist"])
        out[split] = {}
        for group, members in (("rotatable", ROT), ("rigid", RIGID)):
            sel = np.isin(t["cls"], members)
            e, d = rate(t["row"][sel], wrong[sel])
            _, inverse = np.unique(t["row"][sel], return_inverse=True)
            mae, mae_draws = boot_ratio(np.bincount(inverse, weights=error[sel]), np.bincount(inverse))
            out[split][group] = dict(e_M1=e, mae_A=dict(value=float(mae), ci95=ci(mae_draws)))
            draws[split, group] = d
        sizes = np.diff(load_shard(shard).xptr)
        sel = np.isin(t["cls"], ROT)
        extra[split] = (sizes[t["row"][sel]] * 10 + (t["cls"][sel] == SP3SP3), wrong[sel], float(sizes.mean()))
    gap = {g: dict(value=out["dev"][g]["e_M1"]["value"] - out["train50k"][g]["e_M1"]["value"],
                   ci95=ci(draws["dev", g] - draws["train50k", g])) for g in ("rotatable", "rigid")}
    # not in the pre-registration: dev error reweighted... train reweighted to the dev mix of (heavy atoms, class)
    key_t, wrong_t, size_t = extra["train50k"]
    key_d, wrong_d, size_d = extra["dev"]
    matched, weight = 0.0, 0
    dev_part = 0.0
    for key in np.unique(key_d):
        d, t = key_d == key, key_t == key
        if t.sum() >= 50:
            matched += d.sum() * wrong_t[t].mean()
            dev_part += wrong_d[d].sum()
            weight += d.sum()
    save("t5_result.json", dict(splits=out, dev_minus_train=gap, informational_matched=dict(
        note="not pre-registered: train error reweighted to the dev mix of (heavy-atom count, bond class)",
        mean_heavy_atoms=dict(train50k=size_t, dev=size_d), dev_pair_share_covered=float(weight / len(key_d)),
        e_dev=float(dev_part / weight), e_train_matched=float(matched / weight),
        dev_minus_train=float((dev_part - matched) / weight))))


def t6():
    z = np.load(CACHE / "dev.npz")
    result = {}
    rot = np.isin(z["cls"], ROT)
    probs = z["probs"][rot].astype(np.float64)
    probs /= probs.sum(1, keepdims=True)
    t = {k: z[k][rot] for k in ("row", "spd", "cls", "phi", "d30", "d120", "dist")}
    del z
    n = len(probs)
    true_bin = np.clip(np.floor(t["dist"] / DELTA).astype(int), 0, NBINS - 1)
    index = np.arange(n)
    p_true = probs[index, true_bin]
    nll = -np.log(np.maximum(p_true, 1e-30))
    # highest-density region: mass of strictly higher bins is below the level
    above = (probs * (probs > p_true[:, None])).sum(1)
    covered = {level: above < level for level in (0.5, 0.8, 0.9)}
    # peaks and troughs
    left = np.pad(probs[:, :-1], ((0, 0), (1, 0)), constant_values=-1.0)
    right = np.pad(probs[:, 1:], ((0, 0), (0, 1)), constant_values=-1.0)
    score = np.where((probs >= left) & (probs > right), probs, -1.0)
    order = np.argsort(-score, axis=1, kind="stable")[:, :2]
    valid = score[index[:, None], order] >= 0
    off = np.abs(order - true_bin[:, None])
    exact, near = (off == 0) & valid, (off <= 1) & valid
    start = (probs < left) & (probs <= right)
    start[:, 0] = False
    segment = start.cumsum(1)
    mass_true_peak = (probs * (segment == segment[index, true_bin][:, None])).sum(1)

    for name, spd in (("spd3", 3), ("spd4", 4), ("spd34", None)):
        sel = np.ones(n, bool) if spd is None else t["spd"] == spd
        _, inverse = np.unique(t["row"][sel], return_inverse=True)

        def mean(values):
            point, d = boot_ratio(np.bincount(inverse, weights=values[sel].astype(np.float64)), np.bincount(inverse))
            return dict(value=float(point), ci95=ci(d))

        result[name] = dict(pairs=int(sel.sum()), nll_nats=mean(nll),
                            hdi_coverage={str(k): mean(v) for k, v in covered.items()},
                            top1_peak_hit_exact=mean(exact[:, 0]), top1_peak_hit_pm1=mean(near[:, 0]),
                            top2_peak_hit_exact=mean(exact.any(1)), top2_peak_hit_pm1=mean(near.any(1)),
                            mass_of_true_peak=mean(mass_true_peak))

    sel = t["spd"] == 3
    vp = valley_probs(probs[sel], t["d30"][sel], t["d120"][sel])
    truth = valley_of(t["phi"][sel])
    onehot = np.eye(3)[truth]
    rows = t["row"][sel]
    _, inverse = np.unique(rows, return_inverse=True)

    def ece_of(conf, hit):
        which = np.minimum((conf * 10).astype(int), 9)
        count = np.bincount(which, minlength=10)
        acc = np.bincount(which, weights=hit.astype(np.float64), minlength=10) / np.maximum(count, 1)
        mean_conf = np.bincount(which, weights=conf, minlength=10) / np.maximum(count, 1)
        return float((count * np.abs(acc - mean_conf)).sum() / count.sum()), count, acc, mean_conf

    conf, hit = vp.max(1), vp.argmax(1) == truth
    ece, count, acc, mean_conf = ece_of(conf, hit)
    # molecule bootstrap of the ECE: per-molecule per-bin sums of (hit - conf)
    which = np.minimum((conf * 10).astype(int), 9)
    molecules = inverse.max() + 1
    sums = np.zeros((molecules, 10))
    np.add.at(sums, (inverse, which), hit.astype(np.float64) - conf)
    sizes = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(0)
    import torch
    ts, tn = torch.from_numpy(sums).cuda(), torch.from_numpy(sizes).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    ece_draws = []
    for _ in range(10_000):
        pick = torch.randint(0, molecules, (molecules,), generator=gen, device="cuda")
        weights = torch.bincount(pick, minlength=molecules).double()
        ece_draws.append(float((weights @ ts).abs().sum() / (weights @ tn)))
    del rng
    brier = ((vp - onehot) ** 2).sum(1)
    point, b = boot_ratio(np.bincount(inverse, weights=brier), sizes)
    classwise = ece_of(vp.ravel(), onehot.ravel().astype(bool))
    corr, corr_n = np.load(CACHE / "t2_r4_corr.npy")
    result["valley_spd3"] = dict(
        ece=dict(value=ece, ci95=ci(ece_draws)), brier=dict(value=float(point), ci95=ci(b)),
        classwise_ece=classwise[0], top_valley_accuracy=float(hit.mean()),
        reliability=dict(count=count.tolist(), accuracy=acc.round(4).tolist(), confidence=mean_conf.round(4).tolist()),
        corr_with_t2_r4_frequency=float(corr), corr_pairs=int(corr_n))
    save("t6_result.json", result)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(mean_conf[count > 0], acc[count > 0], "o-", label="top valley")
    ax.plot(classwise[3][classwise[1] > 0], classwise[2][classwise[1] > 0], "s-", label="all valleys")
    ax.set_xlabel("M1 valley probability")
    ax.set_ylabel("observed frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "t6_reliability.png", dpi=150)


if __name__ == "__main__":
    t5()
    t6()
