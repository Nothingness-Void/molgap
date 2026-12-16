"""Not pre-registered, does not enter the verdict: choose the valley with the largest M1 mass instead of the mode bin."""
from common import CACHE, ROT, SP3SP3, ci, load, load_shard, np, rate, save, valley_of, valley_probs

out, draws, strata = {}, {}, {}
for split, shard in (("train50k", 0), ("dev", 10)):
    z = np.load(CACHE / f"{split}.npz")
    sel = (z["spd"] == 3) & np.isin(z["cls"], ROT)
    wrong = valley_probs(z["probs"][sel], z["d30"][sel], z["d120"][sel]).argmax(1) != valley_of(z["phi"][sel])
    out[split], draws[split] = rate(z["row"][sel], wrong)
    strata[split] = (np.diff(load_shard(shard).xptr)[z["row"][sel]] * 10 + (z["cls"][sel] == SP3SP3), wrong)
(kt, wt), (kd, wd) = strata["train50k"], strata["dev"]
parts = [((kd == k).sum(), wd[kd == k].sum(), wt[kt == k].mean()) for k in np.unique(kd) if (kt == k).sum() >= 50]
n = sum(p[0] for p in parts)
f = load("t1_result.json")["far"]["f"]
save("posthoc_result.json", dict(
    note="not pre-registered", e_mass=out, L_mass=out["dev"]["value"] - f,
    dev_minus_train=dict(value=out["dev"]["value"] - out["train50k"]["value"], ci95=ci(draws["dev"] - draws["train50k"])),
    dev_minus_train_matched=float(sum(p[1] - p[0] * p[2] for p in parts) / n)))
