"""T12: C1 response to the T10 flip, regressed on the xTB label change."""
import time

from common import (CACHE, ROT, ci, coords, load_shard, mol_of, np, pairs34, save, watchdog, torch)
from gpu import batch_inputs, c1_gap, load_c1, load_m1, truth_features


def regress(x, y):
    """OLS slope and Pearson r of y on x with molecule bootstrap."""
    index = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    xs, ys = x[index], y[index]
    xs, ys = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True)
    cov = (xs * ys).sum(1)
    slope = cov / (xs * xs).sum(1)
    corr = cov / np.sqrt((xs * xs).sum(1) * (ys * ys).sum(1))
    return dict(slope=dict(value=float(np.polyfit(x, y, 1)[0]), ci95=ci(slope)),
                pearson_r=dict(value=float(np.corrcoef(x, y)[0, 1]), ci95=ci(corr)),
                spearman_r=float(np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1]))


@torch.no_grad()
def main():
    watchdog()
    started = time.perf_counter()
    dev = load_shard(10)
    t = dict(np.load(CACHE / "t10.npz"))
    m1 = load_m1()
    c1, norm = load_c1()
    pred = []
    for k, r in enumerate(t["rows"].tolist()):
        mol = mol_of(dev, r)
        _, a, b, _ = t["quads"][k].tolist()
        lo, hi = t["offsets"][k], t["offsets"][k + 1]
        geoms = (coords(dev, r), t["flipped"][lo:hi], t["control"][lo:hi])
        batch, indices, true_d = batch_inputs(dev.make_batch(np.array([r])))
        _, u, v = (x.cpu().numpy() for x in indices)
        at = {(x, y): n for n, (x, y) in enumerate(zip(u.tolist(), v.tolist()))}
        rot = torch.zeros(len(u), dtype=torch.bool, device="cuda")
        flip_d, ctrl_d = true_d.clone(), true_d.clone()
        for x, y, _, cls, path in pairs34(mol):
            if cls not in ROT:
                continue
            rot[at[x, y]] = True
            inner = path[1:-1]
            if any({p, q} == {a, b} for p, q in zip(inner, inner[1:])):
                flip_d[at[x, y]] = float(np.linalg.norm(geoms[1][x] - geoms[1][y]))
                ctrl_d[at[x, y]] = float(np.linalg.norm(geoms[2][x] - geoms[2][y]))
        _, pair = m1(batch)
        features = c1.dist_in.features(m1.logits(pair, *indices).softmax(-1))
        pred.append([c1_gap(c1, norm, batch, indices, truth_features(c1, features, rot, d))[0]
                     for d in (true_d, flip_d, ctrl_d)])
    pred = np.array(pred, dtype=np.float64) * 1000
    scale = float(t["scale_b"])
    delta = (t["g1"] - t["g0"]) / scale * 1000
    delta_ctrl = (t["g1"] - t["g0r"]) / scale * 1000
    response, response_ctrl = pred[:, 1] - pred[:, 0], pred[:, 1] - pred[:, 2]
    main_fit = regress(delta, response)
    save("t12_result.json", dict(
        variant="T12 (xTB flip geometry)", molecules=len(delta),
        median_abs_delta_pred_meV=float(np.median(np.abs(response))),
        rho=main_fit["slope"], fit=main_fit,
        control=dict(median_abs_delta_pred_meV=float(np.median(np.abs(response_ctrl))),
                     fit=regress(delta_ctrl, response_ctrl)),
        seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
