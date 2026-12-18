"""T8: sampling limit of M3 (no dropout) on the first 10,000 dev molecules; pairwise vs per-bond joint sampling."""
import time

from common import CACHE, NBINS, d1, load_shard, mae_delta, np, save, torch, watchdog
from gpu import ROT_CODES, Pairs, batch_inputs, cdf_of, inverse_cdf, load_m1, load_m3, m3_gap
from sidecar import centers_to_distance

N, KS = 10_000, (8, 32, 128)


def joint_quantiles(probs, cdf, u_bond, v):
    """u selects the trough-cut segment holding quantile u; v picks the quantile inside that segment."""
    left = torch.nn.functional.pad(probs[:, :-1], (1, 0), value=-1.0)
    right = torch.nn.functional.pad(probs[:, 1:], (0, 1), value=-1.0)
    start = (probs < left) & (probs <= right)
    segment = start.long().cumsum(1)
    chosen = segment.gather(1, inverse_cdf(cdf, u_bond))  # (P, K)
    below = torch.cat([cdf.new_zeros(len(cdf), 1), cdf[:, :-1]], 1)  # mass before each bin
    first = torch.searchsorted(segment, chosen.contiguous(), right=False)
    last = torch.searchsorted(segment, chosen.contiguous(), right=True) - 1
    lo, hi = below.gather(1, first), cdf.gather(1, last.clamp_max(NBINS - 1))
    return lo + v * (hi - lo)


@torch.no_grad()
def main():
    watchdog()
    started = time.perf_counter()
    dev = load_shard(10)
    dev.num_rows = N
    table = dict(np.load(CACHE / "dev.npz"))
    del table["probs"]
    table["bond"] = table["a"] * 64 + table["b"]
    pairs = Pairs(table, 50_000)
    assert int(table["b"].max()) < 64
    m1 = load_m1()
    m3, norm = load_m3()
    generator = torch.Generator(device="cuda").manual_seed(0)
    most = max(KS)
    raw = {name: np.empty((most, N), dtype=np.float32) for name in ("pairwise", "joint")}
    truth = np.empty(N)
    batches = dev.batches(d1.BATCH)
    rand = lambda *shape: torch.rand(shape, generator=generator, device="cuda", dtype=torch.float64)  # noqa: E731
    for index, (cpu, rows) in enumerate(batches):
        batch, indices, _ = batch_inputs(cpu)
        g, i, j = indices
        widest = batch.execution_layout["mask"].shape[1]
        cls = pairs.dense(rows, widest, "cls")[g, i, j]
        bond = pairs.dense(rows, widest, "bond")[g, i, j] - 1
        rot = cpu.valid_mol.cuda()[g] & torch.isin(cls, torch.tensor(ROT_CODES, device="cuda"))
        _, pair = m1(batch)
        probs = m1.logits(pair, *indices).softmax(-1)
        cdf = cdf_of(probs)
        u_pair = rand(len(probs), most)
        bond_draws = rand(len(rows), 64 * 64, most)
        sel = rot.nonzero(as_tuple=True)[0]
        u_joint = u_pair.clone()
        u_joint[sel] = joint_quantiles(probs[sel], cdf[sel], bond_draws[g[sel], bond[sel]], u_pair[sel])
        for name, u in (("pairwise", u_pair), ("joint", u_joint)):
            distance = centers_to_distance(inverse_cdf(cdf, u))
            for k in range(most):
                raw[name][k, rows] = m3_gap(m3, norm, batch, indices, distance[:, k])
        truth[rows] = cpu.y.numpy()
        print(f"batch {index}/{len(batches)} {time.perf_counter() - started:.0f}s", flush=True)
    base = raw["pairwise"][:8].astype(np.float64).mean(0)
    result = dict(molecules=N, baseline="pairwise K=8", dropout="none", seconds=time.perf_counter() - started,
                  arms={})
    for name, values in raw.items():
        for k in KS:
            pred = values[:k].astype(np.float64).mean(0)
            same_k = raw["pairwise"][:k].astype(np.float64).mean(0)
            result["arms"][f"{name}_k{k}"] = dict(
                mae_meV=float(np.abs(pred - truth).mean() * 1000), vs_pairwise_k8=mae_delta(pred, base, truth),
                vs_pairwise_same_k=mae_delta(pred, same_k, truth))
            print(name, k, result["arms"][f"{name}_k{k}"]["mae_meV"])
    save("t8_result.json", result)


if __name__ == "__main__":
    main()
