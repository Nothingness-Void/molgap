"""D5: M1 share of M1+M3 inference time, and M3 K=8 with M1 dropout/drop-path only in the last 2 blocks.

Same seed and settings as the cloud "k8_sample_m1_only_dropout" row (M3 in eval, sample mode). The output head
(LayerNorm/Linear/GELU/Linear) has no dropout, so "last 2 blocks + head" is the last 2 blocks.
"""
import argparse
import time

from common import M1_WEIGHT_SHA, dev_cohort, np, rt, save, torch, watchdog

from eval_gates import GATE3_SEED
from models import weight_hash
from sidecar import centers_to_distance, pair_index, to_device_pure2d

# (name, M1 stochastic scope, draws, distance mode)
CONFIGS = (("k1", "none", 1, "argmax"), ("k8_all_m1_dropout", "all", 8, "sample"),
           ("k8_last2_dropout", "last2", 8, "sample"), ("k8_sample_no_dropout", "none", 8, "sample"))


def set_scope(m1, scope):
    m1.train(scope == "all")
    if scope == "last2":
        for block in m1.backbone.blocks[-2:]:
            block.train()


def distances(m1, batch, mode):
    """FrozenSampler.distances without its own train() call."""
    _, pair = m1(batch)
    mask = batch.execution_layout["mask"]
    g, i, j = pair_index(batch, only_valid=False)
    logits = m1.logits(pair, g, i, j)
    bins = logits.argmax(-1) if mode == "argmax" else torch.distributions.Categorical(logits=logits).sample()
    dense = mask.new_zeros(mask.shape + (mask.shape[1],), dtype=torch.float32)
    dense[g, i, j] = dense[g, j, i] = centers_to_distance(bins)
    return dense


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-rows", type=int, default=None)
    args = parser.parse_args()
    watchdog()
    started = time.perf_counter()
    dev, _ = dev_cohort()
    if args.dev_rows:
        dev.num_rows = args.dev_rows
    n = dev.num_rows
    m1 = rt.accepted_model("m1", rt.ARTIFACTS / rt.CHECKPOINTS["m1"][0]).eval()
    assert weight_hash(m1) == M1_WEIGHT_SHA
    m3 = rt.accepted_model("m3", rt.ARTIFACTS / rt.CHECKPOINTS["m3"][0]).eval()
    meta = torch.load(rt.ARTIFACTS / rt.CHECKPOINTS["m3"][0], map_location="cpu", weights_only=False)["identity"]
    mean, std = meta["task"]["norm"]
    batches = dev.batches(meta["batch_size"])
    truth = np.empty(n)
    for cpu, rows in batches:
        truth[rows] = cpu.y.numpy()

    # timing: eval mode, warm-up first, every 4th batch (spread over molecule sizes), 3 repeats
    sample = batches[::4]
    m1_seconds = m3_seconds = 0.0
    for repeat in range(4):
        for cpu, _ in sample:
            batch = to_device_pure2d(cpu)
            mask = batch.execution_layout["mask"]
            d, t1 = timed(lambda: distances(m1, batch, "argmax"))
            _, t3 = timed(lambda: m3(batch, delta=m3.dist_in(d, mask)))
            if repeat:
                m1_seconds, m3_seconds = m1_seconds + t1, m3_seconds + t3
    # tail cost of one extra draw when the first 10 blocks are cached: measure blocks[-2:] + head share of M1
    block_time = [0.0] * len(m1.backbone.blocks)
    marks = {}
    hooks = []
    for k, block in enumerate(m1.backbone.blocks):
        def pre(_m, _a, k=k):
            torch.cuda.synchronize()
            marks[k] = time.perf_counter()

        def post(_m, _a, _o, k=k):
            torch.cuda.synchronize()
            block_time[k] += time.perf_counter() - marks[k]

        hooks += [block.register_forward_pre_hook(pre), block.register_forward_hook(post)]
    m1_hooked = head_seconds = 0.0
    for repeat in range(2):
        if repeat:
            block_time = [0.0] * len(block_time)
        for cpu, _ in sample:
            batch = to_device_pure2d(cpu)
            (_, pair), t = timed(lambda: m1(batch))
            g, i, j = pair_index(batch, only_valid=False)
            _, th = timed(lambda: torch.distributions.Categorical(logits=m1.logits(pair, g, i, j)).sample())
            if repeat:
                m1_hooked, head_seconds = m1_hooked + t, head_seconds + th
    for hook in hooks:
        hook.remove()

    preds = {}
    for name, scope, draws, mode in CONFIGS:
        # cloud seeds: index of the matching K_CONFIGS row (k1 = 0, m1-only dropout = 2)
        torch.manual_seed(GATE3_SEED + (0 if draws == 1 else 2))
        raw = np.empty((draws, n))
        set_scope(m1, scope)
        for cpu, rows in batches:
            batch = to_device_pure2d(cpu)
            mask = batch.execution_layout["mask"]
            for draw in range(draws):
                gap, _ = m3(batch, delta=m3.dist_in(distances(m1, batch, mode), mask))
                raw[draw, rows] = (gap.float() * std + mean).cpu().numpy()
        preds[name] = raw.mean(0)
        print(name, float(np.abs(preds[name] - truth).mean() * 1000), f"{time.perf_counter() - started:.0f}s",
              flush=True)

    mae = {k: float(np.abs(v - truth).mean() * 1000) for k, v in preds.items()}
    gain_all = mae["k1"] - mae["k8_all_m1_dropout"]
    reference = np.abs(preds["k8_all_m1_dropout"] - truth)
    share = m1_seconds / (m1_seconds + m3_seconds)
    tail = (sum(block_time[-2:]) + head_seconds) / (m1_hooked + head_seconds)
    # K=8 cost relative to the current one (8 x (M1 + M3)), per-draw M1 reduced to its tail
    m1u, m3u = share, 1.0 - share
    record = dict(
        dev_molecules=n, mae_meV=mae,
        k8_gain_all_meV=gain_all,
        kept_share={k: float((mae["k1"] - mae[k]) / gain_all) for k in mae if k.startswith("k8")},
        paired_se_vs_all_meV={k: float((np.abs(v - truth) - reference).std() * 1000 / np.sqrt(n))
                              for k, v in preds.items()},
        m1_time_share=share, m1_seconds=m1_seconds, m3_seconds=m3_seconds,
        m1_tail_share_of_m1=tail,
        k8_speedup_if_trunk_cached=8 / (8 * m3u + m1u + 7 * m1u * tail),
        k8_speedup_if_one_m1_pass=8 / (8 * m3u + m1u),
        cloud_reference_meV=dict(k1=93.571, k8_all_m1_dropout=91.159), seconds=time.perf_counter() - started)
    save("d5.json", record)
    print(record)


if __name__ == "__main__":
    main()
