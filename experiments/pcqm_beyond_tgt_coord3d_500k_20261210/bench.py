"""Latency helpers shared by eval_gate2a.py and d0_latency.py: GPU-idle check, timing, N-sized batches.

The fixed 500K train / 50K dev rows contain only molecules with 5..19 heavy atoms, so N > 19 batches are synthetic
(chain + 6-ring closures with OGB-valid categorical features). Latency depends on N and edge count, not chemistry.
"""
import subprocess
import time

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from molgap.gptrans_execution_backend import prepare_layout


def gpu_state(samples=4):
    """Utilisation samples from nvidia-smi; `busy` when the mean utilisation exceeds 25% (another workload is running)."""
    try:
        util = []
        for _ in range(samples):
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout.strip().split(",")
            util.append((float(out[0]), float(out[1])))
            time.sleep(0.5)
        return dict(util_percent=[u for u, _ in util], memory_used_mib=util[-1][1], busy=bool(np.mean([u for u, _ in util]) > 25.0))
    except Exception as exc:  # noqa: BLE001
        return dict(error=str(exc), busy=None)


@torch.no_grad()
def forward_time(fn, repeats=15, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def synthetic_graph(n):
    """n-atom molecule-like graph: carbon chain, a 6-ring closed every 8 atoms (aromatic atoms/bonds inside rings)."""
    bonds = [(k, k + 1, 0) for k in range(n - 1)]
    ring = set()
    for start in range(0, n - 5, 8):
        bonds.append((start, start + 5, 3))
        ring.update(range(start, start + 6))
    deg = np.zeros(n, dtype=int)
    for a, b, _ in bonds:
        deg[a] += 1
        deg[b] += 1
    x = [[5, 0, int(deg[k]), 5, max(0, 4 - int(deg[k])), 0, 1 if k in ring else 2, int(k in ring), int(k in ring)] for k in range(n)]
    ei = torch.tensor([[a for a, b, _ in bonds] + [b for a, b, _ in bonds], [b for a, b, _ in bonds] + [a for a, b, _ in bonds]])
    ea = torch.tensor([[t, 0, int(t == 3)] for _, _, t in bonds] * 2)
    return Data(x=torch.tensor(x), edge_index=ei, edge_attr=ea, y=torch.zeros(1))


def synthetic_batch(n, size=256):
    batch = Batch.from_data_list([synthetic_graph(n) for _ in range(size)])
    batch.valid_mol = torch.ones(size, dtype=torch.bool)
    return prepare_layout(batch)


def sweep_batch(dev, n, size=256):
    """Real dev molecules with exactly n atoms when any exist (repeated up to `size`), else a synthetic batch."""
    rows = np.flatnonzero(dev.sizes() == n)
    if len(rows):
        return dev.make_batch(np.resize(rows, size)), "dev", int(len(rows))
    return synthetic_batch(n, size), "synthetic", 0
