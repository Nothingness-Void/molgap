"""Reusable statistics and cheap molecular features for learned routing."""
from __future__ import annotations

import numpy as np


def paired_bootstrap_mean(
    delta: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    max_chunk_cells: int = 2_000_000,
) -> dict[str, object]:
    """Bootstrap a paired per-molecule delta without allocating all draws at once."""
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    if len(delta) == 0:
        raise ValueError("Cannot bootstrap an empty delta")
    if n_bootstrap <= 0:
        return {
            "delta": float(delta.mean()),
            "ci95": None,
            "probability_better": None,
            "n_bootstrap": 0,
            "seed": int(seed),
        }

    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = max(1, min(n_bootstrap, max_chunk_cells // len(delta)))
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        indices = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        draws[start:stop] = delta[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "delta": float(delta.mean()),
        "ci95": [float(lo), float(hi)],
        "probability_better": float((draws < 0).mean()),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
