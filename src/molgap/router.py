"""Reusable statistics and cheap molecular features for learned routing."""
from __future__ import annotations

import numpy as np


def paired_bootstrap_mean(
    delta: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    max_chunk_cells: int = 2_000_000,
    rows: np.ndarray | None = None,
    block_rows: int | None = None,
) -> dict[str, object]:
    """Bootstrap a paired delta in chunks; with `rows` and `block_rows` resample whole row blocks (PCQM rows cluster by source; molecule resampling is ~3x too narrow)."""
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    if len(delta) == 0:
        raise ValueError("Cannot bootstrap an empty delta")
    method = f"block_rows_{block_rows}" if block_rows else "molecule"
    if n_bootstrap <= 0:
        return {"delta": float(delta.mean()), "ci95": None, "probability_better": None, "n_bootstrap": 0,
                "seed": int(seed), "ci_method": method}

    num, den = delta, np.ones(len(delta))
    if block_rows:
        inverse = np.unique(np.asarray(rows).reshape(-1) // int(block_rows), return_inverse=True)[1].reshape(-1)
        if inverse.max() + 1 < 10:
            raise ValueError(f"Fewer than 10 blocks of {block_rows} rows: block bootstrap is not defined")
        num, den = np.bincount(inverse, weights=delta), np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = max(1, min(n_bootstrap, max_chunk_cells // len(num)))
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        indices = rng.integers(0, len(num), size=(stop - start, len(num)))
        draws[start:stop] = num[indices].sum(axis=1) / den[indices].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"delta": float(delta.mean()), "ci95": [float(lo), float(hi)], "probability_better": float((draws < 0).mean()),
            "n_bootstrap": int(n_bootstrap), "seed": int(seed), "ci_method": method}


def block_bootstrap_widest(delta, rows, *, sizes=(1000, 2000, 5000), **kwargs) -> dict[str, object]:
    """Widest 95% interval over row-block sizes (the interval keeps growing with block size)."""
    if np.size(rows) != np.size(delta):
        raise ValueError("rows and delta differ in length")
    boots = {}
    for size in sizes:
        try:
            boots[size] = paired_bootstrap_mean(delta, rows=rows, block_rows=size, **kwargs)
        except ValueError:  # fewer than 10 blocks
            pass
    if not boots:  # fail closed: no interval, so no gate passes on a molecule-level one
        return {**paired_bootstrap_mean(delta, n_bootstrap=0), "ci_method": "block_unavailable"}
    out = dict(boots[min(boots)])
    if out["ci95"] is not None:
        out["ci95"] = [min(b["ci95"][0] for b in boots.values()), max(b["ci95"][1] for b in boots.values())]
    return {**out, "ci_method": "block_widest_" + "_".join(map(str, boots))}


def assert_block_folds(rows, fold, block_rows: int = 1000) -> None:
    """Raise if a row block spans two folds (random or interleaved folds leak near neighbours)."""
    order = np.argsort(np.asarray(rows).reshape(-1) // block_rows, kind="stable")
    block, fold = (np.asarray(rows).reshape(-1) // block_rows)[order], np.asarray(fold).reshape(-1)[order]
    if ((block[1:] == block[:-1]) & (fold[1:] != fold[:-1])).any():
        raise ValueError(f"A block of {block_rows} rows spans two folds; use whole-block folds")


def assert_disjoint_split(train_rows, eval_rows, gap: int = 1000, tail_start: int = 3_250_000) -> None:
    """Raise on overlap, tail-holdout rows, or evaluation rows within `gap` rows of a training row."""
    train, held = np.unique(np.asarray(train_rows, dtype=np.int64)), np.unique(np.asarray(eval_rows, dtype=np.int64))
    if max(train[-1], held[-1]) >= tail_start:
        raise ValueError("Tail holdout rows may not be used")
    i = np.searchsorted(train, held)
    near = np.minimum(abs(train[np.clip(i, 0, len(train) - 1)] - held), abs(train[np.clip(i - 1, 0, len(train) - 1)] - held))
    if near.min() < gap:
        raise ValueError(f"Evaluation rows are within {gap} rows of training rows (overlap or adjacency)")
