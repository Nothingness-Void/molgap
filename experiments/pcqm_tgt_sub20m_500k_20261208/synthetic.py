"""Synthetic PCQM4Mv2-shaped cohorts for local mechanics checks (never used for any reported science)."""
import numpy as np

import sub20m_models  # noqa: F401  (path bootstrap)
from sidecar import SHARD_ROWS, Cohort  # noqa: F401

ATOM_RANGES = (119, 5, 12, 12, 10, 6, 6, 2, 2)  # ogb full_atom_feature_dims
BOND_RANGES = (5, 6, 2)


class SyntheticCohort(Cohort):
    """Random trees + ring closures, 3D random walks. Mean ~14.3 heavy atoms, max `max_atoms`, ~32 directed bonds."""

    def __init__(self, rows, seed=0, max_atoms=20, mean_atoms=14.3, role="train", invalid_every=0):
        rng = np.random.default_rng(seed)
        sizes = np.clip(rng.normal(mean_atoms, 2.8, rows).round(), 4, max_atoms).astype(np.int64)
        x, edges, bonds, pos, eptr = [], [], [], [], [0]
        for n in sizes:
            parent = np.array([rng.integers(0, k) for k in range(1, n)], dtype=np.int64)
            pairs = {(int(parent[k - 1]), k) for k in range(1, n)}
            for _ in range(max(1, n // 5)):
                a, b = sorted(rng.choice(n, 2, replace=False).tolist())
                pairs.add((a, b))
            both = np.array([(a, b) for a, b in sorted(pairs)] + [(b, a) for a, b in sorted(pairs)], dtype=np.int32).T
            edges.append(both)
            bonds.append(np.stack([rng.integers(0, r, both.shape[1]) for r in BOND_RANGES], 1).astype(np.int32))
            x.append(np.stack([rng.integers(0, r, n) for r in ATOM_RANGES], 1).astype(np.int32))
            pos.append(np.cumsum(rng.normal(0, 0.9, (n, 3)), 0).astype(np.float32))
            eptr.append(eptr[-1] + both.shape[1])
        self.x, self.edge, self.bond = np.concatenate(x), np.concatenate(edges, 1), np.concatenate(bonds)
        self.xptr, self.eptr = np.r_[0, sizes.cumsum()], np.asarray(eptr)
        self.pos = np.concatenate(pos)
        self.labels = rng.normal(6.0, 1.2, rows).astype(np.float32)
        self.valid = np.ones(rows, dtype=bool)
        if invalid_every:
            self.valid[::invalid_every] = False
        self.role, self.start, self.num_rows, self.alignment = role, 0 if role == "train" else 500_000, rows, {}
