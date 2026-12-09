"""Reusable statistics and cheap molecular features for learned routing."""
from __future__ import annotations

import numpy as np


class EmbeddingRouterFeatures:
    """PCA and prototype-distance features fitted without router-label leakage."""

    def __init__(
        self,
        n_components: int = 16,
        n_clusters: int = 64,
        max_reference_samples: int = 100_000,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.n_clusters = n_clusters
        self.max_reference_samples = max_reference_samples
        self.random_state = random_state

    def fit(
        self,
        h2_router_train: np.ndarray,
        h3_router_train: np.ndarray,
        h2_reference: np.ndarray,
        h3_reference: np.ndarray,
    ) -> "EmbeddingRouterFeatures":
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.decomposition import PCA

        h2_router_train = np.asarray(h2_router_train, dtype=np.float32)
        h3_router_train = np.asarray(h3_router_train, dtype=np.float32)
        h2_reference = np.asarray(h2_reference, dtype=np.float32)
        h3_reference = np.asarray(h3_reference, dtype=np.float32)
        self.pca_2d = PCA(
            n_components=self.n_components,
            svd_solver="randomized",
            random_state=self.random_state,
        ).fit(h2_router_train)
        self.pca_3d = PCA(
            n_components=self.n_components,
            svd_solver="randomized",
            random_state=self.random_state,
        ).fit(h3_router_train)

        rng = np.random.default_rng(self.random_state)
        n_reference = min(len(h2_reference), self.max_reference_samples)
        reference_idx = rng.choice(len(h2_reference), size=n_reference, replace=False)
        reference_2d = self.pca_2d.transform(h2_reference[reference_idx])
        reference_3d = self.pca_3d.transform(h3_reference[reference_idx])
        self.kmeans_2d = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=4096,
            n_init=3,
            random_state=self.random_state,
        ).fit(reference_2d)
        self.kmeans_3d = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=4096,
            n_init=3,
            random_state=self.random_state,
        ).fit(reference_3d)

        distance_2d = self.kmeans_2d.transform(reference_2d).min(axis=1)
        distance_3d = self.kmeans_3d.transform(reference_3d).min(axis=1)
        self.distance_p95_2d = float(np.quantile(distance_2d, 0.95))
        self.distance_p95_3d = float(np.quantile(distance_3d, 0.95))
        self.n_reference_fitted = int(n_reference)
        return self

    def transform(self, h2: np.ndarray, h3: np.ndarray) -> dict[str, np.ndarray]:
        h2 = np.asarray(h2, dtype=np.float32)
        h3 = np.asarray(h3, dtype=np.float32)
        z2 = self.pca_2d.transform(h2)
        z3 = self.pca_3d.transform(h3)
        distances_2d = self.kmeans_2d.transform(z2)
        distances_3d = self.kmeans_3d.transform(z3)
        nearest_2d = distances_2d.min(axis=1)
        nearest_3d = distances_3d.min(axis=1)
        result = {
            **{f"gps_pca_{i + 1:02d}": z2[:, i] for i in range(z2.shape[1])},
            **{f"schnet_pca_{i + 1:02d}": z3[:, i] for i in range(z3.shape[1])},
            "gps_embedding_norm": np.linalg.norm(h2, axis=1),
            "schnet_embedding_norm": np.linalg.norm(h3, axis=1),
            "gps_prototype_min_distance": nearest_2d,
            "gps_prototype_5mean_distance": np.partition(distances_2d, 4, axis=1)[:, :5].mean(axis=1),
            "gps_prototype_distance_ratio": nearest_2d / max(self.distance_p95_2d, 1e-12),
            "gps_prototype_over_p95": nearest_2d > self.distance_p95_2d,
            "schnet_prototype_min_distance": nearest_3d,
            "schnet_prototype_5mean_distance": np.partition(distances_3d, 4, axis=1)[:, :5].mean(axis=1),
            "schnet_prototype_distance_ratio": nearest_3d / max(self.distance_p95_3d, 1e-12),
            "schnet_prototype_over_p95": nearest_3d > self.distance_p95_3d,
        }
        return result

    def manifest(self) -> dict[str, object]:
        return {
            "n_components": int(self.n_components),
            "n_clusters": int(self.n_clusters),
            "n_reference_fitted": int(self.n_reference_fitted),
            "distance_p95_2d": float(self.distance_p95_2d),
            "distance_p95_3d": float(self.distance_p95_3d),
            "random_state": int(self.random_state),
        }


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
