from typing import Dict, Tuple
import numpy as np


def _safe_pca_2d(X: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA

    n_samples, n_features = X.shape
    if n_features >= 2 and n_samples >= 2:
        try:
            return PCA(n_components=2, random_state=42).fit_transform(X)
        except Exception:
            pass
    # Fallback simple 2D: first feature + zeros
    x0 = X[:, 0] if n_features >= 1 else np.zeros((n_samples,), dtype=float)
    x1 = X[:, 1] if n_features >= 2 else np.zeros((n_samples,), dtype=float)
    return np.column_stack([x0, x1])


def reduce_and_cluster(
    X: np.ndarray,
    umap_params: Dict,
    cluster_params: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = int(X.shape[0])

    # Dimensionality reduction
    if n_samples <= 3:
        embedding_2d = _safe_pca_2d(X)
    else:
        import umap

        # Guardrail: neighbors must be < n_samples
        n_neighbors = int(umap_params.get("n_neighbors", 30))
        n_neighbors = max(2, min(n_neighbors, n_samples - 1))
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=float(umap_params.get("min_dist", 0.1)),
            n_components=int(umap_params.get("n_components", 2)),
            metric=str(umap_params.get("metric", "cosine")),
            random_state=int(umap_params.get("seed", 42)) if "seed" in umap_params else None,
        )
        try:
            embedding_2d = reducer.fit_transform(X)
        except Exception:
            # If UMAP struggles (e.g., fully disconnected graph), fallback to PCA
            embedding_2d = _safe_pca_2d(X)

    # Clustering
    method = str(cluster_params.get("method", "hdbscan")).lower()
    if method == "hdbscan":
        # Fallback to k-means for tiny datasets where HDBSCAN is not meaningful
        hdbscan_params = cluster_params.get("hdbscan", {})
        min_cluster_size = int(hdbscan_params.get("min_cluster_size", 15))
        if n_samples < max(5, min_cluster_size):
            method = "kmeans"

    if method == "hdbscan":
        import hdbscan
        hdbscan_params = cluster_params.get("hdbscan", {})
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=int(hdbscan_params.get("min_cluster_size", 15)),
            min_samples=int(hdbscan_params.get("min_samples", 10)),
            cluster_selection_epsilon=float(hdbscan_params.get("cluster_selection_epsilon", 0.0)),
        )
        labels = clusterer.fit_predict(embedding_2d)
    else:
        from sklearn.cluster import KMeans
        k = int(cluster_params.get("kmeans_k", 2))
        k = max(1, min(k, n_samples))
        clusterer = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = clusterer.fit_predict(embedding_2d)

    return embedding_2d, labels
