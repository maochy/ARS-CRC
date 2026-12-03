import math

import numpy as np
from matplotlib.figure import Figure
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from yellowbrick.cluster import KElbowVisualizer

def gaussian_affinity(similarity, *, pearson):
    x = np.asarray(similarity, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not len(x):
        raise ValueError("Expected a nonempty square similarity matrix")
    if not np.isfinite(x).all() or np.min(x) < -1.0000001 or np.max(x) > 1.0000001:
        raise ValueError("Similarities must be finite and between -1 and 1")
    if not np.allclose(x, x.T, atol=1e-7, rtol=0):
        raise ValueError("Similarity matrix must be symmetric")
    x = np.clip(x, -1, 1)
    if pearson:
        x = (1.0 + x) / 2.0
    np.fill_diagonal(x, 1)
    if len(x) == 1:
        return x
    pairs = x[np.triu_indices(len(x), 1)]
    mean = pairs.mean()
    q25, q75 = np.percentile(pairs, [25, 75])
    sigma = max(0.1, pairs.max() - mean, mean - pairs.min(), q75 - q25)
    return np.exp(-0.5 * ((1.0 - x) / sigma) ** 2)

def _clusters(affinity, count, seed):
    return SpectralClustering(n_clusters=count, affinity="precomputed",
                              assign_labels="kmeans", n_init=40, eigen_tol=1e-5,
                              random_state=seed).fit_predict(affinity)

def sctc(affinity, settings):
    n = len(affinity)
    if n < 3:
        return np.zeros(n, dtype=int)
    upper = min(n - 1, max(2, round(n * settings.cluster_max_fraction)))
    if upper <= 4:
        return _clusters(affinity, upper, settings.cluster_seed)
    inverse = 1.0 / np.sqrt(affinity.sum(axis=1))
    laplacian = -(inverse[:, None] * affinity * inverse[None, :])
    laplacian.flat[::n + 1] += 1
    start = np.random.RandomState(settings.cluster_seed).normal(size=n)
    _, projection = eigsh(laplacian, k=upper, which="SM", v0=start)
    figure = Figure()
    try:
        elbow = KElbowVisualizer(
            KMeans(init="random", n_init="auto", max_iter=1000, random_state=settings.cluster_seed),
            k=(2, upper), ax=figure.subplots(), timings=False
        ).fit(projection).elbow_value_
    finally:
        figure.clear()
    if elbow is None:
        return _clusters(affinity, upper, settings.cluster_seed)
    distance = np.maximum(0, 1 - affinity)
    np.fill_diagonal(distance, 0)
    best_score, best_labels = -np.inf, None
    for k in range(max(2, elbow - settings.cluster_radius), min(n - 1, elbow + settings.cluster_radius) + 1):
        labels = _clusters(affinity, k, settings.cluster_seed)
        if 1 < len(np.unique(labels)) < n:
            score = silhouette_score(distance, labels, metric="precomputed")
            if score > best_score:
                best_score, best_labels = score, labels
    return best_labels if best_labels is not None else _clusters(affinity, elbow, settings.cluster_seed)

def sqrt_quotas(sizes, budget):
    sizes = np.asarray(sizes, dtype=int)
    if np.any(sizes < 1) or not 0 <= budget <= int(sizes.sum()):
        raise ValueError("Invalid cluster capacities or budget")
    if budget < len(sizes):
        quotas = np.zeros(len(sizes), dtype=int)
        quotas[np.argsort(-sizes, kind="stable")[:budget]] = 1
        return quotas
    weights = np.sqrt(sizes)
    ideal = budget * weights / weights.sum()
    quotas = np.clip(np.floor(ideal).astype(int), 1, sizes)
    while quotas.sum() < budget:
        quotas[np.argmax(np.where(quotas < sizes, ideal - quotas, -np.inf))] += 1
    while quotas.sum() > budget:
        quotas[np.argmax(np.where(quotas > 1, quotas - ideal, -np.inf))] -= 1
    return quotas

def arstc(affinity, labels, budget, candidate_size, rng):
    clusters = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    quotas = sqrt_quotas([len(group) for group in clusters], budget)
    selected = []
    for items, quota in zip(clusters, quotas):
        if not quota:
            continue
        distances = 1.0 - affinity[np.ix_(items, items)]
        center = int(np.argmin(distances.sum(axis=1)))
        chosen = [center]
        remaining = np.delete(np.arange(len(items)), center)
        nearest = distances[:, center].copy()
        while len(chosen) < quota:
            candidates = rng.choice(remaining, candidate_size, replace=False) if len(remaining) > candidate_size else remaining
            winner = int(candidates[np.argmax(nearest[candidates])])
            chosen.append(winner)
            remaining = remaining[remaining != winner]
            np.minimum(nearest, distances[:, winner], out=nearest)
        selected.extend(items[chosen].tolist())
    return np.asarray(selected, dtype=int)

class ARSCRC:
    def __init__(self, semantic, structural, settings):
        if np.shape(semantic) != np.shape(structural):
            raise ValueError("Semantic and structural matrices must use the same test suite")
        self.settings = settings
        self.semantic = gaussian_affinity(semantic, pearson=True)
        self.structural = np.asarray(structural)
        self.labels = sctc(self.semantic, settings)

    def select(self, percent, seed):
        if not 0 < percent <= 100:
            raise ValueError("Budget percent must be in (0, 100]")
        theta = percent / 100
        n = len(self.semantic)
        final = round(n * theta)
        if final == 0 or final == n:
            return np.arange(final, dtype=int)
        first = min(n, max(final, round(n * theta * (3 - math.sqrt(theta)) / 2)))
        rng = np.random.RandomState(seed)
        subset = arstc(self.semantic, self.labels, first, self.settings.candidate_size, rng)
        structure = gaussian_affinity(self.structural[np.ix_(subset, subset)], pearson=False)
        labels = sctc(structure, self.settings)
        local = arstc(structure, labels, final, self.settings.candidate_size, rng)
        return subset[local]
