"""Vector indexes and filtered search strategies (numpy only).

ExactIndex   brute-force inner product: slow but always right, used as ground truth
IVFIndex     k-means inverted file: scan only the `nprobe` closest clusters

Filtered search (vector query + metadata filter, e.g. weather == 'rain'):
  post_filter   ANN top (k * overfetch), then drop rows that fail the filter
  pre_filter    get matching ids from the warehouse, then exact search on just those
  filtered_ivf  walk clusters nearest-first, only score rows that pass the filter,
                keep probing until k results are found (or every cluster is scanned)
"""
import numpy as np


def _topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    if k == 0:
        return np.empty(0, dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


class ExactIndex:
    def __init__(self, emb: np.ndarray):
        self.emb = emb

    def search(self, q: np.ndarray, k: int, subset: np.ndarray = None) -> np.ndarray:
        if subset is None:
            return _topk(self.emb @ q, k)
        if len(subset) == 0:
            return subset
        return subset[_topk(self.emb[subset] @ q, k)]


def kmeans(x: np.ndarray, k: int, iters: int = 12, seed: int = 0, sample: int = 50_000):
    rng = np.random.default_rng(seed)
    xs = x[rng.choice(len(x), min(sample, len(x)), replace=False)]
    cent = xs[rng.choice(len(xs), k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(xs @ cent.T, axis=1)          # spherical k-means (unit vectors)
        for j in range(k):
            m = xs[assign == j]
            if len(m):
                c = m.sum(0)
                cent[j] = c / np.linalg.norm(c)
    return cent


class IVFIndex:
    def __init__(self, emb: np.ndarray, n_lists: int = 256, seed: int = 0):
        self.emb = emb
        self.centroids = kmeans(emb, n_lists, seed=seed)
        assign = np.empty(len(emb), dtype=np.int32)
        for i in range(0, len(emb), 50_000):              # chunked to bound memory
            assign[i:i + 50_000] = np.argmax(emb[i:i + 50_000] @ self.centroids.T, axis=1)
        order = np.argsort(assign, kind="stable")
        self.ids = order
        self.offsets = np.searchsorted(assign[order], np.arange(n_lists + 1))

    def _lists(self, q):
        return np.argsort(-(self.centroids @ q))

    def search(self, q: np.ndarray, k: int, nprobe: int = 8) -> np.ndarray:
        lists = self._lists(q)[:nprobe]
        cand = np.concatenate([self.ids[self.offsets[l]:self.offsets[l + 1]] for l in lists])
        return cand[_topk(self.emb[cand] @ q, k)]

    def search_filtered(self, q, k, allowed: np.ndarray, nprobe: int = 8, min_candidates: int = None):
        """allowed: boolean mask over all scenes. Probes lists nearest-first, scoring only
        rows that pass the filter, until at least `min_candidates` (default 4k) have been
        seen and `nprobe` lists probed."""
        min_candidates = 4 * k if min_candidates is None else min_candidates
        lists = self._lists(q)
        chosen, found, probed = [], 0, 0
        for l in lists:
            ids = self.ids[self.offsets[l]:self.offsets[l + 1]]
            ids = ids[allowed[ids]]
            chosen.append(ids)
            found += len(ids)
            probed += 1
            if probed >= nprobe and found >= min_candidates:
                break
        cand = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
        return cand[_topk(self.emb[cand] @ q, k)], probed


def post_filter(ivf: IVFIndex, q, k, allowed, nprobe=8, overfetch=10):
    got = ivf.search(q, k * overfetch, nprobe)
    return got[allowed[got]][:k]


def pre_filter(exact: ExactIndex, q, k, allowed_ids: np.ndarray):
    return exact.search(q, k, subset=allowed_ids)
