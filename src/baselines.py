"""Baseline recommenders. Each implements the harness interface used by evaluation.py:

    fit(train_seqs: dict[int, list[int]], n_items: int) -> None
    score(context: list[int]) -> np.ndarray of shape (n_items + 1,)   # index 0 = pad
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


class PopularityRecommender:
    """Context-independent: always scores items by raw training-set interaction frequency."""

    def fit(self, train_seqs: dict[int, list[int]], n_items: int) -> None:
        all_items = np.fromiter(
            (item for seq in train_seqs.values() for item in seq), dtype=np.int64
        )
        self.scores_ = np.bincount(all_items, minlength=n_items + 1).astype(np.float64)

    def score(self, context: list[int]) -> np.ndarray:
        return self.scores_

    def score_batch(self, contexts: list[list[int]]) -> np.ndarray:
        return np.tile(self.scores_, (len(contexts), 1))


class ItemKNNRecommender:
    """Binary cosine item-item KNN, computed via sparse matrix ops (no dense n_items^2 matrix).

    similarity_[i, j] = cosine(users who interacted with i, users who interacted with j),
    truncated to each item's top_n most similar neighbors and with the diagonal zeroed
    (an item is not its own neighbor). Scoring sums neighbor similarity over all items
    currently in the (possibly k-truncated) context -- a new context's score never requires
    refitting, which is what makes this usable for the truncation sweep.
    """

    def __init__(self, top_n: int = 100):
        self.top_n = top_n

    def fit(self, train_seqs: dict[int, list[int]], n_items: int) -> None:
        self.n_items_ = n_items
        n_users = len(train_seqs)

        rows, cols = [], []
        for row_idx, seq in enumerate(train_seqs.values()):
            for item in set(seq):  # binary presence per user
                rows.append(row_idx)
                cols.append(item)
        data = np.ones(len(rows), dtype=np.float64)
        X = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items + 1))

        co_occurrence = (X.T @ X).tocsr()
        norms = np.sqrt(np.asarray(co_occurrence.diagonal()).flatten())
        norms[norms == 0] = 1.0  # unused items (e.g. the padding index) -- avoid div by zero
        inv_norm = sparse.diags(1.0 / norms)
        similarity = (inv_norm @ co_occurrence @ inv_norm).tocsr()
        similarity.setdiag(0)
        similarity.eliminate_zeros()

        self.similarity_ = self._truncate_top_n(similarity, self.top_n)

    @staticmethod
    def _truncate_top_n(S: sparse.csr_matrix, top_n: int) -> sparse.csr_matrix:
        S = S.tocsr()
        data, indices, indptr = [], [], [0]
        for row in range(S.shape[0]):
            start, end = S.indptr[row], S.indptr[row + 1]
            row_data, row_idx = S.data[start:end], S.indices[start:end]
            if len(row_data) > top_n:
                keep = np.argpartition(row_data, -top_n)[-top_n:]
                row_data, row_idx = row_data[keep], row_idx[keep]
            order = np.argsort(row_idx)
            data.extend(row_data[order])
            indices.extend(row_idx[order])
            indptr.append(len(data))
        return sparse.csr_matrix((data, indices, indptr), shape=S.shape)

    def score(self, context: list[int]) -> np.ndarray:
        v = np.zeros(self.n_items_ + 1, dtype=np.float64)
        v[context] = 1.0
        return self.similarity_.T.dot(v)

    def score_batch(self, contexts: list[list[int]]) -> np.ndarray:
        rows, cols = [], []
        for row_idx, ctx in enumerate(contexts):
            for item in set(ctx):  # binary presence, matching score()'s v[context] = 1.0
                rows.append(row_idx)
                cols.append(item)
        data = np.ones(len(rows), dtype=np.float64)
        v_batch = sparse.csr_matrix((data, (rows, cols)), shape=(len(contexts), self.n_items_ + 1))
        return np.asarray((v_batch @ self.similarity_).todense())
