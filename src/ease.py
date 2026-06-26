"""EASE-R (Steck, 2019): closed-form linear item-item model.

B = I - P @ diag(1/diag(P)),  P = (G + lambda*I)^-1,  G = X^T X  (binary user-item Gram matrix)

The inverse is dense regardless of how sparse X is -- this is *why* the core-filter item floor
was raised to 15 in notebook 02 (catalog capped at 11,690 items => B is ~1.1GB dense float64,
inversion is a single ~1-2 min dense LU solve). Pad index 0 is excluded from the item space
entirely (it never appears in a real context) and re-inserted as -inf when scoring.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


class EASERRecommender:
    def __init__(self, reg_lambda: float = 200.0):
        self.reg_lambda = reg_lambda

    def fit(self, train_seqs: dict[int, list[int]], n_items: int) -> None:
        self.n_items_ = n_items
        n_users = len(train_seqs)

        rows, cols = [], []
        for row_idx, seq in enumerate(train_seqs.values()):
            for item in set(seq):
                rows.append(row_idx)
                cols.append(item - 1)  # item space is 0-indexed here, pad excluded
        data = np.ones(len(rows), dtype=np.float64)
        X = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices(n_items)] += self.reg_lambda
        P = np.linalg.inv(G)
        diag_P = np.diag(P)
        B = -P / diag_P[np.newaxis, :]
        np.fill_diagonal(B, 0.0)
        self.B_ = B

    def _context_matrix(self, contexts: list[list[int]]) -> sparse.csr_matrix:
        rows, cols = [], []
        for row_idx, ctx in enumerate(contexts):
            for item in set(ctx):
                rows.append(row_idx)
                cols.append(item - 1)
        data = np.ones(len(rows), dtype=np.float64)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(contexts), self.n_items_))

    def score(self, context: list[int]) -> np.ndarray:
        return self.score_batch([context])[0]

    def score_batch(self, contexts: list[list[int]]) -> np.ndarray:
        V = self._context_matrix(contexts)
        item_scores = V @ self.B_  # sparse (n, n_items) @ dense (n_items, n_items) -> dense (n, n_items)
        out = np.empty((len(contexts), self.n_items_ + 1), dtype=np.float64)
        out[:, 0] = -np.inf
        out[:, 1:] = item_scores
        return out
