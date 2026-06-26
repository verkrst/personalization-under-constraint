"""Shared evaluation harness: Recall@K / NDCG@K under k-truncated inference contexts.

Models conform to a minimal interface (see baselines.py / ease.py / sequence_models.py):
    fit(train_seqs: dict[int, list[int]], n_items: int) -> None
    score(context: list[int]) -> np.ndarray of shape (n_items + 1,)        # index 0 = pad, ignored
    score_batch(contexts: list[list[int]]) -> np.ndarray (n_contexts, n_items + 1)   # optional

score_batch is optional but strongly recommended for anything that runs a forward pass (the
neural models): without it the harness falls back to one `score()` call per user, which for
~750k (user, k) evaluations across the deep models would mean ~750k unbatched forward passes.
With it, all users at a given k are scored in chunks of `batch_size` -- chunked rather than in
one giant batch, so a k=1/2 bucket of ~69k users doesn't try to materialize a single
69000 x n_items dense score matrix in memory.

Ranking is full-catalog (no negative sampling) -- with ~10-50k items this is cheap, and
sampled-metric bias is a known issue (Ferrari Dacrema et al., 2019; Krichene & Rendle, 2020).
Ties are broken with a small random perturbation (fixed seed) rather than implicitly by
item index, since e.g. the popularity baseline produces many exact score ties.

A user is only evaluated at truncation level k if their available context has length >= k,
so every evaluated user actually had their history truncated to exactly k items. This means
the evaluated population shrinks as k grows -- the "shrinking-eval-set" caveat noted in the
preprocessing notebook; usable-user counts per k should always be reported alongside metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import Split, truncate_context

PAD_ITEM_IDX = 0


def _context_and_target(split: Split, user_idx: int, target: str) -> tuple[list[int], int]:
    train_seq = split.train_seqs[user_idx]
    if target == "val":
        return train_seq, split.val_target[user_idx]
    return train_seq + [split.val_target[user_idx]], split.test_target[user_idx]


def _collect_eligible(
    split: Split, k: int | None, target: str, user_ids: list[int] | None = None
) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """k=None means "use each user's full available context, no truncation, no length filter" --
    the standard (non-eroded) condition, used for model selection / hyperparameter tuning.

    user_ids=None (default): the "natural" population at k -- every user whose context is long
    enough to truncate to exactly k (this is what makes the evaluated population shrink as k
    grows). user_ids=<explicit list>: a *fixed* population, e.g. "only users with full context
    length >= max(k_grid)" -- every one of them is by construction long enough for every k in
    the grid, so this isolates the truncation effect from the population-composition confound.
    """
    if target not in ("val", "test"):
        raise ValueError(f"target must be 'val' or 'test', got {target!r}")

    contexts, targets, used_ids = [], [], []
    candidates = split.train_seqs.keys() if user_ids is None else user_ids
    for user_idx in candidates:
        context, target_item = _context_and_target(split, user_idx, target)

        if k is not None and len(context) < k:
            if user_ids is not None:
                raise ValueError(
                    f"user {user_idx} has context length {len(context)} < k={k}, but was passed "
                    "explicitly as part of a fixed population -- the caller must guarantee every "
                    "listed user qualifies at every k in the grid."
                )
            continue  # natural population: not enough history to truncate to exactly k

        contexts.append(truncate_context(context, k))
        targets.append(target_item)
        used_ids.append(user_idx)
    return contexts, np.array(targets, dtype=np.int64), np.array(used_ids, dtype=np.int64)


def fixed_population(split: Split, min_len: int, target: str = "test") -> np.ndarray:
    """user_ids whose context (for the given target) has length >= min_len -- i.e. users who
    qualify at every k <= min_len. Pass min_len=max(k_grid) to get a population fixed across
    the whole truncation sweep."""
    ids = []
    for user_idx in split.train_seqs:
        context, _ = _context_and_target(split, user_idx, target)
        if len(context) >= min_len:
            ids.append(user_idx)
    return np.array(ids, dtype=np.int64)


def _ranks_for_batch(scores: np.ndarray, target_items: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized 1-indexed rank of each row's target item among all non-pad items."""
    noise = rng.uniform(0.0, 1e-9, size=scores.shape)
    perturbed = scores + noise
    perturbed[:, PAD_ITEM_IDX] = -np.inf
    target_scores = perturbed[np.arange(len(target_items)), target_items]
    return 1 + np.sum(perturbed > target_scores[:, None], axis=1)


def _metrics_from_ranks(ranks: np.ndarray, K_list: tuple[int, ...]) -> dict:
    result = {}
    for K in K_list:
        if len(ranks) == 0:
            result[f"recall@{K}"] = np.nan
            result[f"ndcg@{K}"] = np.nan
        else:
            hits = ranks <= K
            result[f"recall@{K}"] = float(np.mean(hits))
            result[f"ndcg@{K}"] = float(np.mean(np.where(hits, 1.0 / np.log2(ranks + 1), 0.0)))
    return result


def evaluate_at_k(
    recommender,
    split: Split,
    k: int | None,
    target: str = "test",
    K_list: tuple[int, ...] = (10, 20),
    seed: int = 0,
    batch_size: int = 2048,
    user_ids: list[int] | None = None,
) -> dict:
    """Evaluate `recommender` at truncation level k on the val or test split.

    target="val":  context = train_seqs[user]                      , target_item = val_target[user]
    target="test": context = train_seqs[user] + [val_target[user]] , target_item = test_target[user]
    user_ids: see _collect_eligible -- None for the natural (shrinking) population, or an
    explicit fixed list (e.g. from fixed_population()) for a population held constant across k.
    """
    contexts, target_items, _ = _collect_eligible(split, k, target, user_ids=user_ids)
    rng = np.random.default_rng(seed)
    has_batch = hasattr(recommender, "score_batch")

    n = len(contexts)
    ranks = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_contexts = contexts[start:end]
        if has_batch:
            scores = np.asarray(recommender.score_batch(batch_contexts))
        else:
            scores = np.stack([recommender.score(c) for c in batch_contexts])
        ranks[start:end] = _ranks_for_batch(scores, target_items[start:end], rng)

    result = {"k": k, "target": target, "n_users": n}
    result.update(_metrics_from_ranks(ranks, K_list))
    return result


def evaluate_per_user_at_k(
    recommender,
    split: Split,
    k: int,
    target: str = "test",
    K: int = 10,
    seed: int = 0,
    batch_size: int = 2048,
    user_ids: list[int] | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-user granularity version of evaluate_at_k, plus a top-K exposure tally computed in
    the same batched pass (the score matrix is already in memory; tallying which items land in
    each row's top-K is the only extra work).

    Returns:
        per_user_df: one row per evaluated user -- user_id, k, hit_at_10, recall_at_10, ndcg_at_10
                      ("recall_at_10" == "hit_at_10" here: with exactly one relevant item per
                      user, recall@K and hit-rate@K are the same quantity; both are kept since
                      the canonical hypothesis tests are framed in terms of hit_at_10).
        exposure_counts: np.ndarray (n_items + 1,) -- how many users' top-K list contained each
                      item index (index 0 / pad is always 0, never recommended).
    """
    contexts, target_items, used_ids = _collect_eligible(split, k, target, user_ids=user_ids)
    rng = np.random.default_rng(seed)
    has_batch = hasattr(recommender, "score_batch")

    n = len(contexts)
    ranks = np.empty(n, dtype=np.int64)
    exposure_counts = None
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_contexts = contexts[start:end]
        if has_batch:
            scores = np.asarray(recommender.score_batch(batch_contexts))
        else:
            scores = np.stack([recommender.score(c) for c in batch_contexts])

        ranks[start:end] = _ranks_for_batch(scores, target_items[start:end], rng)

        if exposure_counts is None:
            exposure_counts = np.zeros(scores.shape[1], dtype=np.int64)
        masked = scores.copy()
        masked[:, PAD_ITEM_IDX] = -np.inf
        top_k_idx = np.argpartition(-masked, K - 1, axis=1)[:, :K]  # order within top-K irrelevant for tallying
        exposure_counts += np.bincount(top_k_idx.reshape(-1), minlength=scores.shape[1])

    hit = (ranks <= K).astype(np.int64)
    ndcg = np.where(hit == 1, 1.0 / np.log2(ranks + 1), 0.0)
    per_user_df = pd.DataFrame({
        "user_id": used_ids,
        "k": k,
        "hit_at_10": hit,
        "recall_at_10": hit.astype(float),
        "ndcg_at_10": ndcg,
    })
    return per_user_df, exposure_counts


def evaluate_across_k(
    recommender,
    split: Split,
    k_grid: list[int],
    target: str = "test",
    K_list: tuple[int, ...] = (10, 20),
    seed: int = 0,
    batch_size: int = 2048,
) -> pd.DataFrame:
    rows = [
        evaluate_at_k(recommender, split, k, target=target, K_list=K_list, seed=seed, batch_size=batch_size)
        for k in k_grid
    ]
    return pd.DataFrame(rows)
