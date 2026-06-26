"""Preprocessing pipeline: raw RetailRocket events -> filtered, remapped, split sequences.

Pipeline order (decided 2026-06-26, see notebooks/02_preprocessing.ipynb for rationale):
    1. rename/sort raw events
    2. collapse_consecutive_duplicates  (dedup BEFORE filtering, so core-filter
       thresholds are computed on real behavioral signal, not duplicate-inflated counts)
    3. iterative_core_filter            (iterated to convergence, unlike notebook 01's
       single pass -- single-pass left items with <5 post-filter interactions uncaught)
    4. build_id_maps / apply_id_maps    (dense 0-indexed ids; item index 0 reserved as
       the padding/mask index for embedding-based models)
    5. build_sequences
    6. leave_last_2_out_split
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PAD_ITEM_IDX = 0


def load_raw_events(path) -> pd.DataFrame:
    events = pd.read_csv(path)
    events = events.rename(columns={"visitorid": "user_id", "itemid": "item_id"})
    events = events.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return events


def collapse_consecutive_duplicates(events: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where item_id repeats the immediately preceding interaction for the same user.

    Assumes events is already sorted by [user_id, timestamp].
    """
    prev_item = events.groupby("user_id")["item_id"].shift()
    prev_user = events["user_id"].shift()
    is_dup = (events["item_id"] == prev_item) & (events["user_id"] == prev_user)
    return events[~is_dup].reset_index(drop=True)


def iterative_core_filter(
    events: pd.DataFrame,
    min_item_interactions: int,
    min_user_interactions: int,
    max_iter: int = 20,
) -> tuple[pd.DataFrame, int]:
    """Alternately drop sub-threshold items and users until the filtered set is stable.

    A single pass (filter items, then users on the result) can leave items below
    min_item_interactions once their interactions are removed by the user filter.
    Iterating to convergence avoids that inconsistency.
    """
    df = events
    for i in range(max_iter):
        n0 = len(df)
        item_counts = df["item_id"].value_counts()
        df = df[df["item_id"].isin(item_counts[item_counts >= min_item_interactions].index)]
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_user_interactions].index)]
        if len(df) == n0:
            return df.reset_index(drop=True), i
    raise RuntimeError(f"core filter did not converge in {max_iter} iterations")


@dataclass
class IdMaps:
    item_to_idx: dict
    idx_to_item: dict
    user_to_idx: dict
    idx_to_user: dict

    @property
    def n_items(self) -> int:
        return len(self.item_to_idx)

    @property
    def n_users(self) -> int:
        return len(self.user_to_idx)


def build_id_maps(events: pd.DataFrame) -> IdMaps:
    """Dense 0-indexed remapping. item index 0 is reserved as the padding/mask index."""
    item_ids = sorted(events["item_id"].unique())
    item_to_idx = {raw: idx + 1 for idx, raw in enumerate(item_ids)}  # 0 reserved for padding
    idx_to_item = {idx: raw for raw, idx in item_to_idx.items()}

    user_ids = sorted(events["user_id"].unique())
    user_to_idx = {raw: idx for idx, raw in enumerate(user_ids)}
    idx_to_user = {idx: raw for raw, idx in user_to_idx.items()}

    return IdMaps(item_to_idx, idx_to_item, user_to_idx, idx_to_user)


def apply_id_maps(events: pd.DataFrame, id_maps: IdMaps) -> pd.DataFrame:
    df = events.copy()
    df["item_idx"] = df["item_id"].map(id_maps.item_to_idx)
    df["user_idx"] = df["user_id"].map(id_maps.user_to_idx)
    return df


def build_sequences(events: pd.DataFrame) -> pd.Series:
    """Per-user list of item_idx, sorted by timestamp. Assumes apply_id_maps has been run."""
    return (
        events.sort_values(["user_idx", "timestamp"])
        .groupby("user_idx")["item_idx"]
        .apply(list)
    )


@dataclass
class Split:
    train_seqs: dict       # user_idx -> list[item_idx], length n-2
    val_target: dict       # user_idx -> item_idx (seq[-2])
    test_target: dict      # user_idx -> item_idx (seq[-1])
    # val context == train_seqs; test context == train_seqs + [val_target]


def leave_last_2_out_split(sequences: pd.Series) -> Split:
    """Standard sequential-rec split: last item = test target, second-to-last = val target.

    Requires every sequence to have length >= 3 (enforced upstream by min_user_interactions=3),
    so train_seqs is never empty.
    """
    train_seqs, val_target, test_target = {}, {}, {}
    for user_idx, seq in sequences.items():
        assert len(seq) >= 3, f"user {user_idx} has sequence length {len(seq)} < 3"
        train_seqs[user_idx] = seq[:-2]
        val_target[user_idx] = seq[-2]
        test_target[user_idx] = seq[-1]
    return Split(train_seqs, val_target, test_target)


def truncate_context(context: list[int], k: int) -> list[int]:
    """Keep only the last k items of a context sequence (the moderator variable)."""
    if k is None:
        return context
    return context[-k:] if len(context) > k else context
