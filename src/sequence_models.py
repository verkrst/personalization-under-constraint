"""GRU4Rec (Hidasi et al., 2016) and SASRec (Kang & McAuley, 2018), hand-rolled in PyTorch.

Implemented directly rather than via RecBole: RecBole's built-in training/eval loop has no
notion of k-truncated inference contexts, which is the entire experimental variable in this
thesis. Re-deriving that inside RecBole's internals would cost more time than writing ~150
lines of plain PyTorch that plugs straight into the existing fit/score/score_batch harness.

MAX_LEN (default 50) is a *model-capacity* hyperparameter -- how much history the model is
ever trained to condition on -- and is independent of the k-truncation grid (max k=30), which
is the evaluation-time experimental variable. MAX_LEN > max(k_grid) so the model is never
asked, at any truncation level, to use more context than it saw during training.

Both models are trained with a single next-item objective (full softmax cross-entropy over the
catalog, not sampled negatives -- the catalog is small enough, ~11.7k items, that full softmax
is cheap and avoids known sampled-metric bias). Both use right-padding with pad index 0 and
mask padded positions out of the loss via ignore_index=0.

Training batches are length-bucketed (sorted by length, then chunked) rather than drawn as a
uniform random sample. Sequence length here is extremely skewed (median train length ~2-4,
but a long tail up to ~3.6k before capping at MAX_LEN) -- a uniform-random batch of any
reasonable size is then nearly guaranteed to contain at least one near-MAX_LEN outlier, which
forces the *entire* batch to pay for MAX_LEN-width compute and (B, T, n_items) intermediate
tensors. Bucketing keeps each batch's padding width close to its own contents' actual lengths;
only the batch *order* is shuffled each epoch, not the within-bucket composition. Measured
effect: this, plus dropping the unnecessary pack_padded_sequence round-trip in GRU4Rec (the
recurrence is causal, so padded steps after a row's true end can never affect the outputs we
actually read), cut wall-clock by roughly an order of magnitude at this dataset's scale.

Device: measured empirically (GRU4Rec, 2 epochs, identical settings) -- MPS took 212s vs CPU's
134s. At this model/dataset scale per-batch dispatch overhead dominates on MPS; there isn't
enough work per kernel launch to amortize it. CPU is therefore the default; MPS remains
available via `device="mps"` for anyone re-running this at a larger scale where it would pay off.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .evaluation import evaluate_at_k

MAX_LEN_DEFAULT = 50
PAD_ITEM_IDX = 0


def select_device(smoke_test_fn, prefer: str = "cpu") -> torch.device:
    """prefer="cpu" (default): use CPU directly -- faster than MPS at this model/dataset scale (see
    module docstring). prefer="mps": try MPS, falling back to CPU if unavailable or it errors on a
    real forward/backward pass."""
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        try:
            device = torch.device("mps")
            smoke_test_fn(device)
            return device
        except Exception as e:
            print(f"MPS smoke test failed ({e!r}); falling back to CPU")
    return torch.device("cpu")


def _build_training_pairs(train_seqs: dict[int, list[int]], max_len: int) -> list[tuple[list[int], list[int]]]:
    """input = seq[:-1], target = seq[1:], each capped to the most recent max_len+1 items.
    Sorted by length ascending, to support length-bucketed batching (see module docstring)."""
    pairs = []
    for seq in train_seqs.values():
        seq = seq[-(max_len + 1):]
        if len(seq) < 2:
            continue  # no next-item signal available from this user's train portion
        pairs.append((seq[:-1], seq[1:]))
    pairs.sort(key=lambda p: len(p[0]))
    return pairs


def _right_pad(seqs: list[list[int]], width: int) -> np.ndarray:
    out = np.full((len(seqs), width), PAD_ITEM_IDX, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out


def _train_loop(pairs, batch_size, epochs, seed, device, n_items, net, max_len) -> list[float]:
    """Shared length-bucketed training loop for both models. `net(input_ids) -> (B, T, V) logits`."""
    optimizer = torch.optim.Adam(net.parameters(), lr=net._lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ITEM_IDX)
    rng = np.random.default_rng(seed)

    n = len(pairs)
    batch_bounds = [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]

    net.train()
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(batch_bounds))
        epoch_loss, n_batches = 0.0, 0
        for bi in order:
            start, end = batch_bounds[bi]
            batch = pairs[start:end]
            inputs, targets = zip(*batch)
            width = max(len(s) for s in inputs)
            input_ids = torch.from_numpy(_right_pad(list(inputs), width)).to(device)
            target_ids = torch.from_numpy(_right_pad(list(targets), width)).to(device)

            logits = net(input_ids)
            loss = criterion(logits.reshape(-1, n_items + 1), target_ids.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))

    net.eval()
    return losses


def _train_loop_early_stopping(
    recommender, net, train_seqs, split, batch_size, max_epochs, patience, seed, device, n_items, max_len,
    val_user_ids=None,
) -> tuple[list[float], list[float], int]:
    """Same length-bucketed training as `_train_loop`, but stops once val NDCG@10 (full
    untruncated context, val target -- the standard, non-eroded tuning condition) hasn't
    improved for `patience` epochs, and rolls back to the best epoch's weights rather than
    returning whatever the last epoch happened to produce.

    `recommender` must be the wrapper instance whose `score_batch` reads `net`/`device` off
    itself (set here before each val eval) -- this lets us reuse `evaluate_at_k` unchanged
    instead of re-deriving a second scoring path just for the training loop.

    `val_user_ids`: scoring the *full* ~69k-user val population every single epoch costs
    several times more than the epoch's training step itself (measured empirically), which
    makes an 80-epoch cap on a 15-config random search impractically slow. Passing a fixed
    subsample here makes the per-epoch *stopping decision* cheap; callers should still score
    the returned (best-epoch) model against the full val population afterwards for the actual
    config-selection metric -- this subsample is a monitoring signal, not the reported number.
    """
    optimizer = torch.optim.Adam(net.parameters(), lr=net._lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ITEM_IDX)
    rng = np.random.default_rng(seed)

    pairs = _build_training_pairs(train_seqs, max_len)
    n = len(pairs)
    batch_bounds = [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]

    recommender.net_ = net
    recommender.device = device

    train_losses, val_ndcgs = [], []
    best_ndcg, best_epoch, best_state, epochs_since_best = -1.0, -1, None, 0

    for epoch in range(max_epochs):
        net.train()
        order = rng.permutation(len(batch_bounds))
        epoch_loss, n_batches = 0.0, 0
        for bi in order:
            start, end = batch_bounds[bi]
            batch = pairs[start:end]
            inputs, targets = zip(*batch)
            width = max(len(s) for s in inputs)
            input_ids = torch.from_numpy(_right_pad(list(inputs), width)).to(device)
            target_ids = torch.from_numpy(_right_pad(list(targets), width)).to(device)

            logits = net(input_ids)
            loss = criterion(logits.reshape(-1, n_items + 1), target_ids.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_losses.append(epoch_loss / max(n_batches, 1))

        net.eval()
        val_ndcg = evaluate_at_k(recommender, split, k=None, target="val", K_list=(10,),
                                  user_ids=val_user_ids)["ndcg@10"]
        val_ndcgs.append(val_ndcg)

        if val_ndcg > best_ndcg:
            best_ndcg, best_epoch, epochs_since_best = val_ndcg, epoch, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return train_losses, val_ndcgs, best_epoch


# --------------------------------------------------------------------------------------
# GRU4Rec
# --------------------------------------------------------------------------------------


class _GRU4RecNet(nn.Module):
    def __init__(self, n_items: int, embed_dim: int, hidden_dim: int, dropout: float, lr: float):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 1, embed_dim, padding_idx=PAD_ITEM_IDX)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, n_items + 1)
        self._lr = lr  # stashed here so _train_loop can build the optimizer generically

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # No pack_padded_sequence: the recurrence is causal, so padded steps after a row's
        # true end cannot affect outputs at or before that end -- the only positions we ever
        # read (loss is ignore_index-masked; inference gathers exactly the last real position).
        emb = self.embedding(input_ids)
        out, _ = self.gru(emb)
        return self.output(self.dropout(out))  # (B, T, V)


class GRU4RecRecommender:
    def __init__(
        self,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 10,
        max_len: int = MAX_LEN_DEFAULT,
        seed: int = 0,
        device: str = "cpu",
        patience: int | None = None,
    ):
        self.embed_dim, self.hidden_dim, self.dropout = embed_dim, hidden_dim, dropout
        self.lr, self.batch_size, self.epochs, self.max_len = lr, batch_size, epochs, max_len
        self.seed, self.device_pref, self.patience = seed, device, patience

    def fit(self, train_seqs: dict[int, list[int]], n_items: int, split=None, val_user_ids=None) -> None:
        """patience is None (default): fixed `epochs`-epoch training, unchanged from before.
        patience is set: early stopping on val NDCG@10 (full context, val target), up to
        `epochs` as the max-epoch cap -- requires `split` (for the per-epoch val eval)."""
        torch.manual_seed(self.seed)
        self.n_items_ = n_items
        net = _GRU4RecNet(n_items, self.embed_dim, self.hidden_dim, self.dropout, self.lr)

        def smoke_test(device):
            net.to(device)
            dummy = torch.zeros((2, 3), dtype=torch.long, device=device)
            loss = net(dummy).sum()
            loss.backward()
            net.zero_grad()

        self.device = select_device(smoke_test, prefer=self.device_pref)
        net.to(self.device)

        if self.patience is not None:
            assert split is not None, "early stopping (patience set) requires the full Split for val evaluation"
            self.train_losses_, self.val_ndcg_curve_, self.best_epoch_ = _train_loop_early_stopping(
                self, net, train_seqs, split, self.batch_size, self.epochs, self.patience,
                self.seed, self.device, n_items, self.max_len, val_user_ids=val_user_ids,
            )
        else:
            pairs = _build_training_pairs(train_seqs, self.max_len)
            self.train_losses_ = _train_loop(
                pairs, self.batch_size, self.epochs, self.seed, self.device, n_items, net, self.max_len
            )
        self.net_ = net

    @torch.no_grad()
    def score_batch(self, contexts: list[list[int]]) -> np.ndarray:
        contexts = [c[-self.max_len :] for c in contexts]
        lengths = [len(c) for c in contexts]
        width = max(lengths)
        input_ids = torch.from_numpy(_right_pad(contexts, width)).to(self.device)
        logits = self.net_(input_ids)  # (B, T, V)
        idx = torch.tensor(lengths, dtype=torch.int64) - 1
        last = logits[torch.arange(len(contexts)), idx, :]
        return last.cpu().numpy().astype(np.float64)

    def score(self, context: list[int]) -> np.ndarray:
        return self.score_batch([context])[0]


# --------------------------------------------------------------------------------------
# SASRec
# --------------------------------------------------------------------------------------


class _SASRecNet(nn.Module):
    def __init__(
        self, n_items: int, max_len: int, embed_dim: int, n_heads: int, n_blocks: int, dropout: float, lr: float
    ):
        super().__init__()
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=PAD_ITEM_IDX)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, activation="relu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_blocks)
        self.layernorm = nn.LayerNorm(embed_dim)
        self._lr = lr

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # T varies per call (length-bucketed training batches, or exactly k at eval time) and
        # is always <= self.max_len -- positions/masks are sized to T, not the full pos_emb table.
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        x = self.emb_dropout(self.item_emb(input_ids) + self.pos_emb(positions))

        pad_mask = input_ids == PAD_ITEM_IDX  # (B, T), True = ignore as key
        causal_mask = torch.triu(torch.ones(T, T, device=input_ids.device, dtype=torch.bool), diagonal=1)

        # an all-padded row would give a fully-masked attention row (NaNs) -- never happens here
        # since every training/scoring sequence has at least 1 real (non-pad) token.
        x = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        x = self.layernorm(x)
        return x @ self.item_emb.weight.T  # weight-tied output projection, (B, T, V)


class SASRecRecommender:
    def __init__(
        self,
        embed_dim: int = 64,
        n_heads: int = 2,
        n_blocks: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 10,
        max_len: int = MAX_LEN_DEFAULT,
        seed: int = 0,
        device: str = "cpu",
        patience: int | None = None,
    ):
        self.embed_dim, self.n_heads, self.n_blocks, self.dropout = embed_dim, n_heads, n_blocks, dropout
        self.lr, self.batch_size, self.epochs, self.max_len = lr, batch_size, epochs, max_len
        self.seed, self.device_pref, self.patience = seed, device, patience

    def fit(self, train_seqs: dict[int, list[int]], n_items: int, split=None, val_user_ids=None) -> None:
        """patience is None (default): fixed `epochs`-epoch training, unchanged from before.
        patience is set: early stopping on val NDCG@10 (full context, val target), up to
        `epochs` as the max-epoch cap -- requires `split` (for the per-epoch val eval)."""
        torch.manual_seed(self.seed)
        self.n_items_ = n_items
        net = _SASRecNet(n_items, self.max_len, self.embed_dim, self.n_heads, self.n_blocks, self.dropout, self.lr)

        def smoke_test(device):
            net.to(device)
            dummy = torch.zeros((2, 3), dtype=torch.long, device=device)
            loss = net(dummy).sum()
            loss.backward()
            net.zero_grad()

        self.device = select_device(smoke_test, prefer=self.device_pref)
        net.to(self.device)

        if self.patience is not None:
            assert split is not None, "early stopping (patience set) requires the full Split for val evaluation"
            self.train_losses_, self.val_ndcg_curve_, self.best_epoch_ = _train_loop_early_stopping(
                self, net, train_seqs, split, self.batch_size, self.epochs, self.patience,
                self.seed, self.device, n_items, self.max_len, val_user_ids=val_user_ids,
            )
        else:
            pairs = _build_training_pairs(train_seqs, self.max_len)
            self.train_losses_ = _train_loop(
                pairs, self.batch_size, self.epochs, self.seed, self.device, n_items, net, self.max_len
            )
        self.net_ = net

    @torch.no_grad()
    def score_batch(self, contexts: list[list[int]]) -> np.ndarray:
        contexts = [c[-self.max_len :] for c in contexts]
        lengths = [len(c) for c in contexts]
        width = max(lengths)
        input_ids = torch.from_numpy(_right_pad(contexts, width)).to(self.device)
        logits = self.net_(input_ids)  # (B, width, V)
        idx = torch.tensor(lengths, dtype=torch.int64) - 1
        last = logits[torch.arange(len(contexts)), idx, :]
        return last.cpu().numpy().astype(np.float64)

    def score(self, context: list[int]) -> np.ndarray:
        return self.score_batch([context])[0]
