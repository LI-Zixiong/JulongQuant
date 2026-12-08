"""The lazy-window loader must serve every torch model, not just the matrix arm.

``train_torch._build_dataloader`` returns a batch-level :class:`_BatchedLazyLoader`
whenever the dataset holds a ``LazyWindowArray``.  The dynamic-IC matrix only
trains DLinear, so without this test a change to that loader could silently break
iTransformer / PatchTST / TSMixer, which share the same builder and the same
``_train_one_epoch`` / ``_evaluate`` path.

Everything here is synthetic and small, so it runs in seconds and needs no panel.

Promoted 2026-09-13 from ``temp/dynamic_ic/v3/loader_model_matrix_check.py``; the
full-scale real-data equivalents (340-batch bit parity, per-epoch timing) live in
``scripts/check/check_lazy_loader_parity.py`` and
``mds/DYNAMIC_IC_V3_STAGE2.md`` section 5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiment.run_experiment import build_config  # noqa: E402
from src.data.dataset_builder import BuiltDataset  # noqa: E402
from src.data.lazy_sequence import LazyWindowArray, SharedFeatureStore  # noqa: E402
from src.experiment.model_factory import (  # noqa: E402
    build_experiment_model,
    get_model_params,
)
from src.train import train_torch as tt  # noqa: E402

N_FEATURES = 12
N_STOCKS = 40
ROWS_PER_STOCK = 40
BATCH = 128
SEED = 20240115
MODELS = ("dlinear", "itransformer", "patchtst", "tsmixer")

_BASE = build_config()


def _cfg(model_name: str):
    fields = {f.name: getattr(_BASE, f.name) for f in _BASE.__dataclass_fields__.values()}
    fields["feature_cols"] = tuple(f"F{i:03d}" for i in range(N_FEATURES))
    fields["model_names"] = (model_name,)
    return type(_BASE)(**fields)


def _make_data(seq_len: int) -> tuple[SharedFeatureStore, BuiltDataset, BuiltDataset]:
    rng = np.random.default_rng(SEED)
    stock_starts = np.arange(N_STOCKS, dtype=np.int64) * ROWS_PER_STOCK
    store = SharedFeatureStore(
        features=rng.standard_normal(
            (N_STOCKS * ROWS_PER_STOCK, N_FEATURES)).astype(np.float32),
        stock_starts=stock_starts,
        stock_ends=stock_starts + ROWS_PER_STOCK,
        feature_names=tuple(f"F{i:03d}" for i in range(N_FEATURES)),
        seq_len=seq_len,
    )
    per_stock = ROWS_PER_STOCK - seq_len + 1
    window_stock = np.repeat(np.arange(N_STOCKS, dtype=np.int64), per_stock)
    offsets = np.tile(np.arange(per_stock, dtype=np.int64), N_STOCKS)
    window_end = window_stock * ROWS_PER_STOCK + offsets + seq_len - 1

    y = rng.standard_normal(len(window_stock)).astype(np.float32)
    industry_id = (window_stock % 5).astype(np.int64)
    meta = pd.DataFrame({
        "date": pd.to_datetime("2024-01-01") + pd.to_timedelta(window_stock, unit="D"),
        "stock_id": [f"{i:06d}" for i in window_stock],
    })
    cut = int(len(window_stock) * 0.8)
    train_ds = BuiltDataset(
        X=LazyWindowArray(store, window_stock[:cut], window_end[:cut]),
        y=y[:cut], meta=meta.iloc[:cut].reset_index(drop=True),
        industry_id=industry_id[:cut],
    )
    valid_ds = BuiltDataset(
        X=LazyWindowArray(store, window_stock[cut:], window_end[cut:]),
        y=y[cut:], meta=meta.iloc[cut:].reset_index(drop=True),
        industry_id=industry_id[cut:],
    )
    return store, train_ds, valid_ds


def test_lazy_loader_is_used_for_lazy_window_arrays() -> None:
    _, train_ds, _ = _make_data(seq_len=20)
    loader = tt._build_dataloader(dataset=train_ds, batch_size=BATCH,
                                  shuffle=True, seed=SEED)
    assert type(loader).__name__ == "_BatchedLazyLoader"


@pytest.mark.parametrize("model_name", MODELS)
def test_every_torch_model_trains_and_evaluates_with_the_lazy_loader(
    model_name: str,
) -> None:
    cfg = _cfg(model_name)
    seq_len = int(get_model_params(model_name, cfg).get("seq_len", cfg.seq_len))
    _, train_ds, valid_ds = _make_data(seq_len)

    tt._set_torch_reproducible(SEED)
    model = build_experiment_model(
        model_name=model_name, seed=SEED, seq_len=seq_len,
        n_features=N_FEATURES, config=cfg,
    )
    crit = torch.nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_loader = tt._build_dataloader(dataset=train_ds, batch_size=BATCH,
                                        shuffle=True, seed=SEED)
    valid_loader = tt._build_dataloader(dataset=valid_ds, batch_size=BATCH,
                                        shuffle=False, seed=SEED)

    loss = float(tt._train_one_epoch(model, train_loader, opt, crit,
                                     torch.device("cpu")))
    assert np.isfinite(loss)

    valid_loss, _, y_pred, y_true = tt._evaluate(
        model, valid_loader, crit, torch.device("cpu"))
    assert np.isfinite(float(valid_loss))
    assert len(y_pred) == len(y_true) == len(valid_ds.y)
    assert np.isfinite(y_pred).all()


def test_batched_lazy_loader_keeps_the_last_partial_batch() -> None:
    """A dropped tail would silently shrink the training set every epoch."""
    _, train_ds, _ = _make_data(seq_len=20)
    n = len(train_ds.X)
    loader = tt._build_dataloader(dataset=train_ds, batch_size=BATCH,
                                  shuffle=False, seed=SEED)

    batches = list(loader)
    sizes = [int(b[0].shape[0]) for b in batches]

    assert len(loader) == (n + BATCH - 1) // BATCH == len(batches)
    assert sum(sizes) == n
    assert sizes[-1] == n - BATCH * (len(batches) - 1)
    assert all(b[0].dtype == torch.float32 for b in batches)
    assert all(b[0].shape[1:] == (20, N_FEATURES) for b in batches)


def test_batched_lazy_loader_shuffle_matches_torch_randperm() -> None:
    """``shuffle`` must reproduce ``RandomSampler``'s permutation exactly."""
    _, train_ds, _ = _make_data(seq_len=20)
    loader = tt._build_dataloader(dataset=train_ds, batch_size=BATCH,
                                  shuffle=True, seed=SEED)

    g = torch.Generator()
    g.manual_seed(SEED)
    expected = torch.randperm(len(train_ds.X), generator=g)

    got_rows = torch.cat([batch[0] for batch in loader], dim=0)
    want_rows = train_ds.X[expected.numpy()]
    assert torch.equal(got_rows, torch.from_numpy(want_rows))


def test_lazy_loader_accepts_industry_id_and_matches_per_sample_gather() -> None:
    """Batch indices must select exactly the windows the per-sample path did."""
    _, train_ds, _ = _make_data(seq_len=20)
    loader = tt._build_dataloader(dataset=train_ds, batch_size=BATCH,
                                  shuffle=False, seed=SEED)
    for start, (xt, yt, ind) in zip(range(0, len(train_ds.X), BATCH), loader):
        idx = np.arange(start, min(start + BATCH, len(train_ds.X)))
        expected = np.stack([train_ds.X[i] for i in idx])
        assert np.array_equal(xt.numpy(), expected)
        assert np.array_equal(yt.numpy().reshape(-1), np.asarray(train_ds.y)[idx])
        assert np.array_equal(ind.numpy(), np.asarray(train_ds.industry_id)[idx])
