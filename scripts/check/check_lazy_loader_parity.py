"""Bit-parity check: batch-level lazy loader vs the per-sample loader it replaced.

``train_torch._BatchedLazyLoader`` is an optimisation, so the only meaningful
acceptance test is "does it feed the model exactly the same thing?"  This runs
both loaders over a real fold split and compares **every** batch (X, y and
industry_id) with ``torch.equal``, plus the shuffle permutation, on real data at
the real batch size.

The per-sample path is reconstructed locally because it no longer exists in
``train_torch`` (its ``_LazySequenceTorchDataset`` was deleted with the change);
this file is therefore also the record of what the old path did.

Note the sharp edge this check exists for: bit-identical *data* does not imply a
bit-identical *training trajectory*.  Two equivalent pipelines allocate buffers
differently, the CPU matmul reduction order follows the buffer layout, and the
resulting last-place difference grows to ~1e-3 in the epoch loss.  So if you are
chasing an epoch-loss change after touching the loader, this is the check that
tells you whether the data moved.

    python -m scripts.check.check_lazy_loader_parity

Exit code is non-zero if any batch or the permutation differs.
"""
from __future__ import annotations


import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config.paths import checks_dir
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from scripts.experiment.run_walkforward import (  # noqa: E402
    PANEL,
    SEEDS,
    build_window_config,
    load_101_factors,
)
from src.data.lazy_sequence import build_lazy_sequence_splits_from_frames  # noqa: E402
from src.experiment.data import prepare_experiment_data  # noqa: E402
from src.experiment.model_factory import get_model_params  # noqa: E402
from src.train import train_torch as tt  # noqa: E402

GATE_ARM = "D101-G"
BATCH = 4096


class _OldPerSampleDataset(torch.utils.data.Dataset):
    """The per-sample path as it was before the batch-level loader."""

    def __init__(self, x, y, ind=None):
        self.x, self.y, self.ind = x, np.asarray(y), ind

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        xt = torch.as_tensor(self.x[i], dtype=torch.float32)
        yt = torch.as_tensor(self.y[i], dtype=torch.float32).reshape(1)
        if self.ind is not None:
            return xt, yt, torch.as_tensor(self.ind[i], dtype=torch.long)
        return xt, yt


def _old_loader(ds, *, shuffle: bool, seed: int):
    td = _OldPerSampleDataset(ds.X, ds.y, getattr(ds, "industry_id", None))
    if not shuffle:
        return DataLoader(td, batch_size=BATCH, shuffle=False)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(td, batch_size=BATCH,
                      sampler=torch.utils.data.RandomSampler(td, generator=g))


def _new_loader(ds, *, shuffle: bool, seed: int):
    return tt._build_dataloader(dataset=ds, batch_size=BATCH, shuffle=shuffle,
                                seed=seed)


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()[:16]


def _compare(a, b, *, shuffle: bool, seed: int) -> int:
    label = "shuffled" if shuffle else "sequential"
    old = _old_loader(a, shuffle=shuffle, seed=seed)
    new = _new_loader(b, shuffle=shuffle, seed=seed)
    n = 0
    for i, (bo, bn) in enumerate(zip(old, new)):
        if not (torch.equal(bo[0], bn[0]) and torch.equal(bo[1], bn[1])
                and len(bo) == len(bn)
                and (len(bo) < 3 or torch.equal(bo[2], bn[2]))):
            print(f"  FAIL [{label}] first divergence at batch {i}: "
                  f"X {_digest(bo[0])} vs {_digest(bn[0])}, "
                  f"shapes {tuple(bo[0].shape)} vs {tuple(bn[0].shape)}, "
                  f"max|dX|={float((bo[0] - bn[0]).abs().max()):.3e}")
            return i + 1
        n += 1
    print(f"  PASS [{label}] {n} batches bit-identical "
          f"(len()={len(old)}/{len(new)}, last batch {tuple(bo[0].shape)})")
    if shuffle:
        g1 = torch.Generator(); g1.manual_seed(seed)
        td = _OldPerSampleDataset(a.X, a.y, getattr(a, "industry_id", None))
        order_old = np.array(list(torch.utils.data.RandomSampler(td, generator=g1)))
        g2 = torch.Generator(); g2.manual_seed(seed)
        order_new = torch.randperm(len(a.X), generator=g2).numpy()
        same = np.array_equal(order_old, order_new)
        print(f"  {'PASS' if same else 'FAIL'} permutation identical: {same} "
              f"({len(order_old)} indices, head old={order_old[:6].tolist()} "
              f"new={order_new[:6].tolist()})")
        if not same:
            return n + 1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default=PANEL)
    ap.add_argument("--fold", default="W1")
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    args = ap.parse_args()

    torch.set_num_threads(max(1, (os.cpu_count() or 1) - 2))
    factors = load_101_factors(args.panel)
    cfg = build_window_config(
        GATE_ARM, args.seed, args.fold, factors=factors, panel_path=args.panel,
        out_root=str(checks_dir("loader_parity") / "runs"),
    )
    data = prepare_experiment_data(cfg)
    params = get_model_params("dlinear", cfg)
    seq_len = int(params["seq_len"])

    frames = []
    for df in (data.train_df, data.valid_df, data.test_df):
        df = df.copy()
        uniq = sorted(df["industry_sw"].dropna().astype(int).unique())
        mapping = {v: i + 1 for i, v in enumerate(uniq)}
        df["industry_id"] = (df["industry_sw"].fillna(-1).astype(int)
                             .map(mapping).fillna(0).astype("int64"))
        frames.append(df)
    train_data, valid_data, _ = build_lazy_sequence_splits_from_frames(
        train_df=frames[0], valid_df=frames[1], test_df=frames[2],
        feature_cols=list(factors), target_col=cfg.target_col, date_col=cfg.date_col,
        stock_col=cfg.stock_col, seq_len=seq_len,
        meta_cols=list(cfg.meta_cols) + ["industry_id"],
    )

    print(f"fold={args.fold} seed={args.seed} seq_len={seq_len} "
          f"features={len(factors)} batch={BATCH}")
    print(f"train windows {len(train_data.X):,} | valid windows {len(valid_data.X):,}")

    bad = _compare(train_data, train_data, shuffle=True, seed=args.seed)
    bad += _compare(valid_data, valid_data, shuffle=False, seed=args.seed)
    if bad:
        raise SystemExit("lazy loader parity FAILED")
    print("\nRESULT: lazy loader is bit-identical to the per-sample path")


if __name__ == "__main__":
    main()
