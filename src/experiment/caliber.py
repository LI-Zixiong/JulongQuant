"""统一实验口径（2026-12-02 起）：十年窗口 + 6/2/2 按交易日比例切分。

窗口 2016-11-20 ~ 2026-11-20，切分不写死日期，用 split_ratio (0.6, 0.2, 0.2) 由
交易日数量决定；start_date / end_date 负责把十年窗口钉住。

    2016-11-20 ──────── train 60% ────────┼── valid 20% ──┼── test 20% ── 2026-11-20

注意：5 日标签需要 5 个交易日结算，test 尾部的 IC 只能算到约 11-13；
净值/换手用 1 日收益，可以到 11-20。
"""

from __future__ import annotations

from dataclasses import replace

CALIBER_START = "2016-11-20"
CALIBER_END = "2026-11-20"
SPLIT_RATIO = (0.6, 0.2, 0.2)
END_DATE = "20261120"


def apply_caliber(config):
    """Return a copy of config pinned to the unified ten-year window."""
    return replace(
        config,
        start_date=CALIBER_START,
        end_date=END_DATE,
        date_boundaries=None,
        split_ratio=SPLIT_RATIO,
    )
