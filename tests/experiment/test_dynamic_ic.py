"""Gate tests for the V3 dynamic-IC factor gate (stage 1).

Every test is named after the numbered gate it discharges in
``mds/DYNAMIC_IC_V3_DESIGN_20260912.md`` section 5, so a stage-1 report can cite
``test_gateNN_*`` directly.  A test asserts only what it actually proves:
parity tolerances are explicit, and no test claims to have exercised a path it
did not exercise.

Run with:
    python -m pytest tests/experiment/test_dynamic_ic.py -v
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import ast

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.data.dataset_builder import PanelDatasetBuilder
from src.experiment.dynamic_ic import (
    FoldSpec,
    IMPLEMENTATION_VERSION,
    align_gate_to_rows,
    assert_gate_causality,
    build_shrink_only_gate,
    compute_factor_rank_ic,
    fit_factor_orientation,
    flat_date_counts,
    gate_cache_key,
    gate_fallback_reasons,
    latest_settled_source_date,
    load_gate_cache,
    orientation_train_dates,
    rolling_oriented_icir,
    save_gate_cache,
    trading_calendar,
)

FACTORS = ("FA", "FB", "FC")


# ---------------------------------------------------------------------------
# Fixtures and references
# ---------------------------------------------------------------------------


def _calendar(n: int = 60, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start, periods=n)).normalize()


def _ic_frame(
    cal: pd.DatetimeIndex,
    cols: tuple[str, ...] = FACTORS,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=-0.02, scale=0.10, size=(len(cal), len(cols)))
    return pd.DataFrame(data, index=cal, columns=list(cols))


def _panel(
    cal: pd.DatetimeIndex,
    stocks: list[str],
    factors: dict[str, float],
    label_scale: float = 0.01,
) -> pd.DataFrame:
    """Long panel whose label is a monotone function of the stock index."""
    rows = []
    for t_idx, date in enumerate(cal):
        for s_idx, stock in enumerate(stocks):
            rec = {"time": date, "stock_id": stock}
            for j, (col, weight) in enumerate(factors.items()):
                rec[col] = float(((s_idx * (j + 2)) % 7) - 3) * weight + 0.01 * t_idx
            rec["1d_next_raw"] = label_scale * (s_idx - len(stocks) / 2.0)
            rec["5d_next_raw"] = rec["1d_next_raw"] * 5.0
            rows.append(rec)
    return pd.DataFrame(rows)


def _naive_rolling(values: np.ndarray, window: int):
    """Explicit-loop reference for trailing mean / sample std / count."""
    m, k = values.shape
    mu = np.full((m, k), np.nan)
    sd = np.full((m, k), np.nan)
    ne = np.zeros((m, k), dtype=np.int64)
    for i in range(m):
        block = values[max(0, i - window + 1):i + 1, :]
        for j in range(k):
            w = block[:, j]
            w = w[np.isfinite(w)]
            ne[i, j] = w.size
            if w.size >= 1:
                mu[i, j] = float(np.mean(w))
            if w.size >= 2:
                sd[i, j] = float(np.std(w, ddof=1))
    return mu, sd, ne


def _roll(values: np.ndarray, window: int):
    """Rolling statistics through the public API, identity-mapped (H=0)."""
    cal = _calendar(len(values), start="2019-01-01")
    ic = pd.DataFrame(values, index=cal, columns=list(FACTORS))
    stats = rolling_oriented_icir(
        ic, {c: 1 for c in FACTORS}, calendar=cal, gate_dates=cal, window=window,
        min_eff_frac=0.0, label_horizon=0, signal_asof="after_close",
    )
    return stats.mu, stats.sigma, stats.n_eff


def _stats_for(
    ic: pd.DataFrame,
    orientation: dict[str, int],
    *,
    window: int = 252,
    min_eff_frac: float = 0.8,
    label_horizon: int = 1,
    signal_asof: str = "after_close",
    ic_std_eps: float = 1e-8,
):
    cal = pd.DatetimeIndex(ic.index)
    return rolling_oriented_icir(
        ic, orientation, calendar=cal, gate_dates=cal,
        window=window, min_eff_frac=min_eff_frac, ic_std_eps=ic_std_eps,
        label_horizon=label_horizon, signal_asof=signal_asof,
    )


def _fold(
    name: str = "W1",
    train: tuple[str, str] = ("2020-01-01", "2020-02-01"),
    valid: tuple[str, str] = ("2020-02-01", "2020-03-01"),
    test: tuple[str, str] = ("2020-03-01", "2020-04-01"),
    purge_days: int = 6,
) -> FoldSpec:
    return FoldSpec(
        name=name, train=train, valid=valid, test=test, purge_days=purge_days
    )


# ---------------------------------------------------------------------------
# Gate 1 —vectorised daily IC vs naive scipy.spearmanr
# ---------------------------------------------------------------------------


def test_gate01_rank_ic_matches_scipy_spearman_parity():
    cal = _calendar(25)
    stocks = [f"S{i:02d}" for i in range(40)]
    panel = _panel(cal, stocks, {"FA": 1.0, "FB": -0.5, "FC": 2.0})
    ic = compute_factor_rank_ic(
        panel, list(FACTORS), "1d_next_raw", min_cross_section_n=20
    )

    assert ic.shape == (len(cal), len(FACTORS))
    assert ic.notna().to_numpy().all(), "parity is vacuous if any cell is NaN"
    max_diff = 0.0
    compared = 0
    for date in cal:
        sub = panel[panel["time"] == date]
        for col in FACTORS:
            expected = spearmanr(
                sub[col].to_numpy(), sub["1d_next_raw"].to_numpy()
            ).statistic
            max_diff = max(max_diff, abs(float(ic.loc[date, col]) - expected))
            compared += 1
    assert compared == len(cal) * len(FACTORS)
    assert max_diff <= 1e-12, f"vectorised IC differs from scipy by {max_diff:.3e}"


def test_gate01_rank_ic_marks_flat_and_thin_cross_sections_nan():
    cal = _calendar(5)
    stocks = [f"S{i:02d}" for i in range(40)]
    panel = _panel(cal, stocks, {"FA": 1.0, "FB": -0.5})
    flat_date, thin_date = cal[2], cal[3]
    panel.loc[panel["time"] == flat_date, "FA"] = 1.0
    panel = panel[~((panel["time"] == thin_date) & (panel["stock_id"] > "S04"))]

    ic = compute_factor_rank_ic(
        panel, ["FA", "FB"], "1d_next_raw", min_cross_section_n=20
    )
    assert np.isnan(ic.loc[flat_date, "FA"])
    assert np.isnan(ic.loc[thin_date, "FA"])
    assert np.isfinite(ic.loc[cal[0], "FA"])


def test_gate01_rank_ic_index_is_the_full_calendar_including_label_tail():
    cal = _calendar(10)
    stocks = [f"S{i:02d}" for i in range(30)]
    panel = _panel(cal, stocks, {"FA": 1.0})
    panel.loc[panel["time"] == cal[-1], "1d_next_raw"] = np.nan

    ic = compute_factor_rank_ic(
        panel, ["FA"], "1d_next_raw", min_cross_section_n=10
    )
    assert list(ic.index) == list(cal), "the label-tail date must stay as NaN"
    assert np.isnan(ic.loc[cal[-1], "FA"])
    assert np.isfinite(ic.loc[cal[-2], "FA"])


# ---------------------------------------------------------------------------
# Gate 2 —rolling mean / std vs naive loop, explicit tolerance
# ---------------------------------------------------------------------------


def test_gate02_rolling_stats_match_naive_loop_with_explicit_tolerance():
    cal = _calendar(40)
    rng = np.random.default_rng(11)
    values = rng.normal(0.0, 0.15, size=(len(cal), len(FACTORS)))
    values[7, 1] = np.nan
    values[10:12, 2] = np.nan
    values[20, :] = np.nan

    mu, sd, ne = _roll(values, window=10)
    ref_mu, ref_sd, ref_ne = _naive_rolling(values, window=10)

    np.testing.assert_array_equal(ne.to_numpy(), ref_ne)
    np.testing.assert_allclose(
        mu.to_numpy(), ref_mu, rtol=1e-10, atol=1e-13, equal_nan=True
    )
    np.testing.assert_allclose(
        sd.to_numpy(), ref_sd, rtol=1e-9, atol=1e-12, equal_nan=True
    )


def test_gate02_window_counts_trading_days_not_ic_rows():
    cal = _calendar(20)
    values = np.ones((len(cal), len(FACTORS)))
    values[5, :] = np.nan
    values[6, :] = np.nan

    _, _, ne = _roll(values, window=10)
    assert int(ne.to_numpy()[4, 0]) == 5
    assert int(ne.to_numpy()[9, 0]) == 8
    assert int(ne.to_numpy()[19, 0]) == 10


def test_gate02_single_observation_window_has_nan_sigma():
    cal = _calendar(4)
    values = np.arange(len(cal) * len(FACTORS), dtype=float).reshape(len(cal), -1)
    mu, sd, ne = _roll(values, window=5)
    assert int(ne.to_numpy()[0, 0]) == 1
    assert np.isfinite(mu.to_numpy()[0, 0])
    assert np.isnan(sd.to_numpy()[0, 0])


# ---------------------------------------------------------------------------
# Gate 3 —NaN / constant / ties / short window / the two zero-variance branches
# ---------------------------------------------------------------------------


def test_gate03a_r1_zero_variance_negative_mean_yields_q_nan_and_g_one():
    """Approved rule R1: sigma == 0 short-circuits to NaN, never to a huge |q|."""
    cal = _calendar(30)
    ic = pd.DataFrame({"FA": np.full(len(cal), -0.03)}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=10, min_eff_frac=0.0)

    assert np.isnan(float(stats.q["FA"].iloc[-1])), "sigma == 0 must give NaN q"
    assert float(stats.sigma["FA"].iloc[-1]) == 0.0

    gate = build_shrink_only_gate(
        stats.q, stats.n_eff, min_eff=stats.min_eff,
        orientation=pd.DataFrame({"FA": np.ones(len(cal))}, index=cal),
    )
    assert float(gate["FA"].iloc[-1]) == 1.0

    r0_q = np.sqrt(252) * (-0.03) / 1e-8
    assert r0_q < -1e6, "R0 would saturate to the floor; R1 is the approved branch"


def test_gate03b_positive_sigma_uses_the_eps_floor_and_stays_finite():
    cal = _calendar(20)
    values = np.zeros(len(cal))
    values[-3] = 3e-11
    values[-2] = 1e-11
    values[-1] = 0.0
    ic = pd.DataFrame({"FA": values}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=3, min_eff_frac=0.0, ic_std_eps=1e-8)

    mu = float(stats.mu["FA"].iloc[-1])
    sd = float(stats.sigma["FA"].iloc[-1])
    assert 0.0 < sd < 1e-8, "sigma must be positive but below the eps floor"

    q = float(stats.q["FA"].iloc[-1])
    assert q == pytest.approx(np.sqrt(252) * mu / 1e-8, rel=1e-12)
    assert q != pytest.approx(np.sqrt(252) * mu / sd, rel=1e-6)
    assert abs(np.sqrt(252) * 0.02 / 1e-8) > 1e6, "eps never applies to sigma == 0"


def test_gate03c_flat_cross_section_has_no_rank_ic_and_nan_rows_leave_n_eff():
    cal = _calendar(12)
    stocks = [f"S{i:02d}" for i in range(20)]
    panel = _panel(cal, stocks, {"FA": 1.0})
    ties = cal[4]
    panel.loc[panel["time"] == ties, "FA"] = 2.0

    ic = compute_factor_rank_ic(panel, ["FA"], "1d_next_raw", min_cross_section_n=10)
    assert np.isnan(ic.loc[ties, "FA"]), "constant cross-section has no rank IC"
    assert np.isfinite(ic.loc[cal[0], "FA"])

    with_nan = ic.copy()
    with_nan.loc[cal[1], "FA"] = np.nan
    stats = _stats_for(with_nan, {"FA": 1}, window=5, min_eff_frac=0.0)
    # gate[cal[3]] uses settled = cal[2] -> window cal[0..2] = 2 finite values.
    assert int(stats.n_eff["FA"].iloc[3]) == 2
    assert np.isfinite(float(stats.mu["FA"].iloc[3]))


def test_gate03d_short_window_leaves_q_nan_while_mu_is_finite():
    cal = _calendar(6)
    ic = pd.DataFrame({"FA": np.linspace(-0.1, 0.1, len(cal))}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=5, min_eff_frac=0.0)
    # gate[cal[1]] uses settled = cal[0]: a single observation.
    assert int(stats.n_eff["FA"].iloc[1]) == 1
    assert np.isnan(float(stats.sigma["FA"].iloc[1]))
    assert np.isnan(float(stats.q["FA"].iloc[1]))
    assert np.isfinite(float(stats.mu["FA"].iloc[-1]))
    assert np.isfinite(float(stats.sigma["FA"].iloc[-1]))
    assert np.isfinite(float(stats.q["FA"].iloc[-1]))


# ---------------------------------------------------------------------------
# Gate 4 —calendar gaps and suspension days
# ---------------------------------------------------------------------------


def test_gate04_calendar_gaps_keep_the_date_and_do_not_shift_windows():
    cal = _calendar(12)
    stocks = [f"S{i:02d}" for i in range(30)]
    panel = _panel(cal, stocks, {"FA": 1.0})
    suspended = cal[5]
    panel = panel[panel["time"] != suspended].reset_index(drop=True)

    # A date with no rows at all is still a trading day: the caller supplies the
    # calendar, so the gate keeps that slot instead of shifting later rows.
    ic = compute_factor_rank_ic(
        panel, ["FA"], "1d_next_raw", min_cross_section_n=10, calendar=cal
    )
    assert len(ic) == len(cal)
    assert suspended in ic.index
    assert np.isnan(ic.loc[suspended, "FA"])

    stats = _stats_for(ic, {"FA": 1}, window=4, min_eff_frac=0.0)
    assert int(stats.n_eff["FA"].iloc[6]) == 3


def test_gate04_panel_derived_calendar_omits_dates_with_no_rows_at_all():
    """Without a supplied calendar the panel can only report the dates it has."""
    cal = _calendar(12)
    stocks = [f"S{i:02d}" for i in range(30)]
    panel = _panel(cal, stocks, {"FA": 1.0})
    suspended = cal[5]
    panel = panel[panel["time"] != suspended].reset_index(drop=True)

    ic = compute_factor_rank_ic(panel, ["FA"], "1d_next_raw", min_cross_section_n=10)
    assert len(ic) == len(cal) - 1
    assert suspended not in ic.index


def test_gate04_flat_date_counts_separates_causes():
    cal = _calendar(6)
    stocks = [f"S{i:02d}" for i in range(30)]
    panel = _panel(cal, stocks, {"FA": 1.0, "FB": 1.0})
    panel.loc[panel["time"] == cal[1], "FA"] = 3.0
    panel.loc[panel["time"] == cal[2], "FB"] = np.nan
    panel = panel[panel["time"] != cal[3]].reset_index(drop=True)

    counts = flat_date_counts(panel, ["FA", "FB"], min_cross_section_n=10, calendar=cal)
    fa = counts[counts["factor"] == "FA"].iloc[0]
    fb = counts[counts["factor"] == "FB"].iloc[0]
    assert int(fa["flat_dates"]) == 1
    assert int(fa["missing_dates"]) == 1
    assert int(fb["all_nan_dates"]) == 1
    assert int(fb["flat_dates"]) == 0

    without_calendar = flat_date_counts(panel, ["FA"], min_cross_section_n=10)
    assert int(without_calendar["missing_dates"].iloc[0]) == 0


# ---------------------------------------------------------------------------
# Gate 5 —H in {1, 5} x {before_close, after_close}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 5])
@pytest.mark.parametrize("asof", ["after_close", "before_close"])
def test_gate05_settled_source_date_table(horizon: int, asof: str):
    cal = _calendar(30)
    settled = latest_settled_source_date(cal, horizon, asof, cal)
    extra = 1 if asof == "before_close" else 0
    for i in range(len(cal)):
        want_pos = i - horizon - extra
        if want_pos < 0:
            assert pd.isna(settled.iloc[i])
        else:
            assert settled.iloc[i] == cal[want_pos]


def test_gate05_before_close_retires_one_extra_trading_day():
    cal = _calendar(10)
    after = latest_settled_source_date(cal, 1, "after_close", cal)
    before = latest_settled_source_date(cal, 1, "before_close", cal)
    assert after.iloc[-1] == cal[-2]
    assert before.iloc[-1] == cal[-3]


def test_gate05_rejects_unknown_asof_and_off_calendar_dates():
    cal = _calendar(10)
    with pytest.raises(ValueError, match="signal_asof"):
        latest_settled_source_date(cal, 1, "at_close", cal)
    off = pd.DatetimeIndex([pd.Timestamp("2019-12-25")])
    with pytest.raises(ValueError, match="not on the trading calendar"):
        latest_settled_source_date(off, 1, "after_close", cal)


# ---------------------------------------------------------------------------
# Gate 6 —orientation may only see the fold's train segment
# ---------------------------------------------------------------------------


def test_gate06_orientation_window_is_train_only_and_purged():
    cal = _calendar(60)
    fold = _fold()
    dates = orientation_train_dates(fold, cal, label_horizon=1)

    assert dates.min() >= pd.Timestamp(fold.train[0])
    assert dates.max() < pd.Timestamp(fold.train[1])
    unpurged = cal[
        (cal >= pd.Timestamp(fold.train[0])) & (cal < pd.Timestamp(fold.train[1]))
    ]
    assert len(dates) == len(unpurged) - fold.purge_days
    assert all(d < pd.Timestamp(fold.valid[0]) for d in dates)


def test_gate06_orientation_equals_manual_train_mean_and_ignores_valid_test():
    cal = _calendar(60)
    ic = _ic_frame(cal)
    fold = _fold()
    orientation = fit_factor_orientation(
        ic, {"W1": fold}, calendar=cal, eps=0.002, label_horizon=1
    )["W1"]

    train_dates = orientation_train_dates(fold, cal, label_horizon=1)
    for col in ic.columns:
        mean_ic = float(ic.reindex(train_dates)[col].mean())
        want = 0 if abs(mean_ic) < 0.002 else (1 if mean_ic > 0 else -1)
        assert orientation[col] == want

    poisoned = ic.copy()
    poisoned.loc[poisoned.index >= pd.Timestamp(fold.valid[0]), :] = 99.0
    again = fit_factor_orientation(
        poisoned, {"W1": fold}, calendar=cal, eps=0.002, label_horizon=1
    )["W1"]
    assert again == orientation


def test_gate06_purge_smaller_than_horizon_raises():
    cal = _calendar(60)
    with pytest.raises(ValueError, match="purge_days"):
        orientation_train_dates(
            _fold(purge_days=0), cal, label_horizon=5
        )


def test_gate06_overlapping_fold_boundaries_raise():
    with pytest.raises(ValueError, match="train_start"):
        _fold(valid=("2020-01-15", "2020-03-01"))


def test_gate06_factor_missing_from_orientation_raises():
    cal = _calendar(30)
    ic = _ic_frame(cal, cols=("FA", "FB"))
    with pytest.raises(ValueError, match="orientation missing for factor"):
        rolling_oriented_icir(
            ic, {"FA": 1}, calendar=cal, gate_dates=cal, window=5
        )


def test_gate06_orientation_covers_only_the_requested_factors():
    cal = _calendar(60)
    ic = _ic_frame(cal)
    orientation = fit_factor_orientation(
        ic[["FA"]], {"W1": _fold()}, calendar=cal, eps=0.002
    )["W1"]
    assert set(orientation) == {"FA"}


# ---------------------------------------------------------------------------
# Gate 7 —label-end assertion on every gate date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [1, 5])
@pytest.mark.parametrize("asof", ["after_close", "before_close"])
def test_gate07_causality_assertion_passes_for_correctly_built_gates(
    horizon: int, asof: str
):
    cal = _calendar(40)
    ic = _ic_frame(cal)
    stats = _stats_for(
        ic, {c: 1 for c in FACTORS}, window=10,
        label_horizon=horizon, signal_asof=asof,
    )
    gate = build_shrink_only_gate(stats.q, stats.n_eff, min_eff=stats.min_eff)
    assert_gate_causality(
        gate, ic.index, calendar=cal,
        label_horizon=horizon, signal_asof=asof,
    )


def test_gate07_gate_index_must_equal_the_ic_calendar():
    cal = _calendar(20)
    ic = _ic_frame(cal)
    stats = _stats_for(ic, {c: 1 for c in FACTORS}, window=5)
    gate = build_shrink_only_gate(stats.q, stats.n_eff, min_eff=stats.min_eff)

    with pytest.raises(ValueError, match="must equal the trading calendar"):
        assert_gate_causality(
            gate, ic.index[:-1], calendar=cal,
            label_horizon=1, signal_asof="after_close",
        )


def test_gate07_off_calendar_gate_date_is_rejected():
    cal = _calendar(20)
    ic = _ic_frame(cal)
    stats = _stats_for(ic, {c: 1 for c in FACTORS}, window=5)
    gate = build_shrink_only_gate(stats.q, stats.n_eff, min_eff=stats.min_eff)
    broken = gate.copy()
    broken.index = pd.DatetimeIndex(broken.index) + pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="not on the trading calendar"):
        assert_gate_causality(
            broken, ic.index, calendar=cal,
            label_horizon=1, signal_asof="after_close",
        )


# ---------------------------------------------------------------------------
# Gate 8 —every sequence timestep carries the gate of its own date
# ---------------------------------------------------------------------------


def test_gate08_sequence_timesteps_use_their_own_gate():
    cal = _calendar(12)
    raw = pd.DataFrame({
        "time": cal,
        "stock_id": "S01",
        "FA": np.arange(len(cal), dtype=float) + 1.0,
        "target": np.arange(len(cal), dtype=float),
    })
    gate = pd.DataFrame({"FA": np.linspace(0.5, 1.0, len(cal))}, index=cal)

    seq_len = 3
    builder = PanelDatasetBuilder(
        feature_cols=["FA"], target_col="target", date_col="time",
        stock_col="stock_id", seq_len=seq_len, meta_cols=["time"],
    )

    plain = builder.build_sequence_dataset(raw.copy())
    gated = builder.build_sequence_dataset(
        align_gate_to_rows(raw.copy(), gate, date_col="time")
    )
    assert plain.X.shape[0] == gated.X.shape[0] == len(cal) - seq_len + 1

    for i in range(plain.X.shape[0]):
        end_date = pd.Timestamp(plain.meta["time"][i])
        end_pos = list(cal).index(end_date)
        for k in range(seq_len):
            step_date = cal[end_pos - seq_len + 1 + k]
            want = float(raw.loc[raw["time"] == step_date, "FA"].iloc[0]) * float(
                gate.loc[step_date, "FA"]
            )
            assert gated.X[i, k, 0] == pytest.approx(want, rel=0, abs=0)

    window_end_gate = float(gate["FA"].iloc[-1])
    assert gated.X[0, 0, 0] != pytest.approx(
        plain.X[0, 0, 0] * window_end_gate, rel=1e-12
    ), "the first timestep must not be scaled by the window-end gate"


# ---------------------------------------------------------------------------
# Gate 9 —model_feature_signs == {} adds no transformation of its own
# ---------------------------------------------------------------------------


def test_gate09_empty_feature_signs_is_a_noop_and_the_gate_is_the_only_change():
    from src.experiment.config import ExperimentConfig
    from src.experiment.runner import _apply_feature_signs

    cfg = ExperimentConfig(model_feature_signs={})
    cal = _calendar(6)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal),
        "FA": np.arange(len(cal), dtype=float),
    })
    before = frame.copy()
    returned = _apply_feature_signs(frame, "dlinear", cfg)
    assert returned is frame
    pd.testing.assert_frame_equal(frame, before, check_exact=True)

    gate = pd.DataFrame({"FA": np.linspace(0.4, 0.9, len(cal))}, index=cal)
    gated = align_gate_to_rows(frame.copy(), gate, date_col="time")
    np.testing.assert_array_equal(
        gated["FA"].to_numpy(), before["FA"].to_numpy() * gate["FA"].to_numpy()
    )


def test_gate09_dataset_builder_does_not_rescale_features():
    cal = _calendar(8)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal),
        "FA": np.arange(len(cal), dtype=float) * 3.0 + 2.0,
        "target": np.arange(len(cal), dtype=float),
    })
    builder = PanelDatasetBuilder(
        feature_cols=["FA"], target_col="target", date_col="time",
        stock_col="stock_id", seq_len=2, meta_cols=["time"],
    )
    built = builder.build_tabular_dataset(frame)
    np.testing.assert_array_equal(built.X[:, 0], frame["FA"].to_numpy())


# ---------------------------------------------------------------------------
# Gate 10 —an all-ones gate is the identity, through four layers
# ---------------------------------------------------------------------------


def test_gate10_all_ones_gate_is_identity_across_four_layers():
    from src.backtest.engine import run_backtest
    from src.backtest.portfolio import PortfolioConfig
    from src.models.lightgbm_model import LightGBMConfig, build_lightgbm_model
    from src.utils.seed import set_seed

    cal = _calendar(40)
    stocks = [f"S{i:02d}" for i in range(25)]
    raw = _panel(cal, stocks, {"FA": 1.0, "FB": -1.5}, label_scale=0.02)
    raw["ret_daily"] = raw["1d_next_raw"]

    ones = pd.DataFrame(
        {"FA": np.ones(len(cal)), "FB": np.ones(len(cal))}, index=cal
    )

    # Layer 1 —the gate matrix itself.
    assert (ones.to_numpy() == 1.0).all()
    all_fallback = build_shrink_only_gate(
        pd.DataFrame(np.nan, index=cal, columns=["FA", "FB"]),
        pd.DataFrame(0, index=cal, columns=["FA", "FB"]),
        min_eff=1,
    )
    assert (all_fallback.to_numpy() == 1.0).all()

    # Layer 2 —the model input tensor, bit for bit.
    gated_frame = align_gate_to_rows(raw.copy(), ones, date_col="time")
    pd.testing.assert_frame_equal(gated_frame, raw, check_exact=True)

    builder = PanelDatasetBuilder(
        feature_cols=["FA", "FB"], target_col="5d_next_raw", date_col="time",
        stock_col="stock_id", seq_len=1, meta_cols=["time", "stock_id"],
    )
    plain_ds = builder.build_tabular_dataset(raw)
    gated_ds = builder.build_tabular_dataset(gated_frame)
    np.testing.assert_array_equal(gated_ds.X, plain_ds.X)
    np.testing.assert_array_equal(gated_ds.y, plain_ds.y)

    # Layer 3 —predictions from identically fitted, identically seeded models.
    def fit_predict(dataset) -> np.ndarray:
        set_seed(123)
        model = build_lightgbm_model(
            LightGBMConfig(
                n_estimators=7, learning_rate=0.1, num_leaves=7,
                subsample=1.0, subsample_freq=0, colsample_bytree=1.0,
                n_jobs=1, random_state=123, early_stopping_rounds=None,
            )
        )
        model.fit(dataset.X, dataset.y)
        return model.predict(dataset.X)

    plain_pred = fit_predict(plain_ds)
    gated_pred = fit_predict(gated_ds)
    np.testing.assert_array_equal(gated_pred, plain_pred)

    # Layer 4 —backtest NAV and summary.
    pred_df = pd.DataFrame({
        "date": plain_ds.meta["time"].to_numpy(),
        "stock_id": plain_ds.meta["stock_id"].to_numpy(),
        "y_pred": plain_pred,
    })
    returns_df = raw.rename(columns={"time": "date"})[["date", "stock_id", "ret_daily"]]
    portfolio = PortfolioConfig(strategy="top_n", top_n=5)

    base = run_backtest(pred_df, returns_df, portfolio, return_col="ret_daily")
    twin = run_backtest(
        pred_df.assign(y_pred=gated_pred), returns_df, portfolio,
        return_col="ret_daily",
    )
    np.testing.assert_array_equal(
        base["daily_nav"].to_numpy(), twin["daily_nav"].to_numpy()
    )
    assert base["summary"] == twin["summary"]


# ---------------------------------------------------------------------------
# Gate 11 / 12 / 13 —isolation, single application, no re-standardisation
# ---------------------------------------------------------------------------


def test_gate11_align_gate_to_rows_touches_only_the_frame_it_is_given():
    cal = _calendar(6)
    base = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal),
        "FA": np.arange(len(cal), dtype=float),
    })
    a, b = base.copy(), base.copy()
    gate = pd.DataFrame({"FA": np.linspace(0.3, 0.9, len(cal))}, index=cal)

    returned = align_gate_to_rows(a, gate, date_col="time")
    assert returned is a, "in-place contract: callers must own frame isolation"
    pd.testing.assert_frame_equal(b, base, check_exact=True)
    assert not a["FA"].equals(base["FA"])


def test_gate12_gate_is_applied_once_not_twice():
    cal = _calendar(6)
    raw = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal),
        "FA": np.arange(1, len(cal) + 1, dtype=float),
    })
    gate = pd.DataFrame({"FA": np.full(len(cal), 0.5)}, index=cal)

    once = align_gate_to_rows(raw.copy(), gate, date_col="time")
    np.testing.assert_array_equal(once["FA"].to_numpy(), raw["FA"].to_numpy() * 0.5)
    twice = align_gate_to_rows(once.copy(), gate, date_col="time")
    np.testing.assert_array_equal(
        twice["FA"].to_numpy(), raw["FA"].to_numpy() * 0.25
    )
    assert not np.allclose(twice["FA"].to_numpy(), once["FA"].to_numpy())


def test_gate12_missing_row_dates_are_fatal_and_integer_dtypes_are_rejected():
    cal = _calendar(6)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal), "FA": np.ones(len(cal)),
    })
    partial = pd.DataFrame({"FA": np.full(3, 0.5)}, index=cal[:3])
    with pytest.raises(ValueError, match="missing from the gate index"):
        align_gate_to_rows(frame.copy(), partial, date_col="time")

    int_frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal),
        "FA": np.ones(len(cal), dtype=np.int64),
    })
    full_gate = pd.DataFrame({"FA": np.full(len(cal), 0.5)}, index=cal)
    with pytest.raises(TypeError, match="not floating point"):
        align_gate_to_rows(int_frame, full_gate, date_col="time")


def test_gate12_subset_selection_is_by_name_not_by_position():
    """Review Q02: a subset used to pick up a neighbouring factor's gate."""
    cal = _calendar(3)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 3,
        "A": np.full(3, 10.0), "B": np.full(3, 20.0), "C": np.full(3, 30.0),
    })
    gate = pd.DataFrame({"A": np.full(3, 0.5), "B": np.full(3, 0.25)}, index=cal)

    only_b = align_gate_to_rows(frame.copy(), gate, date_col="time", factor_cols=["B"])
    assert only_b["A"].iloc[0] == 10.0, "A is outside the subset and must be untouched"
    assert only_b["B"].iloc[0] == 20.0 * 0.25

    reordered = align_gate_to_rows(
        frame.copy(), gate, date_col="time", factor_cols=["B", "A"]
    )
    assert reordered["A"].iloc[0] == 10.0 * 0.5
    assert reordered["B"].iloc[0] == 20.0 * 0.25

    both = align_gate_to_rows(
        frame.copy(), gate, date_col="time", factor_cols=["A", "B"]
    )
    assert both["A"].iloc[0] == 10.0 * 0.5
    assert both["B"].iloc[0] == 20.0 * 0.25

    with pytest.raises(KeyError, match="not columns of the gate"):
        align_gate_to_rows(frame.copy(), gate, date_col="time", factor_cols=["C"])


def test_gate12_row_dates_with_a_time_component_are_still_aligned():
    """The normalised fast path must not silently mis-align a raw timestamp."""
    from src.experiment.dynamic_ic import _midnight_aligned, _row_dates

    cal = _calendar(3)
    gate = pd.DataFrame({"FA": [0.5, 0.5, 0.5]}, index=cal)
    frame = pd.DataFrame({
        "time": pd.DatetimeIndex(cal) + pd.Timedelta(hours=15),
        "stock_id": ["S01"] * 3,
        "FA": np.full(3, 8.0),
    })
    out = align_gate_to_rows(frame, gate, date_col="time")
    np.testing.assert_array_equal(out["FA"].to_numpy(), np.full(3, 4.0))

    naive = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 3, "FA": np.full(3, 8.0),
    })
    assert not _midnight_aligned(frame["time"].to_numpy())
    assert _midnight_aligned(_row_dates(naive, "time"))
    np.testing.assert_array_equal(
        _row_dates(naive, "time"), naive["time"].to_numpy()
    )


def test_gate12_gate_column_absent_from_frame_fails_fast():
    cal = _calendar(4)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * len(cal), "FA": np.ones(len(cal)),
    })
    gate = pd.DataFrame({"FZ": np.full(len(cal), 0.5)}, index=cal)
    with pytest.raises(KeyError, match="FA|FZ"):
        align_gate_to_rows(frame, gate, date_col="time")


def test_gate13_gate_scales_the_cross_section_without_renormalising():
    cal = _calendar(3)
    stocks = [f"S{i:02d}" for i in range(30)]
    frame = pd.DataFrame({
        "time": np.repeat(cal, len(stocks)),
        "stock_id": stocks * len(cal),
        "FA": np.tile(np.linspace(-2.0, 2.0, len(stocks)), len(cal)),
    })
    gate = pd.DataFrame({"FA": [0.4, 0.7, 1.0]}, index=cal)
    out = align_gate_to_rows(frame.copy(), gate, date_col="time")

    for date, g in zip(cal, gate["FA"]):
        before = frame.loc[frame["time"] == date, "FA"].to_numpy()
        after = out.loc[out["time"] == date, "FA"].to_numpy()
        np.testing.assert_array_equal(after, before * float(g))
        assert after.std() == pytest.approx(before.std() * abs(float(g)), rel=1e-12)
        assert after.mean() == pytest.approx(before.mean() * float(g), rel=1e-12)


def test_gate13_dataset_builder_output_differs_from_input_only_by_the_gate():
    cal = _calendar(5)
    stocks = [f"S{i:02d}" for i in range(20)]
    frame = pd.DataFrame({
        "time": np.repeat(cal, len(stocks)),
        "stock_id": stocks * len(cal),
        "FA": np.tile(np.linspace(-1.0, 1.0, len(stocks)), len(cal)),
        "target": np.tile(np.linspace(-0.1, 0.1, len(stocks)), len(cal)),
    })
    gate = pd.DataFrame({"FA": np.full(len(cal), 0.5)}, index=cal)
    gated = align_gate_to_rows(frame.copy(), gate, date_col="time")

    builder = PanelDatasetBuilder(
        feature_cols=["FA"], target_col="target", date_col="time",
        stock_col="stock_id", seq_len=1, meta_cols=["time"],
    )
    built_raw = builder.build_tabular_dataset(frame)
    built_gated = builder.build_tabular_dataset(gated)
    np.testing.assert_array_equal(
        built_gated.X, built_raw.X * 0.5
    ), "the builder must not re-standardise after the gate"


# ---------------------------------------------------------------------------
# Gate 14 —a single calendar mapping, in trading-day positions
# ---------------------------------------------------------------------------


def test_gate14_one_shift_only_and_it_uses_calendar_positions():
    cal = _calendar(30)
    ic = _ic_frame(cal)
    stats = _stats_for(
        ic, {c: 1 for c in FACTORS}, window=5, label_horizon=1,
        signal_asof="after_close",
    )
    mu, _, _ = _naive_rolling(ic.to_numpy(dtype=float), 5)

    # gate[t] must equal the window ending at settled(t) = cal[pos(t) - 1],
    # i.e. exactly one shift; a second shift would land on cal[pos(t) - 2].
    for i in [10, 15, len(cal) - 1]:
        assert float(stats.mu["FA"].iloc[i]) == pytest.approx(
            mu[i - 1, 0], rel=1e-10, abs=1e-13
        )
    assert float(stats.mu["FA"].iloc[10]) != pytest.approx(mu[10, 0], rel=1e-9)


def test_gate14_missing_ic_dates_are_not_dropped_before_shifting():
    """Deleting NaN IC rows and then shifting gives a different answer."""
    cal = _calendar(30)
    values = np.arange(len(cal), dtype=float).reshape(-1, 1)
    ic = pd.DataFrame(values, index=cal, columns=["FA"])
    missing = cal[10]
    ic.loc[missing, "FA"] = np.nan

    stats = _stats_for(
        ic, {"FA": 1}, window=3, min_eff_frac=0.0, label_horizon=1,
        signal_asof="after_close",
    )

    frame_index = pd.DatetimeIndex(ic.index[ic["FA"].notna()])
    dropped = pd.Series(np.arange(len(frame_index), dtype=float), index=frame_index)
    row_based = dropped.rolling(3, min_periods=1).mean().iloc[9]

    # Gate at cal[12] uses the window ending at cal[11]: {cal[9], cal[11]} -> 2 obs.
    assert int(stats.n_eff["FA"].iloc[12]) == 2
    assert float(stats.mu["FA"].iloc[12]) == pytest.approx(
        (values[9, 0] + values[11, 0]) / 2.0
    )
    assert float(stats.mu["FA"].iloc[12]) != pytest.approx(float(row_based))


def test_gate14_early_gate_dates_have_no_source_and_stay_at_one():
    cal = _calendar(20)
    ic = _ic_frame(cal)
    stats = _stats_for(
        ic, {c: 1 for c in FACTORS}, window=5, min_eff_frac=0.8,
        label_horizon=5, signal_asof="before_close",
    )
    gate = build_shrink_only_gate(stats.q, stats.n_eff, min_eff=stats.min_eff)
    warmup = 5 + 1 + 1
    assert (gate.iloc[:warmup].to_numpy() == 1.0).all()
    assert int(stats.n_eff["FA"].iloc[0]) == 0
    assert int(stats.n_eff["FA"].iloc[warmup]) > 0


# ---------------------------------------------------------------------------
# Gate 15 —future perturbation cannot move a past gate
# ---------------------------------------------------------------------------


def test_gate15_perturbing_ic_after_the_cutoff_leaves_earlier_gates_unchanged():
    cal = _calendar(40)
    ic = _ic_frame(cal)
    orientation = {c: 1 for c in FACTORS}
    base = _stats_for(ic, orientation, window=10, min_eff_frac=0.0)

    cut = 20
    poisoned = ic.copy()
    poisoned.iloc[cut + 1:, :] = 99.0
    after = _stats_for(poisoned, orientation, window=10, min_eff_frac=0.0)

    np.testing.assert_array_equal(
        base.q.iloc[:cut + 1].to_numpy(), after.q.iloc[:cut + 1].to_numpy()
    )
    assert not np.allclose(
        base.q.iloc[cut + 1:].to_numpy(), after.q.iloc[cut + 1:].to_numpy()
    )


def test_gate15_perturbing_valid_and_test_ic_does_not_move_orientation():
    cal = _calendar(60)
    ic = _ic_frame(cal)
    fold = _fold()
    clean = fit_factor_orientation(
        ic, {"W1": fold}, calendar=cal, eps=0.002, label_horizon=1
    )
    poisoned = ic.copy()
    poisoned.loc[poisoned.index >= pd.Timestamp(fold.valid[0]), :] = -50.0
    dirty = fit_factor_orientation(
        poisoned, {"W1": fold}, calendar=cal, eps=0.002, label_horizon=1
    )
    assert clean == dirty


# ---------------------------------------------------------------------------
# Gate 16 —the three independent fallback reasons each return g = 1
# ---------------------------------------------------------------------------


def _gate_and_reasons(ic, orientation, *, window, min_eff_frac, label_horizon=1):
    cal = pd.DatetimeIndex(ic.index)
    stats = rolling_oriented_icir(
        ic, orientation, calendar=cal, gate_dates=cal, window=window,
        min_eff_frac=min_eff_frac, label_horizon=label_horizon,
    )
    orient_frame = pd.DataFrame(
        {c: np.full(len(cal), float(orientation[c])) for c in ic.columns},
        index=cal,
    )
    gate = build_shrink_only_gate(
        stats.q, stats.n_eff, min_eff=stats.min_eff, orientation=orient_frame
    )
    reasons = gate_fallback_reasons(
        stats.q, stats.n_eff, orient_frame, min_eff=stats.min_eff
    )
    return gate, reasons, stats


def test_gate16a_neff_fallback_returns_g_one():
    cal = _calendar(40)
    ic = _ic_frame(cal)
    gate, reasons, stats = _gate_and_reasons(
        ic, {c: 1 for c in FACTORS}, window=30, min_eff_frac=1.0
    )
    # gate[cal[i]] uses settled = cal[i-1], so n_eff is one short of the row index
    # and the gate only activates once the window is full (30 trading days).
    assert int(stats.n_eff["FA"].iloc[28]) == 28
    assert int(stats.n_eff["FA"].iloc[30]) == 30
    assert (gate.iloc[:30].to_numpy() == 1.0).all()
    assert (reasons.iloc[:30].to_numpy() == "n_eff").all()
    assert not (reasons.iloc[30:].to_numpy() == "n_eff").any()


def test_gate16b_zero_orientation_returns_g_one():
    cal = _calendar(40)
    ic = pd.DataFrame({"FA": np.full(len(cal), -0.05)}, index=cal)
    gate, reasons, _ = _gate_and_reasons(
        ic, {"FA": 0}, window=10, min_eff_frac=0.0
    )
    assert (gate["FA"].to_numpy() == 1.0).all()
    assert (reasons["FA"].to_numpy() == "orientation_zero").all()


def test_gate16c_nan_q_returns_g_one():
    cal = _calendar(40)
    ic = pd.DataFrame({"FA": np.full(len(cal), -0.05)}, index=cal)
    gate, reasons, stats = _gate_and_reasons(
        ic, {"FA": 1}, window=10, min_eff_frac=0.0
    )
    assert np.isnan(float(stats.q["FA"].iloc[-1])), "constant IC -> sigma == 0"
    assert float(gate["FA"].iloc[-1]) == 1.0
    assert reasons["FA"].iloc[-1] == "q_nan"


def test_gate16_active_gate_is_labelled_none_and_really_shrinks():
    cal = _calendar(80)
    rng = np.random.default_rng(3)
    values = rng.normal(loc=0.0, scale=0.20, size=len(cal))
    values[30:60] -= 0.60
    ic = pd.DataFrame({"FA": values}, index=cal)
    gate, reasons, stats = _gate_and_reasons(
        ic, {"FA": 1}, window=20, min_eff_frac=0.8
    )
    fired = gate["FA"] < 1.0
    assert fired.any(), "a persistently negative oriented IC must shrink the gate"
    assert gate["FA"].min() >= 0.25 - 1e-12
    assert (reasons["FA"][fired] == "none").all()
    assert int(stats.n_eff["FA"].iloc[-1]) == 20


# ---------------------------------------------------------------------------
# Shrink-only gate shape invariants
# ---------------------------------------------------------------------------


def test_shrink_only_gate_is_bounded_and_monotone_in_q():
    cal = _calendar(3)
    q = pd.DataFrame({"FA": [-1.0, -0.25, 0.5]}, index=cal)
    ne = pd.DataFrame({"FA": [999, 999, 999]}, index=cal)
    gate = build_shrink_only_gate(q, ne, min_eff=202)

    assert gate["FA"].iloc[0] == pytest.approx(0.25)
    # q = -0.25 with q_off = -0.50 -> z = 0.5 -> smoothstep = 0.5
    assert gate["FA"].iloc[1] == pytest.approx(0.25 + 0.75 * 0.5)
    assert gate["FA"].iloc[2] == 1.0
    assert gate["FA"].is_monotonic_increasing
    assert gate.to_numpy().min() >= 0.25 and gate.to_numpy().max() <= 1.0


def test_shrink_only_gate_rejects_invalid_parameters():
    cal = _calendar(2)
    q = pd.DataFrame({"FA": [0.0, 0.0]}, index=cal)
    ne = pd.DataFrame({"FA": [999, 999]}, index=cal)
    with pytest.raises(ValueError, match="g_min"):
        build_shrink_only_gate(q, ne, min_eff=1, g_min=0.0)
    with pytest.raises(ValueError, match="q_off"):
        build_shrink_only_gate(q, ne, min_eff=1, q_off=0.0)
    with pytest.raises(ValueError, match="same index and columns"):
        build_shrink_only_gate(q, ne.iloc[:1], min_eff=1)


def test_gate11_runner_injects_the_gate_once_per_frame_path():
    """Structural guard: dropping an injection site would silently un-gate a path."""
    src = Path("src/experiment/runner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    sites = sorted(
        node.lineno for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_apply_dynamic_gate"
    )
    assert len(sites) == 8, (
        "expected 3 tabular train/valid/test + 1 tabular live + 3 torch "
        f"train/valid/test + 1 torch live = 8 sites, found {len(sites)} at {sites}"
    )


def _gate_test_config(**overrides):
    from src.experiment.config import DynamicICConfig, ExperimentConfig

    cfg_kwargs = dict(
        enabled=True, candidates=("FA", "FB"), window=252, label="1d_next_raw",
    )
    cfg_kwargs.update(overrides)
    return ExperimentConfig(
        feature_cols=("FA", "FB", "FC"),
        dynamic_ic=DynamicICConfig(**cfg_kwargs),
    )


def _artifacts_from_gate(gate: pd.DataFrame) -> "object":
    """Minimal GateArtifacts wrapper, mirroring what _resolve_run_gate returns."""
    from src.experiment.dynamic_ic import GateArtifacts

    empty = pd.DataFrame(index=gate.index, columns=gate.columns, dtype=float)
    return GateArtifacts(
        gate=gate, ic=empty, mu=empty, sigma=empty, n_eff=empty, q=empty,
        reasons=empty, orientation={c: 1 for c in gate.columns},
        calendar=pd.DatetimeIndex(gate.index), min_eff=1, cache_key="k",
        cache_dir=Path("."), cache_hit=False,
    )

def test_gate11_apply_dynamic_gate_is_identity_when_the_gate_is_none():
    from src.experiment.runner import _apply_dynamic_gate

    config = _gate_test_config()
    frame = pd.DataFrame({
        "time": _calendar(4), "stock_id": ["S01"] * 4,
        "FA": np.arange(4, dtype=float), "FB": np.arange(4, dtype=float),
    })
    before = frame.copy()
    returned = _apply_dynamic_gate(frame, None, config, "dlinear")
    assert returned is frame
    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def test_gate12_apply_dynamic_gate_scales_only_present_candidates_once():
    from src.experiment.runner import _apply_dynamic_gate

    config = _gate_test_config()
    cal = _calendar(4)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 4,
        "FA": np.full(4, 2.0), "FB": np.full(4, 2.0), "FC": np.full(4, 7.0),
    })
    gate = pd.DataFrame(
        {"FA": [0.5, 0.5, 0.5, 0.5], "FB": [1.0, 1.0, 1.0, 1.0]}, index=cal
    )
    out = _apply_dynamic_gate(frame, _artifacts_from_gate(gate), config, "dlinear")
    np.testing.assert_array_equal(out["FA"].to_numpy(), np.full(4, 1.0))
    np.testing.assert_array_equal(out["FB"].to_numpy(), np.full(4, 2.0))
    np.testing.assert_array_equal(out["FC"].to_numpy(), np.full(4, 7.0))


def test_gate12_gate_ignores_registered_candidates_absent_from_the_model():
    from src.experiment.config import DynamicICConfig, ExperimentConfig
    from src.experiment.runner import _apply_dynamic_gate

    config = ExperimentConfig(
        feature_cols=("FA", "FB", "FC"),
        model_feature_cols={"dlinear": ("FC",)},
        dynamic_ic=DynamicICConfig(
            enabled=True, candidates=("FA", "FB"),
            allow_absent_candidates=("FA", "FB"),
        ),
    )
    cal = _calendar(3)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 3,
        "FA": np.full(3, 2.0), "FB": np.full(3, 2.0), "FC": np.full(3, 7.0),
    })
    gate = pd.DataFrame({"FA": np.full(3, 0.5), "FB": np.full(3, 0.5)}, index=cal)
    out = _apply_dynamic_gate(frame, _artifacts_from_gate(gate), config, "dlinear")
    np.testing.assert_array_equal(out["FC"].to_numpy(), np.full(3, 7.0))
    np.testing.assert_array_equal(out["FA"].to_numpy(), np.full(3, 2.0))


def test_gate13_gate_frame_columns_are_not_mutated_by_application():
    from src.experiment.runner import _apply_dynamic_gate

    config = _gate_test_config()
    cal = _calendar(3)
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 3, "FA": np.full(3, 4.0),
    })
    gate = pd.DataFrame({"FA": np.full(3, 0.5)}, index=cal)
    gate_before = gate.copy()
    _apply_dynamic_gate(frame, _artifacts_from_gate(gate), config, "dlinear")
    pd.testing.assert_frame_equal(gate, gate_before, check_exact=True)


def test_gate_zero_regression_config_without_dynamic_ic():
    from src.experiment.config import ExperimentConfig
    from src.experiment.runner import _resolve_run_gate

    config = ExperimentConfig()
    assert config.dynamic_ic is None

    class _Data:
        train_df = pd.DataFrame({"time": _calendar(3)})
        valid_df = pd.DataFrame({"time": _calendar(3)})
        test_df = pd.DataFrame({"time": _calendar(3)})

    assert _resolve_run_gate(config, _Data()) is None
    assert _resolve_run_gate(
        ExperimentConfig(dynamic_ic=None), _Data()
    ) is None


def test_dynamic_ic_config_validation_rules():
    from src.experiment.config import DynamicICConfig, ExperimentConfig

    with pytest.raises(ValueError, match="not implemented"):
        DynamicICConfig(gate_form="selfnormalized")
    with pytest.raises(ValueError, match="window must be 126 or 252"):
        DynamicICConfig(window=200)
    with pytest.raises(ValueError, match="gate_form must be one of"):
        DynamicICConfig(gate_form="shrink")
    with pytest.raises(ValueError, match="signal_asof"):
        DynamicICConfig(signal_asof="intraday")
    with pytest.raises(ValueError, match="q_off must be < 0"):
        DynamicICConfig(q_off=0.0)
    with pytest.raises(ValueError, match="candidates must not be empty"):
        DynamicICConfig(candidates=())

    # A typo in candidates must be distinguishable from an intended absence.
    with pytest.raises(ValueError, match="absent from every configured feature set"):
        ExperimentConfig(
            feature_cols=("FA",),
            dynamic_ic=DynamicICConfig(enabled=True, candidates=("FA", "FZZZ")),
        )
    ok = ExperimentConfig(
        feature_cols=("FA",),
        dynamic_ic=DynamicICConfig(
            enabled=True, candidates=("FA", "FZZZ"),
            allow_absent_candidates=("FZZZ",),
        ),
    )
    assert ok.dynamic_ic is not None
    assert ok.dynamic_ic.required_candidates == ("FA",)

    # Disabled configs do not constrain the feature set.
    disabled = ExperimentConfig(
        feature_cols=("FA",),
        dynamic_ic=DynamicICConfig(enabled=False, candidates=("FA", "FZZZ")),
    )
    assert disabled.dynamic_ic is not None


def test_default_candidates_all_exist_in_the_default_feature_cols():
    from src.experiment.config import DynamicICConfig, ExperimentConfig

    config = ExperimentConfig()
    registered = set(DynamicICConfig().candidates)
    missing = sorted(registered - set(config.feature_cols))
    assert not missing, f"pre-registered candidates missing from defaults: {missing}"


# ---------------------------------------------------------------------------
# Review Q01 / Q04 regression tests (2026-09-13 quality review)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("constant", [-0.1, 0.03, 1.0 / 3.0, -0.0, 0.002])
def test_review_q01_constant_ic_yields_exactly_zero_sigma_at_every_window(
    constant: float,
):
    """R1 keys on sigma == 0 exactly, so a constant window must produce 0.0.

    A cumulative-sum variance leaves a ~1e-8 residual here, which silently
    turned R1 into R0 for 1952 of 2488 full windows.
    """
    cal = _calendar(400, start="2015-06-01")
    ic = pd.DataFrame({"FA": np.full(len(cal), constant)}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=252, min_eff_frac=0.0)

    full = stats.n_eff["FA"].eq(252)
    assert int(full.sum()) > 100
    assert (stats.sigma.loc[full, "FA"].to_numpy() == 0.0).all(), (
        "sigma must be exactly 0 on a constant window, "
        f"max seen = {stats.sigma.loc[full, 'FA'].max()!r}"
    )
    assert stats.q.loc[full, "FA"].isna().all()

    gate = build_shrink_only_gate(
        stats.q, stats.n_eff, min_eff=202,
        orientation=pd.DataFrame({"FA": np.ones(len(cal))}, index=cal),
    )
    assert (gate.loc[full, "FA"].to_numpy() == 1.0).all(), (
        "R1 must leave a constant-IC factor ungated, not shrink it to g_min"
    )


def test_review_q01_tiny_but_nonzero_variation_keeps_sigma_positive():
    """The other direction: a 1e-10 wiggle is not a zero-variance window."""
    cal = _calendar(400, start="2015-06-01")
    values = np.where(np.arange(len(cal)) % 2 == 0, -0.1, -0.1 + 1e-10)
    ic = pd.DataFrame({"FA": values}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=252, min_eff_frac=0.0)

    full = stats.n_eff["FA"].eq(252)
    reference = (
        pd.Series(values, index=cal).rolling(252, min_periods=1).std(ddof=1)
    )
    assert (stats.sigma.loc[full, "FA"].to_numpy() > 0.0).all(), (
        "a genuinely varying window must not be collapsed to sigma == 0"
    )
    np.testing.assert_allclose(
        stats.sigma.loc[full, "FA"].to_numpy(),
        reference.loc[full].to_numpy(),
        rtol=1e-12, atol=0.0,
    )

    q = stats.q.loc[full, "FA"].to_numpy()
    assert np.isfinite(q).all(), "positive sigma must take the eps branch, not R1"
    np.testing.assert_allclose(
        q, np.sqrt(252) * stats.mu.loc[full, "FA"].to_numpy() / 1e-8, rtol=1e-12
    )


def test_review_q01_constant_window_after_a_late_shift_still_exact():
    """The residual grew with prefix-sum length; a late window must behave too."""
    cal = _calendar(1200, start="2015-06-01")
    values = np.concatenate([np.linspace(-0.3, 0.3, 600), np.full(600, -0.1)])
    ic = pd.DataFrame({"FA": values}, index=cal)
    stats = _stats_for(ic, {"FA": 1}, window=100, min_eff_frac=0.0)

    tail = stats.n_eff["FA"].iloc[-100:].eq(100)
    assert tail.all()
    assert (stats.sigma["FA"].iloc[-100:].to_numpy() == 0.0).all()
    assert stats.q["FA"].iloc[-100:].isna().all()


def _pairwise_reference(f: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(f) & np.isfinite(y)
    if ok.sum() < 2:
        return float("nan")
    return float(spearmanr(f[ok], y[ok]).statistic)


@pytest.mark.parametrize(
    "f_row,y_row,min_n",
    [
        ([1.0, 2.0, 3.0, np.nan], [1.0, 4.0, 3.0, 2.0], 10),      # factor-only NaN
        ([1.0, 2.0, 3.0, 4.0], [1.0, 4.0, np.nan, 2.0], 10),      # label-only NaN
        ([1.0, np.nan, 3.0, np.nan], [1.0, 4.0, np.nan, 2.0], 5),  # both, different
        ([1.0, 1.0, 3.0, 4.0], [1.0, 4.0, 3.0, 2.0], 10),         # ties in the factor
        ([1.0, 2.0, np.inf, 4.0], [1.0, 4.0, 3.0, 2.0], 10),      # +inf must drop
        ([1.0, -np.inf, 3.0, 4.0], [1.0, 4.0, 3.0, 2.0], 10),     # -inf must drop
    ],
)
def test_review_q04_partial_missing_masks_match_pairwise_spearman(
    f_row, y_row, min_n
):
    """Review Q04: ranking each side separately then intersecting is a
    different statistic whenever the two missing masks differ."""
    repeat = 50
    dates = _calendar(3)
    f = np.repeat(np.asarray(f_row, dtype=float), repeat)
    y = np.repeat(np.asarray(y_row, dtype=float), repeat)
    panel = pd.DataFrame({
        "time": np.repeat(dates, len(f)),
        "stock_id": list(range(len(f))) * len(dates),
        "FA": np.tile(f, len(dates)),
        "target": np.tile(y, len(dates)),
    })
    ic = compute_factor_rank_ic(
        panel, ["FA"], "target", min_cross_section_n=min_n
    )
    want = _pairwise_reference(f, y)
    got = float(ic["FA"].iloc[0])
    if np.isnan(want):
        assert np.isnan(got)
    else:
        assert got == pytest.approx(want, rel=1e-12, abs=1e-15), (
            f"pairwise-complete Spearman is {want}, module produced {got}"
        )


def test_review_q04_reproduces_the_reviewer_example_exactly():
    """The exact counterexample from the review: 0.6547 (wrong) vs 0.5 (right)."""
    dates = _calendar(3)
    f = np.repeat([1.0, 2.0, 3.0, np.nan], 100)
    y = np.repeat([1.0, 4.0, 3.0, 2.0], 100)
    panel = pd.DataFrame({
        "time": np.repeat(dates, 400),
        "stock_id": list(range(400)) * 3,
        "FA": np.tile(f, 3),
        "target": np.tile(y, 3),
    })
    got = float(
        compute_factor_rank_ic(panel, ["FA"], "target", min_cross_section_n=200)
        .iloc[0, 0]
    )
    assert got == pytest.approx(0.5, rel=1e-12)
    assert got != pytest.approx(0.6546536707079771, rel=1e-6)


def test_review_q04_min_cross_section_n_counts_pairwise_pairs_only():
    dates = _calendar(3)
    f = np.repeat([1.0, 2.0, 3.0, np.nan, np.nan], 100)
    y = np.repeat([1.0, 2.0, np.nan, np.nan, 5.0], 100)
    panel = pd.DataFrame({
        "time": np.repeat(dates, 500),
        "stock_id": list(range(500)) * 3,
        "FA": np.tile(f, 3),
        "target": np.tile(y, 3),
    })
    # Only 200 rows have both sides finite.
    assert not np.isnan(
        float(compute_factor_rank_ic(panel, ["FA"], "target",
                                     min_cross_section_n=200).iloc[0, 0])
    )
    assert np.isnan(
        float(compute_factor_rank_ic(panel, ["FA"], "target",
                                     min_cross_section_n=201).iloc[0, 0])
    )


def test_gate_runner_accepts_the_artifacts_object_its_resolver_returns():
    """Interface test for the runner wiring.

    `_resolve_run_gate` returns a `GateArtifacts`; `_apply_dynamic_gate` must
    consume exactly that.  The first end-to-end run failed here with
    `'GateArtifacts' object has no attribute 'columns'`, which no contract-level
    test caught.
    """
    from src.experiment.dynamic_ic import GateArtifacts
    from src.experiment.runner import _apply_dynamic_gate

    config = _gate_test_config()
    cal = _calendar(3)
    gate = pd.DataFrame(
        {"FA": [0.5, 0.5, 0.5], "FB": [1.0, 1.0, 1.0]}, index=cal
    )
    empty = pd.DataFrame(index=cal, columns=["FA", "FB"], dtype=float)
    artifacts = GateArtifacts(
        gate=gate, ic=empty, mu=empty, sigma=empty, n_eff=empty,
        q=empty, reasons=empty, orientation={"FA": 1, "FB": 1},
        calendar=pd.DatetimeIndex(cal), min_eff=1, cache_key="k",
        cache_dir=Path("."), cache_hit=False,
    )
    frame = pd.DataFrame({
        "time": cal, "stock_id": ["S01"] * 3,
        "FA": np.full(3, 2.0), "FB": np.full(3, 2.0),
    })
    out = _apply_dynamic_gate(frame, artifacts, config, "dlinear")
    np.testing.assert_array_equal(out["FA"].to_numpy(), np.full(3, 1.0))
    np.testing.assert_array_equal(out["FB"].to_numpy(), np.full(3, 2.0))


# ---------------------------------------------------------------------------
# Review RECHECK 2026-09-13 regression tests
# ---------------------------------------------------------------------------


def test_recheck_r1_nonconstant_window_must_not_report_zero_sigma():
    """The contract: non-constant window with n_eff>=2 => sigma > 0.

    On pandas 2.2.3 the rolling kernel was reported to return exactly 0 after a
    high-variance prefix left the window; the two-pass repair makes the contract
    independent of the kernel, whether or not that version is in use here.
    """
    from src.experiment.dynamic_ic import _repair_nonconstant_zero_sigma

    cal = _calendar(1000, start="2018-01-01")
    alternating = np.full(len(cal), -0.1)
    alternating[::2] += 1e-10
    with_prefix = alternating.copy()
    with_prefix[:300] = np.random.default_rng(4).uniform(-0.2, 0.2, 300)

    for name, values in (("A", alternating), ("B", with_prefix)):
        stats = _stats_for(
            pd.DataFrame({"FA": values}, index=cal), {"FA": 1}, window=252,
        )
        tail = stats.sigma["FA"].iloc[-448:]
        assert (tail.to_numpy() > 0.0).all(), (
            f"case {name}: a non-constant window reported sigma <= 0"
        )
        assert np.isfinite(stats.q["FA"].iloc[-448:].to_numpy()).all()

    # Directly exercise the repair with a synthetic contradiction.
    values = np.array([[-0.1], [-0.1 + 1e-10], [-0.1]])
    sigma = np.zeros((3, 1))
    n_eff = np.array([[2], [2], [3]])
    low = np.array([[-0.1], [-0.1], [-0.1]])
    high = np.array([[-0.1], [-0.1 + 1e-10], [-0.1]])
    repaired = _repair_nonconstant_zero_sigma(
        values, sigma, n_eff, low, high, window=2
    )
    assert repaired == 1, "only the non-constant window may be repaired"
    expected = float(np.std(values[0:2, 0], ddof=1))
    assert expected > 0.0
    assert sigma[1, 0] == pytest.approx(expected, rel=1e-12)
    assert sigma[0, 0] == 0.0 and sigma[2, 0] == 0.0


def test_recheck_r2_flat_dates_counts_dates_not_value_groups():
    """A date of [1, 2, 3, 4] is not flat; three such dates give flat_dates=0."""
    from src.experiment.dynamic_ic import _date_codes, _ranks_and_flatness_within_dates

    cal = _calendar(3)
    frame = pd.DataFrame({
        "time": np.repeat(cal, 4),
        "FA": np.tile([1.0, 2.0, 3.0, 4.0], 3),
    })
    uniques, codes = _date_codes(frame["time"].to_numpy())
    finite = np.isfinite(frame["FA"].to_numpy())
    scratch = np.empty(len(frame), dtype=np.float64)
    _, flat = _ranks_and_flatness_within_dates(
        codes, frame["FA"].to_numpy(), finite, finite, scratch
    )
    assert uniques.size == 3
    assert flat == 0, "value groups were counted instead of flat dates"
    assert int(
        flat_date_counts(frame, ["FA"], min_cross_section_n=1)["flat_dates"].iloc[0]
    ) == 0

    # One genuinely flat date among two normal ones.
    frame.loc[frame["time"] == cal[1], "FA"] = 2.0
    _, flat = _ranks_and_flatness_within_dates(
        codes, frame["FA"].to_numpy(), finite, finite, scratch
    )
    assert flat == 1
    assert int(
        flat_date_counts(frame, ["FA"], min_cross_section_n=1)["flat_dates"].iloc[0]
    ) == 1


def test_recheck_r3_gated_column_keeps_its_dtype():
    """An upcast would make the G arm's features a different dtype from N's."""
    cal = _calendar(3)
    for dtype in (np.float32, np.float64):
        frame = pd.DataFrame({
            "time": cal, "stock_id": ["S01"] * 3,
            "FA": np.array([2.0, 4.0, 8.0], dtype=dtype),
        })
        gate = pd.DataFrame({"FA": [0.5, 0.25, 1.0]}, index=cal)
        out = align_gate_to_rows(frame.copy(), gate, date_col="time")
        assert out["FA"].dtype == dtype, f"{dtype} was upcast to {out['FA'].dtype}"
        np.testing.assert_allclose(
            out["FA"].to_numpy(),
            (frame["FA"].to_numpy() * gate["FA"].to_numpy()).astype(dtype),
            rtol=0, atol=0,
        )


def test_recheck_all_ones_gate_is_bit_exact_in_both_dtypes():
    cal = _calendar(4)
    for dtype in (np.float32, np.float64):
        frame = pd.DataFrame({
            "time": cal, "stock_id": ["S01"] * 4,
            "FA": np.array([0.1, -2.5, 3.75, 1e-7], dtype=dtype),
        })
        before = frame.copy()
        gate = pd.DataFrame({"FA": np.ones(4)}, index=cal)
        out = align_gate_to_rows(frame.copy(), gate, date_col="time")
        pd.testing.assert_frame_equal(out, before, check_exact=True)


def test_recheck_sigma_array_is_writable_so_the_repair_can_run():
    """pandas' to_numpy() can be a read-only view; the repair writes in place.

    Without the copy in _rolling_stats the repair raised
    "assignment destination is read-only" the first time it would have fired
    (observed while injecting the defect), and the real data never fires it, so
    only a direct assertion catches this.
    """
    from src.experiment.dynamic_ic import _repair_nonconstant_zero_sigma, _rolling_stats

    cal = _calendar(6)
    oriented = pd.DataFrame({"FA": np.linspace(-0.1, 0.1, len(cal))}, index=cal)
    mu, sigma, n_eff = _rolling_stats(oriented, window=3)
    assert sigma.flags.writeable, "the repair cannot work on a read-only array"

    readonly = sigma.copy()
    readonly.flags.writeable = False
    with pytest.raises(ValueError, match="must be a writable array"):
        _repair_nonconstant_zero_sigma(
            oriented.to_numpy(dtype=np.float64), readonly,
            n_eff.astype(np.int64), mu, mu, window=3,
        )


def test_recheck_repair_fires_through_rolling_stats_and_restores_the_gate():
    """End-to-end: a defect injected inside the rolling step is repaired.

    The injected value is exactly what the reviewer reported seeing from the
    rolling kernel (sigma == 0 on a non-constant window).  After the repair the
    cell must take the eps branch, i.e. match the un-injected run.
    """
    from src.experiment import dynamic_ic as d

    cal = _calendar(400, start="2018-01-01")
    values = np.full(len(cal), -0.1)
    values[::2] += 1e-10
    frame = pd.DataFrame({"FA": values}, index=cal)

    clean = _stats_for(frame, {"FA": 1}, window=252)

    real_rolling_stats = d._rolling_stats
    target = len(cal) - 2

    def defect(oriented, window):
        mu, sigma, n_eff = real_rolling_stats(oriented, window)
        sigma[target, 0] = 0.0
        return mu, sigma, n_eff

    with patch.object(d, "_rolling_stats", side_effect=defect):
        broken = d.rolling_oriented_icir(
            frame, {"FA": 1}, calendar=cal, gate_dates=cal,
        )
    assert float(broken.sigma.iloc[target, 0]) > 0.0, "the repair did not fire"
    assert np.isfinite(float(broken.q.iloc[target, 0]))
    assert broken.sigma.iloc[target, 0] == pytest.approx(
        clean.sigma.iloc[target, 0], rel=1e-12
    )
    # The injected value is ~5e-11, so the gate must equal the clean run's
    # (both take the eps branch), not the R1 fallback of g == 1.
    clean_gate = build_shrink_only_gate(
        clean.q, clean.n_eff, min_eff=clean.min_eff
    )
    broken_gate = build_shrink_only_gate(
        broken.q, broken.n_eff, min_eff=broken.min_eff
    )
    assert broken_gate.iloc[target, 0] == clean_gate.iloc[target, 0]
    assert float(clean_gate.iloc[target, 0]) < 1.0, (
        "this window is meant to shrink, otherwise the test proves nothing"
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_gate_cache_round_trip_and_key_sensitivity(tmp_path: Path):
    cal = _calendar(4)
    gate = pd.DataFrame({"FA": [0.5, 0.75, 1.0, 1.0]}, index=cal)
    key = gate_cache_key({
        "panel_fingerprint": "abc", "window": 252, "gate_form": "shrink_only",
        "gate_formula_version": 1,
        "implementation_version": IMPLEMENTATION_VERSION,
    })
    assert key != gate_cache_key({
        "panel_fingerprint": "abc", "window": 126, "gate_form": "shrink_only",
        "gate_formula_version": 1,
        "implementation_version": IMPLEMENTATION_VERSION,
    })
    assert key != gate_cache_key({
        "panel_fingerprint": "abc", "window": 252, "gate_form": "shrink_only",
        "gate_formula_version": 1,
        "implementation_version": IMPLEMENTATION_VERSION - 1,
    }), "an implementation change must invalidate the cache"
    assert load_gate_cache(tmp_path, key, ("gate",)) is None

    save_gate_cache(tmp_path, key, {"gate": gate}, {"label": "1d_next_raw"})
    loaded = load_gate_cache(tmp_path, key, ("gate",))
    assert loaded is not None
    frames, meta = loaded
    pd.testing.assert_frame_equal(frames["gate"], gate, check_freq=False)
    assert meta["label"] == "1d_next_raw"
    assert meta["cache_key"] == key
    assert meta["implementation_version"] == IMPLEMENTATION_VERSION

    # A cache missing any required table must be rejected as a whole, not
    # partially accepted (review Q03).
    assert load_gate_cache(tmp_path, key, ("gate", "sigma")) is None


def test_review_q03_train_date_digest_separates_equal_endpoint_sets():
    """Review Q03: first/last/count did not identify the train date set."""
    cal = _calendar(10)
    a = pd.DatetimeIndex(cal[[0, 1, 4]])
    b = pd.DatetimeIndex(cal[[0, 3, 4]])
    assert a.min() == b.min() and a.max() == b.max() and len(a) == len(b)
    assert gate_cache_key({"orientation_input": {
        "first": "x", "last": "y", "n": 3, "digest": _digest_for_test(a),
    }}) != gate_cache_key({"orientation_input": {
        "first": "x", "last": "y", "n": 3, "digest": _digest_for_test(b),
    }})


def test_panel_path_separator_does_not_split_the_cache():
    """A path separator is not part of the panel's identity.

    Before normalisation the same panel cached twice: a caller passing a ``Path``
    produced Windows backslashes, one passing the string constant produced forward
    slashes, and both key directories existed holding byte-identical tables.  The
    production call site now normalises through ``Path(...).as_posix()``.
    """
    from pathlib import Path as _Path

    panel = "dataset/processed/v2/panel.parquet"
    base = {
        "panel_fingerprint": "abc",
        "candidates": ["F004BETA"],
        "orientation_input": {"n_train_dates": 3},
    }

    keys = set()
    for spelling in (panel, _Path(panel), panel.replace("/", "\\")):
        components = dict(base, panel_path=_Path(spelling).as_posix())
        keys.add(gate_cache_key(components))

    assert len(keys) == 1, f"path spelling split the cache: {sorted(keys)}"
    assert not _Path(_Path(panel).as_posix()).as_posix().count("\\")


def _digest_for_test(dates: pd.DatetimeIndex) -> str:
    from src.experiment.dynamic_ic import _dates_digest

    return _dates_digest(dates)


def test_review_q03_duplicate_train_dates_are_rejected():
    from src.experiment.dynamic_ic import _validate_train_dates

    cal = _calendar(6)
    with pytest.raises(ValueError, match="duplicated date"):
        _validate_train_dates(cal[[0, 1, 1, 2]], None)
    with pytest.raises(ValueError, match="empty"):
        _validate_train_dates([], None)
    # The boundary guard lives here, so it runs before any cache lookup.
    with pytest.raises(ValueError, match="must all be <"):
        _validate_train_dates(cal[[0, 1, 4]], cal[4])
    assert list(_validate_train_dates(cal[[4, 0, 2]], None)) == [
        cal[0], cal[2], cal[4],
    ]


def test_trading_calendar_normalises_and_rejects_degenerate_input():
    cal = trading_calendar([
        pd.Timestamp("2020-01-02 15:00:00"),
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-03"),
        pd.Timestamp("2020-01-06"),
    ])
    assert list(cal) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"),
                         pd.Timestamp("2020-01-06")]
    with pytest.raises(ValueError, match="needs >= 3 dates"):
        trading_calendar([pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")])
