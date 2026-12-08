"""The n_tree scan must never leave trained-but-unscored trees behind.

A 1000-tree scan cap sitting on top of a 3000-tree fit trained two thirds of every
LightGBM fit that no scan point could ever reach.  ``scan_span`` is the one
definition of the cap, ``check_trees_within_span`` refuses the mismatch, and the
walk-forward driver derives ``n_estimators`` from the same span.
"""

from __future__ import annotations

import pytest

from src.experiment.runner import (
    check_trees_within_span,
    refine_candidates,
    scan_span,
)


class _Cfg:
    def __init__(self, n_scan_max=None):
        self.n_scan_max = n_scan_max


def _coarse(n_scan_min: int, step: int, scan_top: int) -> list[int]:
    return sorted({n for n in range(n_scan_min, scan_top + 1, step)} | {scan_top})


def _schedule(step: int, scan_top: int, scores: dict[int, float]) -> list[int]:
    """Replay the scan's evaluation order for a given score function."""
    coarse = _coarse(200, step, scan_top)
    seen = list(coarse)
    best = max(coarse, key=lambda n: scores[n])
    for r_step in (step // 2, step // 4):
        cand = refine_candidates(best, r_step, coarse[0], coarse[-1], set(seen))
        if not cand:
            continue
        seen.extend(cand)
        best = max(seen, key=lambda n: scores[n])
    return seen


# --- scan_span -------------------------------------------------------------


def test_scan_span_uncapped_is_the_tree_count():
    assert scan_span(_Cfg(None), 3000) == 3000


def test_scan_span_caps_below_the_tree_count():
    assert scan_span(_Cfg(1600), 3000) == 1600


def test_scan_span_ignores_a_cap_above_the_tree_count():
    assert scan_span(_Cfg(5000), 3000) == 3000


def test_scan_span_is_idempotent_when_n_estimators_is_derived():
    # The driver sets n_estimators = resolve_scan_top(cfg); re-deriving from the
    # already-derived count must not walk the cap downward.
    cap = _Cfg(1600)
    assert scan_span(cap, scan_span(cap, 3000)) == 1600


# --- check_trees_within_span ----------------------------------------------


def test_guard_accepts_trees_equal_to_the_span():
    assert check_trees_within_span("lightgbm", 1600, _Cfg(1600)) == 1600


def test_guard_rejects_the_old_wasteful_configuration():
    with pytest.raises(ValueError) as exc:
        check_trees_within_span("lightgbm", 3000, _Cfg(1000))
    msg = str(exc.value)
    assert "3000" in msg and "1000" in msg and "2000 tree(s)" in msg


def test_guard_rejects_any_trees_past_the_span():
    with pytest.raises(ValueError):
        check_trees_within_span("lightgbm", 3001, _Cfg(3000))


def test_guard_permits_training_below_the_span():
    # best_n can legitimately be under the span; only overshoot is an error.
    assert check_trees_within_span("lightgbm", 200, _Cfg(1600)) == 200


# --- refine_candidates -----------------------------------------------------


def test_refine_interior_peak_refines_both_ways():
    assert refine_candidates(600, 200, 200, 1600, {200, 600, 1000, 1400, 1600}) == [400, 800]


def test_refine_low_endpoint_only_goes_inward():
    # Only 200 has been seen: 0 is outside the grid, 400 is the inward step.
    assert refine_candidates(200, 200, 200, 1600, {200}) == [400]


def test_refine_high_endpoint_only_goes_inward():
    # Only 1600 has been seen: 1800 is past the grid top, 1400 is the inward step.
    assert refine_candidates(1600, 200, 200, 1600, {1600}) == [1400]


def test_refine_skips_already_evaluated_points():
    assert refine_candidates(1000, 200, 200, 1600, {800, 1000, 1200}) == []


def test_second_pass_reaches_step_over_four_granularity():
    # After the 200-pass picks 1200, the 100-pass proposes 1100/1300.
    seen = {200, 600, 1000, 1200, 1400, 1600}
    assert refine_candidates(1200, 100, 200, 1600, seen) == [1100, 1300]


def test_refine_rejects_non_positive_step():
    assert refine_candidates(600, 0, 200, 1600, set()) == []
    assert refine_candidates(600, -100, 200, 1600, set()) == []


# --- the configured grid (--n-scan-min 200 --n-scan-step 400 --n-scan-max 1600)


def test_configured_coarse_grid_matches_the_agreed_protocol():
    assert _coarse(200, 400, 1600) == [200, 600, 1000, 1400, 1600]


def test_schedule_costs_at_most_five_plus_two_plus_two_points():
    scores = {200: 0.10, 600: 0.20, 1000: 0.30, 1400: 0.90, 1600: 0.50,
              1200: 0.95, 1100: 0.40, 1300: 0.99}
    schedule = _schedule(400, 1600, scores)
    assert schedule == [200, 600, 1000, 1400, 1600, 1200, 1100, 1300]
    assert len(schedule) <= 5 + 2 + 2


def test_schedule_never_proposes_past_the_scan_top():
    scores = {200: 0.10, 600: 0.20, 1000: 0.30, 1400: 0.40, 1600: 0.99,
              1500: 0.50}
    schedule = _schedule(400, 1600, scores)
    assert schedule == [200, 600, 1000, 1400, 1600, 1500]
    assert max(schedule) == 1600


def test_schedule_reaches_the_true_peak_above_the_old_cap():
    # The defect this fixes: with a 1000 cap the 1400/1600 peak was unreachable.
    scores = {200: 0.10, 600: 0.20, 1000: 0.30, 1400: 0.80, 1600: 0.90,
              1200: 0.50, 1500: 0.95, 1450: 0.85}
    schedule = _schedule(400, 1600, scores)
    assert max(scores[n] for n in schedule) > scores[1000]
    assert max(schedule, key=lambda n: scores[n]) == 1500
