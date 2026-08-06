"""Unit tests for the valuation engine — pure math, no I/O."""

import math

import numpy as np
import pytest

from rdcf import engine as E


# --- present-value primitives ----------------------------------------------
def test_growing_stream_matches_explicit_sum():
    base, g, disc, n = 100.0, 0.07, 0.10, 12
    explicit = sum(base * (1 + g) ** t / (1 + disc) ** t for t in range(1, n + 1))
    assert float(E.pv_growing_stream(base, g, disc, n)) == pytest.approx(explicit)


def test_growing_stream_handles_g_equals_discount():
    """The closed form divides by (1-x); at g == disc that limit is base*N."""
    assert float(E.pv_growing_stream(50.0, 0.08, 0.08, 10)) == pytest.approx(500.0)


def test_pv_fcf_total_equals_perpetuity_at_zero_growth():
    fcf, wacc, tgr, n = 100.0, 0.09, 0.0, 60
    # With a long horizon and no growth this must approach fcf / wacc.
    assert float(E.pv_fcf_total(fcf, 0.0, wacc, tgr, n)) == pytest.approx(
        fcf / wacc, rel=1e-6)


def test_pv_is_monotonically_increasing_in_growth():
    prev = -math.inf
    for g in np.arange(-0.4, 1.4, 0.05):
        v = float(E.pv_fcf_total(100.0, g, 0.10, 0.02, 10))
        assert v > prev
        prev = v


# --- solvers ---------------------------------------------------------------
def test_implied_growth_round_trips():
    """Solving for growth then re-valuing must return the original EV."""
    fcf, wacc, tgr, n = 3_500e6, 0.086, 0.025, 10
    for ev in (60e9, 90e9, 130e9, 200e9):
        g = E.solve_implied_fcf_growth(ev, fcf, wacc, tgr, n)
        assert g is not None
        assert float(E.pv_fcf_total(fcf, g, wacc, tgr, n)) == pytest.approx(
            ev, rel=1e-6)


def test_eps_growth_round_trips_with_payout():
    price, eps, coe, tgr, n = 103.10, 2.39, 0.0943, 0.025, 10
    g = E.solve_implied_eps_growth(price, eps, coe, tgr, n, payout=0.85)
    assert g is not None
    assert float(E.pv_eps_total(eps, g, coe, tgr, n, 0.85)) == pytest.approx(
        price, rel=1e-6)


def test_exit_multiple_growth_round_trips():
    ev, ebitda, mult, fcf, wacc, n = 129e9, 6e9, 21.6, 3.5e9, 0.086, 10
    g = E.solve_implied_exit_growth(ev, ebitda, mult, fcf, wacc, n)
    assert g is not None
    assert float(E.pv_exit_total(fcf, ebitda, mult, g, wacc, n)) == \
        pytest.approx(ev, rel=1e-6)


def test_solvers_reject_degenerate_inputs():
    assert E.solve_implied_fcf_growth(None, 1.0, 0.1, 0.02, 10) is None
    assert E.solve_implied_fcf_growth(1e9, -5.0, 0.1, 0.02, 10) is None
    assert E.solve_implied_fcf_growth(1e9, 1.0, 0.02, 0.02, 10) is None  # spread
    assert E.solve_implied_eps_growth(100.0, 0.0, 0.09, 0.02, 10) is None
    assert E.solve_implied_exit_growth(1e9, None, 12.0, 1.0, 0.09, 10) is None


def test_unreachable_valuation_returns_none_not_a_wrong_number():
    """An EV far beyond what +150% growth supports must be unbracketed."""
    assert E.solve_implied_fcf_growth(1e15, 1.0, 0.10, 0.02, 10) is None


def test_forward_dcf_price_is_nan_safe():
    assert math.isnan(E.forward_dcf_price(None, 0.1, 0.1, 0.02, 10, 0, 100))
    assert math.isnan(E.forward_dcf_price(1e9, 0.1, 0.02, 0.02, 10, 0, 100))
    assert math.isnan(E.forward_dcf_price(1e9, 0.1, 0.1, 0.02, 10, 0, 0))


def test_forward_dcf_never_returns_negative_equity_value():
    """Net debt exceeding enterprise value floors equity at zero, not below."""
    v = E.forward_dcf_price(1e8, 0.0, 0.12, 0.02, 10, net_debt=50e9,
                            shares=1e9)
    assert v == 0.0


# --- terminal value --------------------------------------------------------
def test_terminal_value_share_is_a_fraction():
    s = E.terminal_value_share(3.5e9, 0.12, 0.086, 0.025, 10)
    assert 0.0 < s < 1.0


def test_terminal_share_rises_as_horizon_shortens():
    long_h = E.terminal_value_share(100.0, 0.08, 0.10, 0.02, 20)
    short_h = E.terminal_value_share(100.0, 0.08, 0.10, 0.02, 5)
    assert short_h > long_h


def test_implied_terminal_multiple_reconciles_the_two_terminals():
    """The Gordon terminal restated as an EV/EBITDA exit must reproduce the
    same terminal value."""
    fcf, ebitda, g, wacc, tgr, n = 3.523e9, 5.989e9, 0.128, 0.0864, 0.025, 10
    m = E.implied_terminal_multiple(fcf, ebitda, g, wacc, tgr, n)
    tv_direct = fcf * (1 + g) ** n * (1 + tgr) / (wacc - tgr)
    assert m * ebitda * (1 + g) ** n == pytest.approx(tv_direct)
    # Starbucks: a 2.5% perpetuity is worth far less than today's 21.6x.
    assert 8.0 < m < 12.0


def test_implied_terminal_multiple_guards_bad_inputs():
    assert E.implied_terminal_multiple(0, 5e9, 0.1, 0.09, 0.02, 10) is None
    assert E.implied_terminal_multiple(1e9, None, 0.1, 0.09, 0.02, 10) is None
    assert E.implied_terminal_multiple(1e9, 5e9, None, 0.09, 0.02, 10) is None
    assert E.implied_terminal_multiple(1e9, 5e9, 0.1, 0.02, 0.02, 10) is None


def test_sustainable_payout_follows_reinvestment_identity():
    # g = ROIC x (1 - payout)  =>  payout = 1 - g/ROIC
    assert E.sustainable_payout(0.025, 0.169) == pytest.approx(1 - 0.025 / 0.169)
    assert E.sustainable_payout(0.025, None) == 1.0
    assert E.sustainable_payout(0.05, 0.04) == 0.0      # cannot grow that fast


def test_terminal_pe_is_bounded():
    assert E.terminal_pe(0.061, 0.06, 1.0) == E.TERMINAL_PE_CAP
    assert E.terminal_pe(0.30, 0.0, 0.1) == E.TERMINAL_PE_FLOOR


# --- IRR -------------------------------------------------------------------
def test_implied_irr_inverts_the_dcf():
    """The IRR at growth g must be the discount rate that reproduces EV."""
    fcf, g, tgr, n = 3.5e9, 0.06, 0.025, 10
    ev = float(E.pv_fcf_total(fcf, g, 0.11, tgr, n))
    irr = E.implied_irr(fcf, g, ev, tgr, n)
    assert irr == pytest.approx(0.11, abs=1e-6)


# --- growth statistics -----------------------------------------------------
def test_series_cagr_basic():
    assert E.series_cagr([100.0, 110.0, 121.0], 2) == pytest.approx(0.10)


def test_series_cagr_anchors_on_last_finite_value():
    """A missing trailing year must not blank the whole row."""
    vals = [100.0, 110.0, 121.0, float("nan")]
    assert E.series_cagr(vals, 2) == pytest.approx(0.10)


def test_series_cagr_rejects_nonpositive_endpoints():
    assert E.series_cagr([-10.0, 5.0, 10.0], 2) is None
    assert E.series_cagr([10.0, 5.0, -10.0], 2) is None


def test_endpoint_cagr_spans_the_gap_over_missing_years():
    g, span = E.endpoint_cagr([100.0, float("nan"), 121.0])
    assert span == 2
    assert g == pytest.approx(0.10)


def test_trend_growth_uses_every_point():
    vals = [100.0 * 1.08 ** i for i in range(6)]
    assert E.trend_growth(vals) == pytest.approx(0.08, abs=1e-9)


def test_trend_growth_needs_three_positive_points():
    assert E.trend_growth([100.0, 110.0]) is None
    assert E.trend_growth([100.0, -5.0, 121.0]) is None


def test_growth_profile_baseline_is_the_ltm_anchored_cagr():
    """Regression: Starbucks EPS measured to its FY25 trough scored -16.8%;
    measured to the recovered LTM it is about -4%."""
    to_fy25 = E.growth_profile([2.83, 3.58, 3.31, 1.63], "EPS")
    to_ltm = E.growth_profile([2.83, 3.58, 3.31, 1.63, 2.39], "EPS")
    assert to_fy25["baseline"] == pytest.approx(-0.168, abs=0.005)
    assert to_ltm["baseline"] == pytest.approx(-0.041, abs=0.005)
    assert to_ltm["divergence"] > 0.05          # flagged as a lurching series


def test_classify_signal_band():
    assert E.classify_signal(0.15, 0.05) == "PRICED FOR OUTPERFORMANCE"
    assert E.classify_signal(0.05, 0.05) == "FAIRLY ANCHORED"
    assert E.classify_signal(0.01, 0.10) == "PRICED FOR DECLINE"
    assert E.classify_signal(0.10, None) == "NO BASELINE"
    assert E.classify_signal(None, 0.05) is None


# --- Monte Carlo -----------------------------------------------------------
def test_monte_carlo_is_reproducible():
    def run():
        rng = np.random.default_rng(1234)
        s = E.draw_samples(3.5e9, 2.39, 0.086, 0.094, 0.025, 21.6, 500, rng)
        return E.solve_mc(s, 129e9, 103.10, 6e9, 10)
    a, b = run(), run()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_lognormal_bases_never_go_negative():
    rng = np.random.default_rng(7)
    s = E.draw_samples(1.0e9, 1.0, 0.09, 0.10, 0.025, 12.0, 20000, rng)
    assert (s["fcf"] > 0).all()
    assert (s["eps"] > 0).all()
    assert (s["mult"] > 0).all()


def test_monte_carlo_median_tracks_the_point_estimate():
    """With symmetric-in-ratio draws the MC median should sit close to the
    deterministic answer rather than being skewed by the sampler."""
    ev, fcf, wacc, tgr, n = 129e9, 3.5e9, 0.086, 0.025, 10
    point = E.solve_implied_fcf_growth(ev, fcf, wacc, tgr, n)
    rng = np.random.default_rng(99)
    s = E.draw_samples(fcf, 2.39, wacc, 0.094, tgr, 21.6, 4000, rng)
    mc = E.solve_mc(s, ev, 103.10, 6e9, n)
    assert E.mc_stats(mc["fcf"])["p50"] == pytest.approx(point, abs=0.015)


def test_mc_stats_returns_none_when_nothing_converged():
    assert E.mc_stats(np.full(100, np.nan)) is None


def test_mc_stats_buckets_sum_to_one():
    rng = np.random.default_rng(3)
    s = E.draw_samples(3.5e9, 2.39, 0.086, 0.094, 0.025, 21.6, 2000, rng)
    mc = E.solve_mc(s, 129e9, 103.10, 6e9, 10)
    st = E.mc_stats(mc["fcf"])
    assert sum(st["buckets"].values()) == pytest.approx(1.0)


def test_zero_ebitda_yields_no_exit_method():
    rng = np.random.default_rng(5)
    s = E.draw_samples(3.5e9, 2.39, 0.086, 0.094, 0.025, 12.0, 200, rng)
    mc = E.solve_mc(s, 129e9, 103.10, None, 10)
    assert np.isnan(mc["ebitda"]).all()
