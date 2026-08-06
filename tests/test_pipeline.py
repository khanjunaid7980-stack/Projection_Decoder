"""End-to-end tests: fixtures -> fetch -> analysis -> signals -> memo.

These drive the same code path the Streamlit app does, so a regression in
parsing, cost of capital, ROIC or the signal layer fails here rather than in
front of a user.
"""

import math

import pytest

from rdcf import analysis as A
from rdcf import data as D
from rdcf import engine as E
from rdcf import quality as Q
from rdcf import ui as U

from . import fixtures as fx


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Every test in this module runs against fixtures, never the network."""
    monkeypatch.setattr(D.yf, "Ticker", lambda s, *a, **k:
                        fx.FakeTicker(fx.SPECS.get(str(s).upper(),
                                                   fx.empty_spec)()))


@pytest.fixture
def sbux():
    return D.fetch_bundle("SBUX")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_ltm_is_summed_from_four_quarters(sbux):
    assert sbux["ok"]
    assert sbux["revenue"] == pytest.approx(37_600e6)     # 9.3+8.9+9.8+9.6
    assert sbux["ebit"] == pytest.approx(4_189e6)
    assert sbux["ocf"] == pytest.approx(5_400e6)
    assert sbux["capex"] == pytest.approx(2_350e6)        # sign-normalised
    assert sbux["basis"]["revenue"].startswith("LTM")


def test_fcff_adds_back_after_tax_interest(sbux):
    expected = (sbux["ocf"] + sbux["interest"] * (1 - sbux["tax_rate"])
                - sbux["capex"])
    assert sbux["fcff"] == pytest.approx(expected)
    assert sbux["fcff"] > sbux["fcf"]


def test_sbc_charged_base_is_lower(sbux):
    assert sbux["fcff_sbc"] == pytest.approx(sbux["fcff"] - sbux["sbc"])


def test_net_debt_and_ev(sbux):
    assert sbux["net_debt"] == pytest.approx(16_074.8e6 - 3_719.8e6)
    ev = sbux["price"] * sbux["shares"] + sbux["net_debt"]
    assert ev == pytest.approx(129.5e9, rel=0.01)


# ---------------------------------------------------------------------------
# The negative-equity ROIC bug
# ---------------------------------------------------------------------------
def test_invested_capital_uses_operating_assets_not_book_equity(sbux):
    """Starbucks carries roughly -$8bn of book equity. The old equity+debt-cash
    route produced ~$4.8bn of invested capital and a 67% ROIC; measuring from
    operating assets gives a defensible mid-teens figure."""
    assert sbux["equity"] < 0
    assert sbux["invested_capital"] > 15e9
    assert "operating assets" in sbux["invested_capital_basis"]
    assert 0.10 < sbux["roic"] < 0.25


def test_book_equity_route_still_used_when_equity_is_positive():
    brit = D.fetch_bundle("BRIT.L")
    assert brit["invested_capital"] is not None
    assert brit["roic"] is not None and brit["roic"] > 0


def test_operating_invested_capital_rejects_nonsense():
    assert D.operating_invested_capital(None, 0, 0, 0) is None
    assert D.operating_invested_capital(1e9, 5e9, 5e9, 0) is None  # negative


# ---------------------------------------------------------------------------
# Growth baselines
# ---------------------------------------------------------------------------
def test_growth_baseline_is_measured_to_ltm_not_the_stale_fiscal_year(sbux):
    """The FY22->FY25 endpoint scored EPS at -16.8% a year because FY25 was a
    restructuring trough. Anchoring on the LTM the company has already
    recovered to gives a defensible baseline."""
    eps_prof = sbux["growth"]["eps"]
    assert eps_prof["baseline"] > -0.10
    assert eps_prof["baseline"] == pytest.approx(-0.041, abs=0.01)
    assert eps_prof["n"] == 5              # four fiscal years plus LTM


def test_growth_profiles_exist_for_every_scored_metric(sbux):
    for key in ("revenue", "fcff", "eps", "ebitda"):
        assert sbux["growth"][key]["baseline"] is not None


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------
def test_consensus_is_parsed(sbux):
    c = sbux["consensus"]
    assert c["target_mean"] == pytest.approx(107.65)
    assert c["forward_eps"] == pytest.approx(2.60)
    assert c["eps_growth_lt"] == pytest.approx(0.095)


def test_consensus_degrades_when_estimates_are_absent():
    burn = D.fetch_bundle("BURN")
    assert burn["consensus"]["target_mean"] is None       # no crash


# ---------------------------------------------------------------------------
# Cost of capital
# ---------------------------------------------------------------------------
def test_wacc_is_between_kd_and_coe(sbux):
    cc = A.cost_of_capital(sbux["price"], sbux["shares"], sbux, 0.042)
    after_tax_kd = cc["kd"] * (1 - cc["tax_for_wacc"])
    assert after_tax_kd < cc["wacc"] < cc["coe"]
    assert 0 < cc["d_v"] < 1


def test_wacc_falls_back_to_coe_without_debt():
    b = {"beta": 1.0, "total_debt": None, "net_debt": None, "interest": None,
         "tax_rate": 0.21}
    cc = A.cost_of_capital(100.0, 1e9, b, 0.04)
    assert cc["d_v"] == 0.0
    assert cc["wacc"] == pytest.approx(cc["coe"])


# ---------------------------------------------------------------------------
# Base normalisation
# ---------------------------------------------------------------------------
def test_normalisation_reports_a_clean_base_for_sbux(sbux):
    """SBUX's LTM FCFF margin sits on its own median, so normalisation should
    confirm the base rather than move it."""
    norm = A.normalise_base(sbux, "fcff")
    assert norm["available"]
    assert abs(norm["deviation"]) < 0.15
    assert norm["normalised"] == pytest.approx(sbux["fcff"], rel=0.2)


def test_normalisation_unavailable_without_enough_history():
    assert not A.normalise_base({"hist_ltm": {}, "revenue": None},
                                "fcff")["available"]


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------
@pytest.fixture
def sbux_run(sbux):
    cc = A.cost_of_capital(sbux["price"], sbux["shares"], sbux, 0.042)
    payout = E.sustainable_payout(0.025, sbux["roic"])
    res = A.run_analysis(
        sbux["price"], sbux["shares"], sbux["net_debt"], sbux["fcff"],
        sbux["eps"], sbux["ebitda"], sbux["revenue"], sbux["ocf"],
        sbux["net_income"], sbux["fcf"], cc["wacc"], cc["coe"], 0.025, 10,
        sbux["current_ev_ebitda"], 2000,
        sbux["growth"]["fcff"]["baseline"], payout, sbux["roic"])
    return sbux, cc, res


def test_all_three_methods_solve_for_sbux(sbux_run):
    _, _, res = sbux_run
    for key in ("fcf", "eps", "ebitda"):
        assert res["point"][key] is not None
        assert res["stats"][key] is not None
        assert res["stats"][key]["converged"] > 0.9 * res["stats"][key]["total"]


def test_implied_growth_is_economically_plausible(sbux_run):
    """SBUX at ~43x trailing earnings must imply real growth, but a
    double-digit-to-twenties answer, not a nonsensical one."""
    _, _, res = sbux_run
    assert 0.05 < res["consensus"] < 0.25
    for key in ("fcf", "eps", "ebitda"):
        assert -0.10 < res["point"][key] < 0.40


def test_exit_multiple_at_the_current_multiple_isolates_growth(sbux_run):
    """With the exit multiple set to today's, Method 3 solves for growth alone
    and should land near the FCFF answer rather than being dragged by an
    assumed de-rating."""
    _, _, res = sbux_run
    assert abs(res["point"]["ebitda"] - res["point"]["fcf"]) < 0.10


def test_terminal_value_share_is_reported(sbux_run):
    _, _, res = sbux_run
    assert res["tv_share"] is not None
    assert 0.4 < res["tv_share"] < 0.95


def test_sensitivity_grids_are_numeric(sbux_run):
    _, _, res = sbux_run
    for grid in (res["t1"], res["t2"]):
        assert grid.notna().any().any()
        assert all(str(d).startswith("float") for d in grid.dtypes)


def test_signals_score_against_the_right_baselines(sbux_run):
    sbux, _, res = sbux_run
    sig = A.compute_signals(sbux, res["stats"], res["point"])
    assert sig["usable"] == 3
    assert sig["verdict"] in E.VERDICT_MEANING
    # EPS must be scored against EPS history, not against a revenue proxy.
    assert not sig["per_method"]["eps"]["proxied"]
    assert "diluted EPS" in sig["per_method"]["eps"]["hist_label"]


def test_cross_check_compares_implied_growth_with_the_street(sbux_run):
    sbux, _, res = sbux_run
    cross = A.consensus_cross_check(sbux, res, sbux["price"], sbux["eps"])
    assert cross["available"]
    assert cross["reference"] == pytest.approx(0.095)
    assert cross["gap"] == pytest.approx(res["consensus"] - 0.095)
    assert cross["target_upside"] == pytest.approx(107.65 / 103.10 - 1)


def test_memo_renders_without_placeholders(sbux_run):
    sbux, cc, res = sbux_run
    sig = A.compute_signals(sbux, res["stats"], res["point"])
    cross = A.consensus_cross_check(sbux, res, sbux["price"], sbux["eps"])
    checks, conf = Q.integrity_checks(sbux, sbux["price"], sbux["shares"],
                                      sbux["eps"], sbux["ebitda"],
                                      sbux["net_debt"], res,
                                      sbux["current_ev_ebitda"],
                                      A.normalise_base(sbux, "fcff"))
    memo = Q.build_memo("SBUX", sbux, res, sig, cross, sbux["price"],
                        sbux["shares"], sbux["net_debt"], sbux["fcff"],
                        sbux["eps"], sbux["ebitda"], cc["wacc"], cc["coe"],
                        0.025, 10, 21.6, 2000,
                        [("Bear", 0.05, 0.10), ("Base", 0.13, 0.086),
                         ("Bull", 0.18, 0.075)], checks, conf, "LTM FCFF")
    assert "Starbucks" in memo and "Verdict" in memo
    assert "None" not in memo
    assert conf in ("HIGH", "MEDIUM", "LOW")


# ---------------------------------------------------------------------------
# Adversarial tickers
# ---------------------------------------------------------------------------
def test_unknown_ticker_is_rejected_not_half_rendered():
    b = D.fetch_bundle("NODATA")
    assert not b["ok"]


def test_loss_maker_degrades_without_crashing():
    b = D.fetch_bundle("BURN")
    assert b["ok"]
    assert b["fcff"] < 0                      # burning cash
    assert b["ebitda"] is None                # no EBITDA row at all
    cc = A.cost_of_capital(b["price"], b["shares"], b, 0.042)
    res = A.run_analysis(b["price"], b["shares"], b["net_debt"], b["fcff"],
                         b["eps"], b["ebitda"], b["revenue"], b["ocf"],
                         b["net_income"], b["fcf"], cc["wacc"], cc["coe"],
                         0.025, 10, 12.0, 500, None)
    # Negative FCFF and negative EPS: nothing should solve, nothing should blow up.
    assert res["point"]["fcf"] is None
    assert res["point"]["eps"] is None
    assert res["consensus"] is None or math.isfinite(res["consensus"])
    sig = A.compute_signals(b, res["stats"], res["point"])
    assert sig["verdict"] is None


def test_loss_maker_weights_exclude_the_fcf_method():
    b = D.fetch_bundle("BURN")
    weights, reason, _ = A.consensus_weights(b["fcf"], b["ocf"],
                                             b["net_income"])
    assert weights["fcf"] == 0.0
    assert "negative" in reason


def test_pence_quoted_listing_is_converted_to_pounds():
    b = D.fetch_bundle("BRIT.L")
    assert b["price"] == pytest.approx(18.0)          # 1800p -> GBP 18
    assert b["trade_ccy"] == "GBP"
    assert "pence" in b["basis"]["price"]


def test_integrity_flags_a_financial_sector_ticker():
    b = D.fetch_bundle("SBUX")
    b = dict(b, sector="Financial Services")
    checks, conf = Q.integrity_checks(b, 103.1, 1.136e9, 2.39, 5.989e9, 12.4e9)
    labels = [lab for lv, lab, _ in checks if lv == "warn"]
    assert any("Sector mismatch" in lab for lab in labels)
    assert conf in ("MEDIUM", "LOW")


def test_negative_equity_is_explained_not_hidden(sbux):
    checks, _ = Q.integrity_checks(sbux, sbux["price"], sbux["shares"],
                                   sbux["eps"], sbux["ebitda"],
                                   sbux["net_debt"])
    assert any("Negative book equity" in lab for _, lab, _ in checks)


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
def test_pct_floor_never_prints_a_misleading_zero():
    assert U.pct_floor(0.0003) == "<1%"
    assert U.pct_floor(0.9998) == ">99%"
    assert U.pct_floor(0.0) == "0%"
    assert U.pct_floor(None) == "N/A"


def test_earnings_quality_flags_cover_every_row(sbux):
    flags = U.earnings_quality_flags(sbux)
    assert len(flags) == 6
    assert all(row[3] in ("Pass", "FLAG", "No data") for row in flags)


def test_hist_df_is_float_typed(sbux):
    df = U.hist_df(sbux, ["net_income", "shares"])
    assert df is not None
    assert all(str(d).startswith("float") for d in df.dtypes)
