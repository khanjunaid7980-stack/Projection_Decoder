"""Render tests: run the whole Streamlit script headlessly for each ticker.

Streamlit executes every tab body on each run, so an exception raised while
rendering any chart, table or metric surfaces here. This is the layer that
catches what unit tests cannot — a `None` reaching a format string, a chart
built from an all-NaN series, a dtype that breaks a styler.
"""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from rdcf import data as D

from . import fixtures as fx

APP = "offline_app.py"          # resolved against this file's directory
TIMEOUT = 120


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    # st.cache_data survives between AppTest runs in one process, so a bundle
    # fetched by an earlier test would otherwise be served to a later one that
    # patched the fixtures differently.
    st.cache_data.clear()
    monkeypatch.setattr(D.yf, "Ticker", lambda s, *a, **k:
                        fx.FakeTicker(fx.SPECS.get(str(s).upper(),
                                                   fx.empty_spec)()))
    monkeypatch.setattr(D, "fetch_risk_free", lambda: 0.042)
    yield
    st.cache_data.clear()


def _run(ticker=None, **session):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    if ticker:
        at.session_state["ticker"] = ticker
    for k, v in session.items():
        at.session_state[k] = v
    at.run()
    return at


def _assert_clean(at, label):
    assert not at.exception, (
        f"{label} raised: "
        + "\n".join(str(e.value) + "\n" + (e.stack_trace or "")
                    for e in at.exception))


def test_landing_page_renders_without_a_ticker():
    at = _run()
    _assert_clean(at, "landing page")
    assert any("Reverse DCF" in t.value for t in at.title)


@pytest.mark.parametrize("ticker", ["SBUX", "BURN", "BRIT.L", "BANK", "NODATA"])
def test_every_ticker_renders_without_exceptions(ticker):
    """Healthy company, cash burner with no EBITDA, pence-quoted foreign
    listing, a bank, and a symbol with no data at all."""
    _assert_clean(_run(ticker), ticker)


def test_unknown_ticker_shows_a_helpful_error_not_a_crash():
    at = _run("NODATA")
    _assert_clean(at, "NODATA")
    assert any("Could not build a usable dataset" in e.value for e in at.error)


def test_sbux_headline_numbers_reach_the_page():
    at = _run("SBUX")
    _assert_clean(at, "SBUX")
    labels = {m.label: m.value for m in at.metric}
    assert "Market-implied growth" in labels
    assert "Verdict" in labels
    assert labels["Verdict"] in ("Priced rich", "Anchored", "Priced cheap")
    # Every method card reports an implied growth rate.
    assert sum(1 for m in at.metric if m.label == "Implied annual growth") == 3


def test_loss_maker_still_renders_all_six_tabs():
    at = _run("BURN")
    _assert_clean(at, "BURN")
    assert len(at.tabs) >= 6


@pytest.mark.parametrize("years,tgr_idx", [(5, 0), (15, 30)])
def test_extreme_horizon_and_terminal_growth_settings(years, tgr_idx):
    """The forecast slider at both ends, with terminal growth at 0% and 3%."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["ticker"] = "SBUX"
    at.run()
    at.slider[0].set_value(years)          # forecast period
    at.slider[1].set_value(tgr_idx / 10.0)  # terminal growth (%)
    at.run()
    _assert_clean(at, f"years={years} tgr={tgr_idx / 10.0}")


def test_wacc_below_terminal_growth_is_refused_cleanly():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["ticker"] = "SBUX"
    at.run()
    at.number_input(key="SBUX_wacc").set_value(2.0)   # below the 2.5% TGR
    at.run()
    _assert_clean(at, "wacc < tgr")
    assert any("must exceed the terminal growth rate" in e.value
               for e in at.error)


def test_zeroing_the_price_override_is_refused_cleanly():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["ticker"] = "SBUX"
    at.run()
    at.number_input(key="SBUX_price").set_value(0.0)
    at.run()
    _assert_clean(at, "price = 0")
    assert any("stock price" in e.value for e in at.error)


def test_normalised_and_sbc_bases_both_render():
    for choice in ("Normalised (median FCFF margin)", "SBC-charged FCFF"):
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.session_state["ticker"] = "SBUX"
        at.run()
        at.radio(key="SBUX_base").set_value(choice)
        at.run()
        _assert_clean(at, f"base={choice}")


def test_overrides_are_announced_when_they_differ():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["ticker"] = "SBUX"
    at.run()
    at.number_input(key="SBUX_price").set_value(150.0)
    at.run()
    _assert_clean(at, "price override")
    assert any("Manual overrides active" in i.value for i in at.info)


def test_financial_sector_ticker_is_warned_about():
    """A bank must be told the FCFF framework does not apply to it, rather
    than being handed a confident number built on a meaningless EV."""
    at = _run("BANK")
    _assert_clean(at, "BANK")
    body = " ".join(m.value for m in at.markdown)
    assert "Sector mismatch" in body
    assert "no economic meaning" in body
