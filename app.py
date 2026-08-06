"""Reverse DCF — Streamlit equity research terminal.

Back-solves the growth expectations embedded in a stock's price using three
return-consistent reverse-DCF methods, stress-tests them with a vectorised
Monte Carlo, cross-checks the answer against sell-side consensus, and
surrounds it with historical context, data-integrity checks, scenarios and an
analyst toolkit.

Run locally:  streamlit run app.py
Analytics, data plumbing and rendering live in the `rdcf` package; this file
is the Streamlit shell that wires them together.
"""

from __future__ import annotations

import traceback

import streamlit as st

from rdcf import analysis as A
from rdcf import data as D
from rdcf import engine as E
from rdcf import quality as Q
from rdcf import ui as U

EXAMPLES = ["SBUX", "AAPL", "MSFT", "NKE", "KO", "COST"]


# ---------------------------------------------------------------------------
# Cached wrappers (the cache lives here so the library stays framework-free)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_bundle(ticker: str) -> dict:
    return D.fetch_bundle(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_risk_free() -> float | None:
    return D.fetch_risk_free()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_analysis(*args, **kwargs):
    return A.run_analysis(*args, **kwargs)


# ---------------------------------------------------------------------------
# Base-cash-flow selection
# ---------------------------------------------------------------------------
def resolve_base(choice, fcff_in, bundle, norm, ccy):
    """Turn the user's base-cash-flow choice into (value, label, note).

    A reverse DCF compounds its starting cash flow for a decade, so which
    number starts the chain matters more than almost any other input. Making
    that an explicit, labelled choice beats silently using whatever the last
    twelve months happened to produce.
    """
    fcff_sbc = bundle.get("fcff_sbc")
    normalised = norm.get("normalised") if norm.get("available") else None

    if choice == "Normalised (median FCFF margin)" and normalised:
        return (normalised,
                f"normalised FCFF {U.money_m(normalised, ccy)} "
                f"(median {U.pct(norm['median_margin'])} FCFF margin on LTM "
                "revenue)", None)
    if choice == "SBC-charged FCFF" and fcff_sbc is not None:
        return (fcff_sbc,
                f"SBC-charged FCFF {U.money_m(fcff_sbc, ccy)} "
                "(LTM FCFF less stock compensation)", None)

    # Default: LTM, with a NOPAT fallback when trailing FCFF is negative.
    if fcff_in is not None and fcff_in <= 0:
        ebit, tax = bundle.get("ebit"), bundle.get("tax_rate")
        if ebit is not None and tax is not None and ebit > 0:
            proxy = ebit * (1.0 - tax)
            return (proxy,
                    f"NOPAT proxy {U.money_m(proxy, ccy)} = EBIT x (1 − tax)",
                    f"LTM FCFF is negative ({U.money_m(fcff_in, ccy)}). "
                    f"Substituting the NOPAT proxy EBIT x (1 − {tax:.2f}) = "
                    f"{U.money_m(proxy, ccy)} for all FCFF-based "
                    "calculations.")
        return (None, "unavailable",
                "LTM FCFF is negative and the EBIT x (1 − tax) proxy could "
                "not be built (EBIT or tax rate missing). FCFF-based methods "
                "are unavailable.")
    return (fcff_in,
            f"LTM FCFF {U.money_m(fcff_in, ccy)}" if fcff_in is not None
            else "unavailable", None)


def landing_page():
    st.title("Reverse DCF — what growth is the market pricing in?")
    st.markdown(
        "Rather than guessing what a stock is *worth*, this tool back-solves "
        "the **growth rate already embedded in today's price** using three "
        "return-consistent reverse-DCF methods, stress-tests the answer with "
        "a Monte Carlo simulation, and cross-checks it against what sell-side "
        "analysts actually forecast.\n\n"
        "**Enter a ticker in the sidebar and press Run.** All data is fetched "
        "free from Yahoo Finance — no API keys, no logins.")
    st.subheader("What you get")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**The question reversed**\n\nEvery DCF needs a growth "
                "forecast nobody can make. This one takes the price as given "
                "and reports the growth it requires — a testable claim "
                "instead of a guess.")
    c2.markdown("**Scored against the record**\n\nImplied growth is compared "
                "with what the company has actually delivered, measured to "
                "the trailing twelve months, and with what analysts forecast.")
    c3.markdown("**Told when not to trust it**\n\nCurrency mismatches, stale "
                "statements, share-count breaks, off-trend base years and "
                "terminal-value dominance are checked before you read a "
                "single number.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Reverse DCF", page_icon="📉", layout="wide")

    st.sidebar.title("📉 Reverse DCF")
    with st.sidebar.form("ticker_form", clear_on_submit=False):
        ticker_in = st.text_input("Stock ticker", placeholder="e.g. SBUX")
        submitted = st.form_submit_button("▶  Run analysis", type="primary",
                                          width="stretch")
    if submitted:
        if ticker_in.strip():
            st.session_state["ticker"] = ticker_in.strip().upper()
        else:
            st.sidebar.warning("Enter a ticker first.")
    st.sidebar.caption("Examples")
    for row in (EXAMPLES[:3], EXAMPLES[3:]):
        for col, sym in zip(st.sidebar.columns(len(row)), row):
            if col.button(sym, key=f"ex_{sym}", width="stretch"):
                st.session_state["ticker"] = sym

    ticker = st.session_state.get("ticker")
    if not ticker:
        landing_page()
        st.stop()

    with st.spinner(f"Fetching {ticker}…"):
        bundle = cached_bundle(ticker)
    if not bundle["ok"]:
        missing = ", ".join(bundle.get("fetch_log") or []) or "no data returned"
        U.error(f"Could not build a usable dataset for **{ticker}** "
                 f"({missing}). Check the symbol — Yahoo needs the exchange "
                 "suffix for non-US listings, for example `SAP.DE` or "
                 "`BARC.L`.")
        st.stop()

    ccy_code = bundle.get("fin_ccy") or bundle.get("trade_ccy") or "USD"
    ccy = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}.get(ccy_code, "")
    ccy = ccy or f"{ccy_code} "

    # ----------------------------- overrides -------------------------------
    with st.sidebar.expander("Override fetched data"):
        st.caption("Pre-filled from the data source. Edit any value to "
                   "override it.")
        if st.button("↺ Reset to fetched values", key=f"{ticker}_reset",
                     width="stretch"):
            for k in list(st.session_state):
                if k.startswith(f"{ticker}_"):
                    del st.session_state[k]
            st.rerun()
        price = U.override_input(f"Stock price ({ccy}/share)", bundle["price"],
                                 1.0, f"{ticker}_price")
        shares = U.override_input("Shares outstanding (millions)",
                                  bundle["shares"], 1e6, f"{ticker}_shares")
        fcff_in = U.override_input(
            f"LTM FCFF ({ccy} millions) — OCF + after-tax interest − capex",
            bundle["fcff"], 1e6, f"{ticker}_fcff")
        eps = U.override_input(f"LTM diluted EPS ({ccy}/share)", bundle["eps"],
                               1.0, f"{ticker}_eps")
        ebitda = U.override_input(f"LTM EBITDA ({ccy} millions)",
                                  bundle["ebitda"], 1e6, f"{ticker}_ebitda")
        net_debt = U.override_input(f"Net debt ({ccy} millions, debt − cash)",
                                    bundle["net_debt"], 1e6,
                                    f"{ticker}_netdebt")
        revenue = U.override_input(f"LTM revenue ({ccy} millions)",
                                   bundle["revenue"], 1e6, f"{ticker}_rev")
        ebit = U.override_input(f"LTM EBIT ({ccy} millions)", bundle["ebit"],
                                1e6, f"{ticker}_ebit")
        tax_in = U.override_input("Effective tax rate (%)", bundle["tax_rate"],
                                  0.01, f"{ticker}_tax")
        beta_in = U.override_input("Beta", bundle["beta"], 1.0,
                                   f"{ticker}_beta")

    bundle = dict(bundle)
    bundle["revenue"], bundle["ebit"] = revenue, ebit
    bundle["tax_rate"] = (min(max(tax_in, 0.0), 0.99) if tax_in is not None
                          else None)
    bundle["beta"] = beta_in

    # Overriding an input silently while the header still shows the fetched
    # figure is how a stale number ends up in a client memo.
    edited = [name for name, used, fetched in (
        ("price", price, bundle["price"]), ("shares", shares, bundle["shares"]),
        ("FCFF", fcff_in, bundle["fcff"]), ("EPS", eps, bundle["eps"]),
        ("EBITDA", ebitda, bundle["ebitda"]),
        ("net debt", net_debt, bundle["net_debt"]))
        if used is not None and fetched is not None
        and abs(used - fetched) > 1e-6 * max(1.0, abs(fetched))]

    # -------------------------- validation ---------------------------------
    problems = []
    if price is None or price <= 0:
        problems.append("stock price (must be > 0)")
    if shares is None or shares <= 0:
        problems.append("shares outstanding (must be > 0)")
    if net_debt is None:
        problems.append("net debt")
    if problems:
        U.error("Cannot run the analysis without a valid: "
                 + ", ".join(problems) + ". Fix these under **Override "
                 "fetched data** in the sidebar.")
        st.stop()

    # ------------------------ model parameters -----------------------------
    st.sidebar.subheader("Model parameters")
    years = st.sidebar.slider("Forecast period (years)", 5, 15, 10)

    rf = cached_risk_free()
    cc = A.cost_of_capital(price, shares, bundle, rf if rf is not None else 0.04)
    coe = cc["coe"]

    wacc_default = round(cc["wacc"] * 100, 2)
    wacc_pct = st.sidebar.number_input(
        "WACC (%)", min_value=0.1, max_value=50.0,
        value=U.bounded(wacc_default, 0.1, 50.0), step=0.25,
        key=f"{ticker}_wacc")
    wacc = wacc_pct / 100.0
    rf_note = (f"{cc['rf'] * 100:.2f}%"
               + ("" if rf is not None else " (fallback — ^TNX failed)"))
    beta_note = (f"{cc['beta']:.2f}"
                 + (" (assumed)" if cc["beta_assumed"] else ""))
    st.sidebar.caption(
        f"CoE (CAPM) = rf {rf_note} + beta {beta_note} x {E.ERP * 100:.1f}% "
        f"ERP = {U.pct(coe, 2)} · Kd = {U.pct(cc['kd'], 2)} "
        f"({cc['kd_basis']}) · D/V = {cc['d_v'] * 100:.0f}% → WACC = "
        f"{wacc_default:.2f}% (bounded [{E.WACC_FLOOR * 100:.0f}%, "
        f"{E.WACC_CAP * 100:.0f}%]). The earnings method always discounts at "
        f"the CoE; the WACC override drives the FCFF and EBITDA methods."
        + (" **:orange[Manual WACC override active.]**"
           if abs(wacc_pct - wacc_default) > 1e-9 else ""))

    tgr = st.sidebar.slider("Terminal growth rate (%)", 0.0, 4.5, 2.5, 0.1,
                            format="%.1f%%") / 100.0
    if tgr > E.TGR_SOFT_CAP:
        st.sidebar.warning("**Terminal growth above 3.5% exceeds long-run "
                           "nominal GDP consensus and inflates implied values "
                           "materially.** Proceeding — interpret with care.")

    cur_mult = bundle.get("current_ev_ebitda")
    mult_default = U.bounded(round(cur_mult, 1), 4.0, 30.0) if cur_mult \
        else 12.0
    exit_multiple = st.sidebar.slider(
        "Terminal EV/EBITDA multiple (x)", 4.0, 30.0, mult_default, 0.5,
        format="%.1fx",
        help="Defaults to the company's own current EV/EBITDA so Method 3 "
             "solves for growth alone. Lowering it below today's multiple "
             "asks what growth is needed to survive a de-rating.")
    if cur_mult:
        st.sidebar.caption(f"Current EV/EBITDA is {cur_mult:.1f}x.")

    # --------------------------- base cash flow ----------------------------
    norm = A.normalise_base(bundle, "fcff")
    base_options = ["LTM FCFF"]
    if norm.get("available"):
        base_options.append("Normalised (median FCFF margin)")
    if bundle.get("fcff_sbc") is not None:
        base_options.append("SBC-charged FCFF")
    base_choice = st.sidebar.radio(
        "FCFF base", base_options, index=0, key=f"{ticker}_base",
        help="The starting cash flow the model compounds. A trailing year "
             "distorted by a restructuring, a strike or a one-off tax item "
             "propagates through the entire valuation.")
    fcf0, base_label, base_note = resolve_base(base_choice, fcff_in, bundle,
                                               norm, ccy)
    if norm.get("available") and norm.get("deviation") is not None:
        st.sidebar.caption(
            f"LTM FCFF margin {U.pct(norm['ltm_margin'])} vs "
            f"{norm['n']}-period median {U.pct(norm['median_margin'])} "
            f"({norm['deviation'] * 100:+.0f}%).")

    n_sims = st.sidebar.selectbox("Monte Carlo simulations",
                                  [1000, 2000, 5000, 10000], index=1)

    if wacc - tgr < E.MIN_SPREAD:
        U.error(f"WACC ({U.pct(wacc)}) must exceed the terminal growth rate "
                 f"({U.pct(tgr)}) for the Gordon-growth terminal value to be "
                 "defined. Raise WACC or lower terminal growth.")
        st.stop()

    # ----------------------------- analysis --------------------------------
    payout = E.sustainable_payout(tgr, bundle.get("roic"))
    hist_g = ((bundle.get("growth") or {}).get("fcff") or {}).get("baseline")
    with st.spinner("Solving…"):
        res = cached_analysis(price, shares, net_debt, fcf0, eps, ebitda,
                              bundle["revenue"], bundle["ocf"],
                              bundle["net_income"], fcff_in, wacc, coe, tgr,
                              years, exit_multiple, n_sims, hist_g,
                              payout, bundle.get("roic"))
    ev, mcap = res["ev"], price * shares
    sig = A.compute_signals(bundle, res["stats"], res["point"])
    cross = A.consensus_cross_check(bundle, res, price, eps)
    checks, confidence = Q.integrity_checks(bundle, price, shares, eps, ebitda,
                                            net_debt, res, exit_multiple, norm)

    # ---------------------------- scenarios --------------------------------
    cons = res["consensus"]
    base_g = round((cons if cons is not None else 0.06) * 100, 1)
    with st.sidebar.expander("Scenarios (bear / base / bull)"):
        st.caption("Growth sits 5pp either side of the implied consensus, "
                   "with a smaller WACC flex so the two shocks do not "
                   "compound into an implausible range.")
        defaults = [
            ("Bear", U.bounded(base_g - 5.0, -30.0, 60.0),
             U.bounded(wacc * 100 + 1.5, 1.0, 50.0)),
            ("Base", U.bounded(base_g, -30.0, 60.0),
             U.bounded(wacc * 100, 1.0, 50.0)),
            ("Bull", U.bounded(base_g + 5.0, -30.0, 60.0),
             U.bounded(max(wacc * 100 - 1.0, tgr * 100 + 0.6), 1.0, 50.0)),
        ]
        scenarios = []
        for col, (name, g_d, w_d) in zip(st.columns(3), defaults):
            with col:
                st.markdown(f"**{name}**")
                g_s = st.number_input("g %", value=g_d, step=0.5,
                                      min_value=-30.0, max_value=60.0,
                                      key=f"{ticker}_{name}_g") / 100.0
                w_s = st.number_input("WACC %", value=w_d, step=0.25,
                                      min_value=1.0, max_value=50.0,
                                      key=f"{ticker}_{name}_w") / 100.0
                scenarios.append((name, g_s, w_s))

    # ------------------------------ render ---------------------------------
    U.render_header(ticker, bundle, price, mcap, ev, confidence, ccy)
    if base_note:
        U.warning(base_note)
    if edited:
        U.info(f"**Manual overrides active:** {', '.join(edited)}. Figures "
                "below use your values, not the fetched ones. Use *Reset to "
                "fetched values* in the sidebar to clear them.")

    U.render_executive_summary(bundle, res, sig, cross, wacc, years)

    warn_ct = sum(1 for lv, _, _ in checks if lv == "warn")
    note_ct = sum(1 for lv, _, _ in checks if lv == "note")
    with st.expander(f"🛡️ Data integrity checks — {warn_ct} warning(s), "
                     f"{note_ct} note(s)", expanded=warn_ct > 0):
        for lv, label, detail in checks:
            icon = {"pass": "✅", "note": "ℹ️", "warn": "⚠️"}[lv]
            st.markdown(f"{icon} **{label}** — {detail}")

    memo = Q.build_memo(ticker, bundle, res, sig, cross, price, shares,
                        net_debt, fcf0, eps, ebitda, wacc, coe, tgr, years,
                        exit_multiple, n_sims, scenarios, checks, confidence,
                        base_label)
    st.download_button("⬇️ Download analyst memo (Markdown)", data=memo,
                       file_name=f"{ticker}_reverse_dcf_memo.md",
                       mime="text/markdown")

    tabs = st.tabs(["📋 Company snapshot", "📜 Historical deep dive",
                    "🔁 Reverse DCF results", "🎲 Monte Carlo",
                    "🌡️ Sensitivity & scenarios", "🧰 Analyst toolkit"])
    with tabs[0]:
        U.render_snapshot(ticker, bundle, price, shares, eps, ebitda, net_debt,
                          ev, ccy)
    with tabs[1]:
        U.render_history(bundle, ccy)
    with tabs[2]:
        U.render_reverse_dcf(bundle, res, sig, cross, price, shares, net_debt,
                             fcf0, eps, ebitda, wacc, coe, tgr, years,
                             exit_multiple, base_label, scenarios, ccy)
    with tabs[3]:
        U.render_monte_carlo(bundle, res, n_sims, tgr, base_label)
    with tabs[4]:
        U.render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt,
                             shares, scenarios, base_label, ccy)
    with tabs[5]:
        U.render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0,
                         eps, wacc, coe, tgr, years, ccy)

    st.caption("Data: Yahoo Finance via yfinance, cached for one hour. This "
               "tool frames market expectations; it is not investment advice.")


if __name__ == "__main__":
    try:
        main()
    except Exception:                                       # noqa: BLE001
        # A research terminal should never present a raw traceback to the user.
        U.error("Something went wrong while rendering this analysis. The "
                 "details are below — please report them with the ticker you "
                 "were looking at.")
        st.code(traceback.format_exc(), language="text")
