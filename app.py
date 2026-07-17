"""
Reverse DCF — Streamlit equity research terminal.

Back-solves the growth expectations embedded in a stock's current price
using three return-consistent reverse-DCF methods, stress-tests them with a
vectorized Monte Carlo simulation, and surrounds the answer with historical
context, data-integrity checks, scenarios, and an analyst toolkit.

Valuation architecture (all three methods solve for the growth that earns
the investor their required return — they are directly comparable):
  Method 1  FCFF (OCF + after-tax interest - capex) vs enterprise value,
            discounted at a true WACC = E/V*CoE + D/V*Kd*(1-tax).
  Method 2  Diluted EPS vs share price, discounted at the CAPM cost of
            equity, exiting at a capped fundamental P/E.
  Method 3  FCFF stream plus an exit-multiple terminal value
            (multiple x year-N EBITDA) vs enterprise value, at WACC.

Free to run: all data comes from Yahoo Finance via yfinance. No API keys,
no logins, no paid services. Deployable as-is on Streamlit Community Cloud.
"""

import datetime
import math
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from scipy.stats import triang

# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------
G_LO, G_HI = -0.50, 1.50          # bisection search range for implied growth
BISECT_ITERS = 300
MIN_SPREAD = 0.0025               # minimum (discount rate - TGR) for Gordon TV
TERMINAL_PE_CAP = 35.0
COE_FLOOR, COE_CAP = 0.06, 0.20   # CAPM cost-of-equity bounds
WACC_FLOOR, WACC_CAP = 0.05, 0.18
ERP = 0.055
TGR_SOFT_CAP = 0.035              # warn (don't block) above long-run GDP
MC_SEED = 20240613                # fixed seed -> reproducible, cache-friendly
STALE_DAYS = 270                  # LTM statement age that triggers a warning

METHOD_NAMES = {"fcf": "FCFF-Based", "eps": "Earnings-Based",
                "ebitda": "EV/EBITDA Exit"}
METHOD_COLORS = {"fcf": "#1f77b4", "eps": "#ff7f0e", "ebitda": "#2ca02c"}

BOUNDS_TOOLTIP = ("The bisection solver searched growth rates from -50% to "
                  "+150% per year and could not find one that reproduces "
                  "today's valuation. The market may be pricing in growth "
                  "beyond these model bounds, or the input base value makes "
                  "the method unsolvable.")


# ---------------------------------------------------------------------------
# Valuation engine
# ---------------------------------------------------------------------------
def pv_growing_stream(base, g, disc, years):
    """PV of base*(1+g)^t for t=1..N discounted at `disc` (closed form)."""
    x = (1.0 + g) / (1.0 + disc)
    near_one = np.abs(1.0 - x) < 1e-10
    denom = np.where(near_one, 1.0, 1.0 - x)
    series = np.where(near_one, float(years), x * (1.0 - x ** years) / denom)
    return base * series


def pv_fcf_total(fcf0, g, wacc, tgr, years):
    """PV of an N-year FCFF stream plus Gordon Growth terminal value."""
    stream = pv_growing_stream(fcf0, g, wacc, years)
    tv = fcf0 * (1.0 + g) ** years * (1.0 + tgr) / (wacc - tgr)
    return stream + tv / (1.0 + wacc) ** years


def pv_eps_total(eps0, g, coe, tgr, years):
    """PV per share of an N-year EPS stream plus a capped terminal P/E exit."""
    spread = coe - tgr
    pe = np.where(spread > 1e-9,
                  np.minimum(1.0 / np.maximum(spread, 1e-9), TERMINAL_PE_CAP),
                  TERMINAL_PE_CAP)
    return pv_eps_with_pe(eps0, g, coe, pe, years)


def pv_eps_with_pe(eps0, g, coe, pe, years):
    """PV per share of an N-year EPS stream exiting at an explicit P/E."""
    stream = pv_growing_stream(eps0, g, coe, years)
    tv = eps0 * (1.0 + g) ** years * pe
    return stream + tv / (1.0 + coe) ** years


def pv_exit_total(fcf0, ebitda0, exit_multiple, g, wacc, years):
    """PV of an interim FCFF stream plus a discounted exit-multiple terminal
    value (exit_multiple x year-N EBITDA). Both grow at the same rate g, so
    the solved growth earns the investor WACC — return-consistent with the
    other methods. fcf0 may be 0/None (terminal-only variant)."""
    base = fcf0 if fcf0 is not None else 0.0
    stream = pv_growing_stream(base, g, wacc, years) if np.any(base) else 0.0
    tv = exit_multiple * ebitda0 * (1.0 + g) ** years
    return stream + tv / (1.0 + wacc) ** years


def bisect_growth(pv_func, target, lo=G_LO, hi=G_HI, iters=BISECT_ITERS):
    """Scalar bisection on a monotonically increasing pv_func. None if unbracketed."""
    f_lo = pv_func(lo) - target
    f_hi = pv_func(hi) - target
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)):
        return None
    if f_lo > 0 or f_hi < 0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if pv_func(mid) - target < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years):
    if ev is None or fcf0 is None or fcf0 <= 0 or ev <= 0:
        return None
    if wacc - tgr < MIN_SPREAD:
        return None
    return bisect_growth(lambda g: pv_fcf_total(fcf0, g, wacc, tgr, years), ev)


def solve_implied_eps_growth(price, eps0, coe, tgr, years):
    if price is None or eps0 is None or eps0 <= 0 or price <= 0:
        return None
    return bisect_growth(lambda g: pv_eps_total(eps0, g, coe, tgr, years), price)


def solve_implied_exit_growth(ev, ebitda0, exit_multiple, fcf0, wacc, years):
    """Method 3: growth of the business (FCFF and EBITDA together) such that
    interim FCFF plus the discounted exit proceeds repay today's EV at WACC."""
    if (ev is None or ev <= 0 or ebitda0 is None or ebitda0 <= 0
            or exit_multiple <= 0 or wacc is None or wacc <= 0):
        return None
    base = fcf0 if (fcf0 is not None and fcf0 > 0) else None
    return bisect_growth(
        lambda g: float(pv_exit_total(base, ebitda0, exit_multiple, g, wacc,
                                      years)), ev)


def breakeven_ebitda_cagr(ev, exit_multiple, ebitda0, years):
    """Diagnostic only: EBITDA CAGR at which the UNDISCOUNTED exit EV merely
    equals today's EV — i.e. the growth needed to earn a 0% return."""
    if ev is None or ebitda0 is None or ebitda0 <= 0 or exit_multiple <= 0:
        return None
    ratio = (ev / exit_multiple) / ebitda0
    if ratio <= 0:
        return None
    return ratio ** (1.0 / years) - 1.0


def solve_growth_for_target_pe(target_pe, coe, terminal_pe, years):
    """EPS growth such that the PV of $1 of EPS exiting at terminal_pe = target_pe."""
    if target_pe is None or target_pe <= 0 or terminal_pe <= 0:
        return None
    return bisect_growth(
        lambda g: float(pv_eps_with_pe(1.0, g, coe, terminal_pe, years)),
        target_pe)


def _vector_bisect(f, n, valid):
    """Vectorized bisection: all Monte Carlo trials solved simultaneously."""
    lo = np.full(n, G_LO)
    hi = np.full(n, G_HI)
    with np.errstate(all="ignore"):
        bracketed = (f(lo) <= 0) & (f(hi) >= 0)
        valid = valid & bracketed
        for _ in range(BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            below = f(mid) < 0
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
    g = 0.5 * (lo + hi)
    g[~valid] = np.nan
    return g


def draw_samples(fcf0, eps0, wacc, coe, tgr, exit_multiple, n, rng):
    """Pre-generate all random parameter vectors for the Monte Carlo at once.

    A single rate shock moves WACC and cost of equity together (they share
    the same underlying rate/beta uncertainty). TGR is sampled +/-1% around
    the user's chosen terminal growth so the simulation follows the slider.
    """
    shock = rng.normal(0.0, 0.010, n)                          # sigma = 1.0%
    wacc_s = np.clip(wacc + shock, 0.02, 0.35)
    coe_s = np.clip(coe + shock, 0.02, 0.40)
    tgr_s = rng.uniform(max(0.005, tgr - 0.010), tgr + 0.010, n)
    fcf_s = (rng.normal(fcf0, 0.10 * abs(fcf0), n)
             if fcf0 else np.full(n, np.nan))
    eps_s = (rng.normal(eps0, 0.08 * abs(eps0), n)
             if eps0 else np.full(n, np.nan))
    m = exit_multiple                       # triangular: m-3 / m / m+4
    t_lo, t_hi = max(m - 3.0, 0.1), m + 4.0
    t_mode = min(max(m, t_lo), t_hi)
    c = (t_mode - t_lo) / (t_hi - t_lo)
    mult_s = triang.rvs(c, loc=t_lo, scale=t_hi - t_lo, size=n,
                        random_state=rng)
    return {"wacc": wacc_s, "coe": coe_s, "tgr": tgr_s, "fcf": fcf_s,
            "eps": eps_s, "mult": mult_s}


def solve_mc(s, ev, price, ebitda0, years):
    """Reverse-solve all three methods for every trial, fully vectorized."""
    n = s["wacc"].size
    spread_ok = (s["wacc"] - s["tgr"]) >= MIN_SPREAD

    valid1 = spread_ok & np.isfinite(s["fcf"]) & (s["fcf"] > 0)
    g1 = _vector_bisect(
        lambda g: pv_fcf_total(s["fcf"], g, s["wacc"], s["tgr"], years) - ev,
        n, valid1)

    valid2 = np.isfinite(s["eps"]) & (s["eps"] > 0)
    g2 = _vector_bisect(
        lambda g: pv_eps_total(s["eps"], g, s["coe"], s["tgr"], years) - price,
        n, valid2)

    if ebitda0 is not None and ebitda0 > 0:
        stream_base = np.where(np.isfinite(s["fcf"]) & (s["fcf"] > 0),
                               s["fcf"], 0.0)
        valid3 = np.full(n, True)
        g3 = _vector_bisect(
            lambda g: pv_exit_total(stream_base, ebitda0, s["mult"], g,
                                    s["wacc"], years) - ev,
            n, valid3)
    else:
        g3 = np.full(n, np.nan)

    return {"fcf": g1, "eps": g2, "ebitda": g3}


def run_monte_carlo(ev, price, fcf0, eps0, ebitda0, wacc, coe, tgr,
                    exit_multiple, years, n, rng):
    s = draw_samples(fcf0, eps0, wacc, coe, tgr, exit_multiple, n, rng)
    return solve_mc(s, ev, price, ebitda0, years)


def mc_stats(arr):
    """Percentiles, mean/std, growth buckets, convergence for one method."""
    ok = arr[np.isfinite(arr)]
    if ok.size == 0:
        return None
    pct_ = np.percentile(ok, [10, 25, 50, 75, 90])
    return {
        "p10": pct_[0], "p25": pct_[1], "p50": pct_[2], "p75": pct_[3],
        "p90": pct_[4], "mean": float(ok.mean()), "std": float(ok.std()),
        "buckets": {
            "aggressive": float(np.mean(ok > 0.15)),
            "achievable": float(np.mean((ok > 0.08) & (ok <= 0.15))),
            "modest": float(np.mean((ok >= 0.0) & (ok <= 0.08))),
            "decline": float(np.mean(ok < 0.0)),
        },
        "converged": int(ok.size), "total": int(arr.size),
    }


def forward_dcf_price(fcf0, g, wacc, tgr, years, net_debt, shares):
    """Standard (forward) DCF share price from an assumed FCFF growth rate."""
    if fcf0 is None or fcf0 <= 0 or wacc - tgr < MIN_SPREAD or wacc <= 0:
        return np.nan
    ev = float(pv_fcf_total(fcf0, g, wacc, tgr, years))
    if shares is None or shares <= 0:
        return np.nan
    return max(ev - net_debt, 0.0) / shares


def consensus_weights(fcf_raw, ocf, net_income):
    """Dynamic method weights driven by FCF sign and cash conversion quality."""
    ratio = (ocf / net_income) if (ocf is not None and net_income is not None
                                   and net_income > 0) else None
    if fcf_raw is not None and fcf_raw <= 0:
        return ({"fcf": 0.0, "eps": 0.5, "ebitda": 0.5},
                "LTM FCF is negative — FCF method excluded from consensus",
                ratio)
    if ratio is not None and ratio > 0.9:
        return ({"fcf": 0.5, "eps": 0.3, "ebitda": 0.2},
                "high cash conversion (OCF/NI > 0.9) — FCF method weighted up",
                ratio)
    if ratio is not None and ratio < 0.8:
        return ({"fcf": 0.25, "eps": 0.5, "ebitda": 0.25},
                "weak cash conversion (OCF/NI < 0.8) — FCF method weighted "
                "down", ratio)
    return ({"fcf": 0.4, "eps": 0.35, "ebitda": 0.25},
            "moderate / unknown cash conversion — balanced weights", ratio)


def classify_signal(implied, historical):
    if implied is None:
        return None
    if historical is None:
        return "NO BASELINE"
    diff = implied - historical
    if diff > 0.03:
        return "PRICED FOR OUTPERFORMANCE"
    if diff < -0.03:
        return "PRICED FOR DECLINE"
    return "FAIRLY ANCHORED"


def series_cagr(vals, k):
    """CAGR over the last k intervals of an oldest->newest series, or None."""
    if vals is None or len(vals) <= k:
        return None
    a, b = vals[-1 - k], vals[-1]
    if (a is None or b is None or not np.isfinite(a) or not np.isfinite(b)
            or a <= 0 or b <= 0):
        return None
    return (b / a) ** (1.0 / k) - 1.0


def compute_signals(bundle, stats, point):
    """Per-method signal vs the correct per-metric historical baseline, plus
    an overall majority verdict. Used by the executive summary, the Reverse
    DCF tab, and the downloadable memo."""
    span = bundle["hist_span_years"]
    span_label = f"{span}-year" if span else "5-year"
    baselines = {
        "fcf": (bundle["hist_fcf_cagr"],
                f"historical {span_label} FCFF CAGR"),
        "eps": ((bundle["hist_eps_cagr"],
                 f"historical {span_label} diluted-EPS CAGR")
                if bundle["hist_eps_cagr"] is not None else
                (bundle["hist_rev_cagr"],
                 f"historical {span_label} revenue CAGR (proxy)")),
        "ebitda": ((bundle["hist_ebitda_cagr"],
                    f"historical {span_label} EBITDA CAGR")
                   if bundle["hist_ebitda_cagr"] is not None else
                   (bundle["hist_rev_cagr"],
                    f"historical {span_label} revenue CAGR (proxy)")),
    }
    per_method = {}
    for key in METHOD_NAMES:
        s = stats.get(key)
        implied = s["p50"] if s else point.get(key)
        hist, hist_label = baselines[key]
        per_method[key] = {"implied": implied, "hist": hist,
                           "hist_label": hist_label,
                           "signal": classify_signal(implied, hist)}
    real = [m["signal"] for m in per_method.values()
            if m["signal"] in ("PRICED FOR OUTPERFORMANCE", "FAIRLY ANCHORED",
                               "PRICED FOR DECLINE")]
    verdict, agree = None, 0
    if real:
        counts = {sig: real.count(sig) for sig in set(real)}
        top = max(counts.values())
        winners = [s for s, c in counts.items() if c == top]
        if len(winners) == 1:
            verdict, agree = winners[0], top
        else:
            verdict, agree = "MIXED SIGNALS", top
    return {"per_method": per_method, "verdict": verdict, "agree": agree,
            "usable": len(real)}


VERDICT_MEANING = {
    "PRICED FOR OUTPERFORMANCE":
        "the market is paying for growth meaningfully above what the company "
        "has delivered historically — the burden of proof is on the bulls",
    "FAIRLY ANCHORED":
        "expectations embedded in the price are roughly in line with the "
        "company's demonstrated history — the valuation is anchored to the "
        "past, for better or worse",
    "PRICED FOR DECLINE":
        "the market is pricing in growth well below the historical run-rate "
        "— the company only has to avoid deterioration for today's price to "
        "look cheap",
    "MIXED SIGNALS":
        "the usable methods disagree about what the price implies with no "
        "majority view — judge each method's base-data quality before "
        "leaning on any single one",
}


def verdict_sentence(sig):
    """Tie-aware one-sentence overall verdict (no trailing period)."""
    if not sig["verdict"]:
        return None
    if sig["verdict"] == "MIXED SIGNALS":
        return (f"the {sig['usable']} usable methods split with no majority "
                f"— **MIXED SIGNALS**: {VERDICT_MEANING['MIXED SIGNALS']}")
    return (f"{sig['agree']} of {sig['usable']} usable method(s) say "
            f"**{sig['verdict']}** — {VERDICT_MEANING[sig['verdict']]}")


# ---------------------------------------------------------------------------
# Data fetching (cached; refreshes hourly)
# ---------------------------------------------------------------------------
def _first_row(df, label):
    """df.loc[label] normalized to a Series even with duplicated labels."""
    row = df.loc[label]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row


def _row_value(df, labels, col=0):
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            try:
                vals = _first_row(df, label).dropna()
                if len(vals) > col:
                    v = float(vals.iloc[col])
                    if math.isfinite(v):
                        return v
            except (TypeError, ValueError):
                continue
    return None


def _ltm_sum(qdf, labels):
    if qdf is None or getattr(qdf, "empty", True):
        return None
    for label in labels:
        if label in qdf.index:
            try:
                row = _first_row(qdf, label).dropna()
                if len(row) >= 4:
                    return float(row.iloc[:4].sum())
            except (TypeError, ValueError):
                continue
    return None


def _annual_history(a_is, a_cf, a_bs):
    """Year-aligned annual series (oldest -> newest) across all statements."""
    def year_cols(df):
        out = {}
        if df is None or getattr(df, "empty", True):
            return out
        for c in df.columns:
            try:
                out[int(pd.Timestamp(c).year)] = c
            except (ValueError, TypeError):
                continue
        return out

    y_is, y_cf, y_bs = year_cols(a_is), year_cols(a_cf), year_cols(a_bs)
    years = sorted(set(y_is) | set(y_cf) | set(y_bs))

    def grab(df, ymap, labels, absolute=False):
        vals = []
        for y in years:
            v = math.nan
            c = ymap.get(y)
            if c is not None and df is not None:
                for lab in labels:
                    if lab in df.index:
                        try:
                            f = float(_first_row(df, lab)[c])
                        except (ValueError, TypeError, KeyError):
                            continue
                        if math.isfinite(f):
                            v = abs(f) if absolute else f
                            break
            vals.append(v)
        return vals

    h = {"years": years}
    h["revenue"] = grab(a_is, y_is, ["Total Revenue"])
    h["gross_profit"] = grab(a_is, y_is, ["Gross Profit"])
    h["ebitda"] = grab(a_is, y_is, ["EBITDA", "Normalized EBITDA"])
    h["ebit"] = grab(a_is, y_is, ["EBIT", "Operating Income"])
    h["net_income"] = grab(a_is, y_is,
                           ["Net Income", "Net Income Common Stockholders"])
    h["eps"] = grab(a_is, y_is, ["Diluted EPS"])
    h["interest"] = grab(a_is, y_is,
                         ["Interest Expense",
                          "Interest Expense Non Operating"], absolute=True)
    h["ocf"] = grab(a_cf, y_cf,
                    ["Operating Cash Flow",
                     "Cash Flow From Continuing Operating Activities"])
    h["capex"] = grab(a_cf, y_cf, ["Capital Expenditure"], absolute=True)
    h["dividends"] = grab(a_cf, y_cf,
                          ["Cash Dividends Paid", "Common Stock Dividend Paid"],
                          absolute=True)
    h["buybacks"] = grab(a_cf, y_cf,
                         ["Repurchase Of Capital Stock",
                          "Common Stock Payments"], absolute=True)
    h["debt_issued"] = grab(a_cf, y_cf,
                            ["Issuance Of Debt", "Long Term Debt Issuance"],
                            absolute=True)
    h["debt_repaid"] = grab(a_cf, y_cf,
                            ["Repayment Of Debt", "Long Term Debt Payments"],
                            absolute=True)
    h["total_assets"] = grab(a_bs, y_bs, ["Total Assets"])
    h["equity"] = grab(a_bs, y_bs,
                       ["Stockholders Equity", "Common Stock Equity",
                        "Total Equity Gross Minority Interest"])
    h["receivables"] = grab(a_bs, y_bs, ["Accounts Receivable", "Receivables"])
    h["cash"] = grab(a_bs, y_bs,
                     ["Cash Cash Equivalents And Short Term Investments",
                      "Cash And Cash Equivalents"])
    h["total_debt"] = grab(a_bs, y_bs, ["Total Debt"])
    h["shares"] = grab(a_bs, y_bs, ["Ordinary Shares Number", "Share Issued"])

    h["fcf"] = [o - c if math.isfinite(o) and math.isfinite(c) else math.nan
                for o, c in zip(h["ocf"], h["capex"])]
    # EPS fallback: net income / shares for years where the row is missing
    h["eps"] = [e if math.isfinite(e)
                else (ni / sh if math.isfinite(ni) and math.isfinite(sh)
                      and sh > 0 else math.nan)
                for e, ni, sh in zip(h["eps"], h["net_income"], h["shares"])]
    h["net_debt"] = [d - c if math.isfinite(d) and math.isfinite(c)
                     else math.nan
                     for d, c in zip(h["total_debt"], h["cash"])]
    return h


def _longest_cagr(vals):
    """CAGR over the longest available span of a series, plus the span."""
    if not vals:
        return None, None
    clean = [(i, v) for i, v in enumerate(vals) if
             v is not None and math.isfinite(v)]
    if len(clean) < 2:
        return None, None
    (i0, a), (i1, b) = clean[0], clean[-1]
    span = i1 - i0
    if span < 1 or a <= 0 or b <= 0:
        return None, span if span >= 1 else None
    return (b / a) ** (1.0 / span) - 1.0, span


def _retry(fn, attempts=2, delay=0.8):
    """Retry a flaky fetch call; return None (never raise) on failure."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:                              # noqa: BLE001
            if i + 1 < attempts:
                time.sleep(delay)
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bundle(ticker: str) -> dict:
    """Fetch everything from yfinance. Missing fields are None, never zero.
    bundle['basis'] records how each LTM figure was built; bundle['fetch_log']
    records fetch failures for the integrity panel."""
    out = {k: None for k in
           ("name", "sector", "price", "shares", "total_debt", "cash",
            "net_debt", "revenue", "gross_profit", "ebitda", "ebit",
            "net_income", "ocf", "capex", "fcf", "fcff", "interest", "eps",
            "beta", "tax_rate", "book_value_ps", "invested_capital",
            "market_cap_yf", "trade_ccy", "fin_ccy", "hist_rev_cagr",
            "hist_fcf_cagr", "hist_eps_cagr", "hist_ebitda_cagr",
            "hist_span_years", "ltm_period")}
    out["ok"] = False
    out["hist"] = {"years": []}
    out["basis"] = {}
    out["fetch_log"] = []
    try:
        tk = yf.Ticker(ticker)

        def safe(fn, what):
            v = _retry(fn)
            if v is None:
                out["fetch_log"].append(what)
            return v

        info = safe(lambda: tk.info, "company info") or {}
        fast = _retry(lambda: tk.fast_info)
        q_is = safe(lambda: tk.quarterly_income_stmt,
                    "quarterly income statement")
        a_is = safe(lambda: tk.income_stmt, "annual income statement")
        q_cf = safe(lambda: tk.quarterly_cashflow,
                    "quarterly cash flow statement")
        a_cf = safe(lambda: tk.cashflow, "annual cash flow statement")
        q_bs = safe(lambda: tk.quarterly_balance_sheet,
                    "quarterly balance sheet")
        a_bs = safe(lambda: tk.balance_sheet, "annual balance sheet")

        out["name"] = info.get("longName") or info.get("shortName") or ticker
        out["sector"] = info.get("sector")
        out["trade_ccy"] = info.get("currency")
        out["fin_ccy"] = info.get("financialCurrency")
        if info.get("marketCap") is not None:
            out["market_cap_yf"] = float(info["marketCap"])

        def fast_attr(name):
            try:
                v = getattr(fast, name)
                return float(v) if v else None
            except Exception:                          # noqa: BLE001
                return None

        out["price"] = (fast_attr("last_price") or info.get("currentPrice")
                        or info.get("regularMarketPrice"))
        if out["price"] is None:
            hist = _retry(lambda: tk.history(period="5d"))
            if hist is not None and not hist.empty:
                out["price"] = float(hist["Close"].iloc[-1])
        # London quotes arrive in pence — convert to pounds for consistency
        if out["trade_ccy"] == "GBp" and out["price"] is not None:
            out["price"] = out["price"] / 100.0
            out["trade_ccy"] = "GBP"
            out["basis"]["price"] = "converted from pence (GBp) to GBP"

        shares = fast_attr("shares") or info.get("sharesOutstanding")
        out["shares"] = float(shares) if shares else None

        bs = q_bs if (q_bs is not None and not getattr(q_bs, "empty", True)) \
            else a_bs
        debt = info.get("totalDebt")
        if debt is None:
            debt = _row_value(bs, ["Total Debt"])
        if debt is None:
            lt = _row_value(bs, ["Long Term Debt And Capital Lease Obligation",
                                 "Long Term Debt"])
            stb = _row_value(bs, ["Current Debt And Capital Lease Obligation",
                                  "Current Debt"])
            debt = (lt + (stb or 0.0)) if lt is not None else None
        out["total_debt"] = debt
        cash = info.get("totalCash")
        if cash is None:
            cash = _row_value(
                bs, ["Cash Cash Equivalents And Short Term Investments",
                     "Cash And Cash Equivalents"])
        out["cash"] = cash
        if debt is not None and cash is not None:
            out["net_debt"] = debt - cash

        def ltm(field, labels, q_df, a_df, info_key=None, absolute=False):
            v = _ltm_sum(q_df, labels)
            if v is not None:
                out["basis"][field] = "LTM (sum of last 4 quarters)"
                return abs(v) if absolute else v
            if info_key and info.get(info_key) is not None:
                out["basis"][field] = "trailing (Yahoo summary)"
                return float(info[info_key])
            v = _row_value(a_df, labels)
            if v is not None:
                out["basis"][field] = "latest ANNUAL figure (LTM unavailable)"
                return abs(v) if absolute else v
            out["basis"][field] = "missing"
            return None

        out["revenue"] = ltm("revenue", ["Total Revenue"], q_is, a_is,
                             "totalRevenue")
        out["gross_profit"] = ltm("gross_profit", ["Gross Profit"], q_is, a_is)
        out["ebitda"] = ltm("ebitda", ["EBITDA", "Normalized EBITDA"],
                            q_is, a_is, "ebitda")
        out["ebit"] = ltm("ebit", ["EBIT", "Operating Income"], q_is, a_is)
        out["net_income"] = ltm("net_income",
                                ["Net Income",
                                 "Net Income Common Stockholders"], q_is, a_is)
        out["interest"] = ltm("interest",
                              ["Interest Expense",
                               "Interest Expense Non Operating"],
                              q_is, a_is, absolute=True)
        out["ocf"] = ltm("ocf",
                         ["Operating Cash Flow",
                          "Cash Flow From Continuing Operating Activities"],
                         q_cf, a_cf, "operatingCashflow")
        out["capex"] = ltm("capex", ["Capital Expenditure"], q_cf, a_cf,
                           absolute=True)
        if out["ocf"] is not None and out["capex"] is not None:
            out["fcf"] = out["ocf"] - out["capex"]

        if info.get("trailingEps") is not None:
            out["eps"] = float(info["trailingEps"])
            out["basis"]["eps"] = "trailing diluted EPS (Yahoo summary)"
        else:
            v = _ltm_sum(q_is, ["Diluted EPS"])
            if v is not None:
                out["eps"] = v
                out["basis"]["eps"] = "LTM (sum of last 4 quarters)"
            elif out["net_income"] is not None and out["shares"]:
                out["eps"] = out["net_income"] / out["shares"]
                out["basis"]["eps"] = "net income / current shares (approx)"

        out["beta"] = float(info["beta"]) if info.get("beta") is not None \
            else None
        if info.get("bookValue") is not None:
            out["book_value_ps"] = float(info["bookValue"])

        tax = _ltm_sum(q_is, ["Tax Provision"])
        pretax = _ltm_sum(q_is, ["Pretax Income"])
        if tax is None or pretax is None or pretax == 0:
            tax = _row_value(a_is, ["Tax Provision"])
            pretax = _row_value(a_is, ["Pretax Income"])
        if tax is not None and pretax not in (None, 0) and pretax > 0:
            out["tax_rate"] = min(max(tax / pretax, 0.0), 0.50)

        # FCFF = OCF + after-tax interest - capex (unlevered firm cash flow)
        if out["fcf"] is not None:
            if out["interest"] is not None and out["tax_rate"] is not None:
                out["fcff"] = (out["ocf"]
                               + out["interest"] * (1.0 - out["tax_rate"])
                               - out["capex"])
                out["basis"]["fcff"] = ("OCF + interest x (1 - tax) - capex")
            else:
                out["fcff"] = out["fcf"]
                out["basis"]["fcff"] = ("OCF - capex (interest add-back "
                                        "unavailable — FCFE approximation)")

        equity_book = _row_value(bs, ["Stockholders Equity",
                                      "Common Stock Equity"])
        if equity_book is None and out["book_value_ps"] and out["shares"]:
            equity_book = out["book_value_ps"] * out["shares"]
        if equity_book is not None and debt is not None and cash is not None:
            out["invested_capital"] = equity_book + debt - cash

        for df in (q_is, q_cf, a_is):
            if df is not None and not getattr(df, "empty", True) \
                    and len(df.columns):
                try:
                    out["ltm_period"] = str(pd.Timestamp(df.columns[0]).date())
                    break
                except Exception:                      # noqa: BLE001
                    continue

        out["hist"] = _annual_history(a_is, a_cf, a_bs)
        h = out["hist"]
        # Historical FCFF series (approximate: LTM effective tax on each year)
        tax_for_hist = out["tax_rate"] if out["tax_rate"] is not None else 0.21
        h["fcff"] = [f + i * (1.0 - tax_for_hist)
                     if math.isfinite(f) and math.isfinite(i) else f
                     for f, i in zip(h["fcf"], h["interest"])]
        out["hist_rev_cagr"], span = _longest_cagr(h.get("revenue"))
        out["hist_span_years"] = span
        out["hist_fcf_cagr"], fspan = _longest_cagr(h.get("fcff"))
        out["hist_span_years"] = out["hist_span_years"] or fspan
        out["hist_eps_cagr"], _ = _longest_cagr(h.get("eps"))   # per-share
        out["hist_ebitda_cagr"], _ = _longest_cagr(h.get("ebitda"))

        out["ok"] = any(out[k] is not None
                        for k in ("price", "shares", "revenue"))
    except Exception as exc:                           # noqa: BLE001
        out["fetch_log"].append(f"unexpected fetch error: "
                                f"{type(exc).__name__}")
        out["ok"] = False
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free() -> float | None:
    """US 10-year Treasury yield via ^TNX, as a decimal. None on failure."""
    try:
        tnx = yf.Ticker("^TNX")
        v = None
        try:
            v = tnx.fast_info.last_price
        except Exception:                              # noqa: BLE001
            pass
        if not v:
            hist = tnx.history(period="5d")
            if hist is not None and not hist.empty:
                v = float(hist["Close"].iloc[-1])
        if v and 0.0 < float(v) < 25.0:
            return float(v) / 100.0
    except Exception:                                  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------------------
# Full analysis (cached; pure computation keyed on its scalar inputs)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def run_analysis(price, shares, net_debt, fcf0, eps0, ebitda0, revenue,
                 ocf, net_income, fcf_raw, wacc, coe, tgr, years,
                 exit_multiple, n_sims, hist_g):
    ev = price * shares + net_debt

    point = {
        "fcf": solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years),
        "eps": solve_implied_eps_growth(price, eps0, coe, tgr, years),
        "ebitda": solve_implied_exit_growth(ev, ebitda0, exit_multiple,
                                            fcf0, wacc, years),
    }
    breakeven = breakeven_ebitda_cagr(ev, exit_multiple, ebitda0, years)

    t0 = time.time()
    rng = np.random.default_rng(MC_SEED)
    samples = draw_samples(fcf0, eps0, wacc, coe, tgr, exit_multiple,
                           n_sims, rng)
    mc = solve_mc(samples, ev, price, ebitda0, years)
    stats = {k: mc_stats(v) for k, v in mc.items()}
    mc_seconds = time.time() - t0

    # Weighted consensus (dynamic weights by FCF sign and cash conversion)
    weights, weight_reason, ocf_ni = consensus_weights(fcf_raw, ocf, net_income)
    avail = {k: stats[k]["p50"] for k in stats if stats[k] is not None}
    wsum = sum(weights[k] for k in avail)
    consensus_fallback = False
    if avail and wsum > 0:
        consensus = sum(weights[k] * avail[k] for k in avail) / wsum
    elif avail:
        consensus = float(np.median(list(avail.values())))
        consensus_fallback = True      # only zero-weighted methods usable
    else:
        consensus = None
    simple_median = float(np.median(list(avail.values()))) if avail else None
    divergence = (max(avail.values()) - min(avail.values())
                  if len(avail) >= 2 else None)

    # Probability today's price is justified if history simply repeats:
    # per trial, value the firm at the historical FCFF CAGR under sampled
    # WACC / TGR / base-FCFF and compare to the current price. Only computed
    # when a genuine FCFF history exists — no silent fallbacks.
    prob_justified = None
    if hist_g is not None and fcf0 and fcf0 > 0:
        with np.errstate(all="ignore"):
            ok = (samples["wacc"] - samples["tgr"]) >= MIN_SPREAD
            ok &= np.isfinite(samples["fcf"]) & (samples["fcf"] > 0)
            ev_i = pv_fcf_total(samples["fcf"], hist_g, samples["wacc"],
                                samples["tgr"], years)
            price_i = (ev_i - net_debt) / shares
            if ok.any():
                prob_justified = float(np.mean(price_i[ok] >= price))

    # Sensitivity 1: implied FCFF growth across WACC (rows) x TGR (cols)
    wacc_rows = [wacc - 0.02 + 0.005 * i for i in range(9)]
    tgr_cols = [0.015 + 0.005 * i for i in range(5)]

    def t1_cell(w, t):
        g = solve_implied_fcf_growth(ev, fcf0, w, t, years) if w > 0 else None
        return g * 100 if g is not None else np.nan

    t1 = pd.DataFrame(
        [[t1_cell(w, t) for t in tgr_cols] for w in wacc_rows],
        index=[f"{w * 100:.1f}%" for w in wacc_rows],
        columns=[f"{t * 100:.1f}%" for t in tgr_cols])

    # Sensitivity 2: DCF share price across FCFF growth (rows) x WACC (cols)
    g_rows = [0.03 + 0.01 * i for i in range(18)]
    wacc_cols = [wacc - 0.02 + 0.01 * i for i in range(5)]
    t2 = pd.DataFrame(
        [[forward_dcf_price(fcf0, g, w, tgr, years, net_debt, shares)
          for w in wacc_cols] for g in g_rows],
        index=[f"{g * 100:.0f}%" for g in g_rows],
        columns=[f"{w * 100:.1f}%" for w in wacc_cols])

    # Forward projection at the weighted consensus growth rate
    proj = None
    if consensus is not None and fcf0 and fcf0 > 0:
        margin = (fcf0 / revenue) if revenue and revenue > 0 else None
        rows, cum = [], 0.0
        for t in range(1, years + 1):
            fcf_t = fcf0 * (1 + consensus) ** t
            eps_t = eps0 * (1 + consensus) ** t if eps0 else np.nan
            pv_t = fcf_t / (1 + wacc) ** t
            cum += pv_t
            rev_t = fcf_t / margin if margin and margin > 0 else np.nan
            rows.append((t, fcf_t, eps_t, pv_t, cum, rev_t))
        proj = pd.DataFrame(rows, columns=["Year", "fcf", "eps", "pv",
                                           "cum_pv", "revenue"])

    return {"ev": ev, "point": point, "breakeven": breakeven, "mc": mc,
            "stats": stats, "weights": weights, "weight_reason": weight_reason,
            "consensus_fallback": consensus_fallback, "ocf_ni": ocf_ni,
            "consensus": consensus, "simple_median": simple_median,
            "divergence": divergence,
            "prob_justified": prob_justified, "mc_seconds": mc_seconds,
            "t1": t1, "t2": t2, "proj": proj}


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def pct(x, dec=1):
    return "N/A" if x is None or (isinstance(x, float) and not
                                  math.isfinite(x)) else f"{x * 100:.{dec}f}%"


def money_b(x):
    return "N/A" if x is None or not math.isfinite(x) else f"${x / 1e9:,.1f}B"


def money_m(x):
    return "N/A" if x is None or not math.isfinite(x) else f"${x / 1e6:,.0f}M"


def ratio_or_na(num, den, suffix="x"):
    if num is None or den is None or den <= 0:
        return "N/A"
    return f"{num / den:,.1f}{suffix}"


def bounded(v, lo, hi):
    """Clamp a derived widget default into the widget's own bounds."""
    return float(min(max(v, lo), hi))


def override_input(label, fetched, scale, key, fmt="%.2f"):
    """Sidebar number input pre-filled from yfinance; red label when missing."""
    if fetched is None:
        v = st.number_input(f":red[{label} — Not found, please enter manually]",
                            value=None, format=fmt, key=key)
    else:
        v = st.number_input(label, value=float(fetched) / scale, format=fmt,
                            key=key)
    return None if v is None else float(v) * scale


def heatmap_fig(df, center, value_suffix, hover_x, hover_y, low_favorable,
                height=420):
    """Diverging red/green Plotly heatmap centered on the base case."""
    texttmpl = "%{z:.1f}%" if value_suffix == "%" else "$%{z:,.0f}"
    fig = go.Figure(go.Heatmap(
        z=df.values, x=list(df.columns), y=list(df.index),
        colorscale="RdYlGn", reversescale=low_favorable,
        zmid=center if center is not None and math.isfinite(center) else None,
        texttemplate=texttmpl, textfont=dict(size=11),
        hovertemplate=(f"{hover_y}: %{{y}}<br>{hover_x}: %{{x}}<br>"
                       f"value: {texttmpl}<extra></extra>"),
        colorbar=dict(title=value_suffix)))
    fig.update_layout(template="plotly_white", height=height,
                      xaxis_title=hover_x, yaxis_title=hover_y,
                      yaxis_autorange="reversed",
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def hist_df(bundle, keys):
    """Annual history as a DataFrame (years as index), NaN-safe."""
    h = bundle["hist"]
    if not h.get("years"):
        return None
    df = pd.DataFrame({k: h.get(k, [math.nan] * len(h["years"]))
                       for k in keys}, index=h["years"])
    return df if not df.isna().all().all() else None


def base_fig(height=380):
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=height,
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ---------------------------------------------------------------------------
# Data integrity checks
# ---------------------------------------------------------------------------
def integrity_checks(bundle, price, shares, eps, ebitda, net_debt):
    """Cross-checks that catch bad or inconsistent inputs BEFORE the user
    trusts the output. Returns (list of (level, label, detail), confidence)
    where level is 'pass' | 'note' | 'warn'."""
    checks = []

    def add(level, label, detail):
        checks.append((level, label, detail))

    # Currency consistency
    tc, fc = bundle.get("trade_ccy"), bundle.get("fin_ccy")
    if tc and fc and tc != fc:
        add("warn", "Currency mismatch",
            f"Price is quoted in {tc} but financial statements are in {fc}. "
            "Enterprise value mixes the two — override the price or the "
            f"financials into {fc} terms before trusting any output.")
    elif tc and tc != "USD":
        add("note", "Non-USD listing",
            f"All figures are in {tc}; the $ symbols in this app are "
            "placeholders for the local currency.")
    else:
        add("pass", "Currency", "Trade and financial currencies consistent.")
    if bundle["basis"].get("price"):
        add("note", "Price unit", bundle["basis"]["price"] + ".")

    # EPS vs net income cross-foot
    ni = bundle.get("net_income")
    if eps is not None and shares and ni is not None and ni > 0 and eps > 0:
        implied_ni = eps * shares
        dev = abs(implied_ni - ni) / ni
        if dev > 0.35:
            add("warn", "EPS / share-count cross-check",
                f"EPS x shares = {money_b(implied_ni)} but LTM net income is "
                f"{money_b(ni)} ({dev * 100:.0f}% apart). EPS may be on a "
                "different share basis (ADR ratio, share classes, basic vs "
                "diluted) — the earnings method may be unreliable.")
        else:
            add("pass", "EPS / share-count cross-check",
                f"EPS x shares within {dev * 100:.0f}% of LTM net income.")

    # Market cap cross-check vs Yahoo's own figure
    mc_yf = bundle.get("market_cap_yf")
    if mc_yf and price and shares:
        dev = abs(price * shares - mc_yf) / mc_yf
        if dev > 0.15:
            add("warn", "Market cap cross-check",
                f"price x shares = {money_b(price * shares)} vs Yahoo market "
                f"cap {money_b(mc_yf)} ({dev * 100:.0f}% apart) — possible "
                "share-class or share-count issue; check the shares override.")
        else:
            add("pass", "Market cap cross-check",
                f"price x shares within {dev * 100:.0f}% of Yahoo market cap.")

    # Statement staleness
    if bundle.get("ltm_period"):
        try:
            age = (datetime.date.today()
                   - datetime.date.fromisoformat(bundle["ltm_period"])).days
            if age > STALE_DAYS:
                add("warn", "Stale statements",
                    f"Latest statement period is {age} days old — LTM "
                    "figures may materially lag reality.")
            else:
                add("pass", "Statement freshness",
                    f"Latest statement period is {age} days old.")
        except ValueError:
            pass

    # Accounting sanity
    if ebitda is not None and bundle.get("ebit") is not None \
            and ebitda < bundle["ebit"]:
        add("warn", "EBITDA < EBIT",
            "Reported EBITDA is below EBIT, which is not possible with "
            "non-negative D&A — one of the two lines is misreported.")
    if bundle.get("beta") is not None and not 0.0 <= bundle["beta"] <= 3.0:
        add("note", "Unusual beta",
            f"Beta of {bundle['beta']:.2f} is outside the typical 0–3 range; "
            "the CAPM cost of equity may be unreliable.")

    # LTM basis disclosure
    annual_based = [f for f, b in bundle["basis"].items()
                    if isinstance(b, str) and b.startswith("latest ANNUAL")]
    if annual_based:
        add("note", "Annual fallback",
            "No quarterly data for: " + ", ".join(annual_based)
            + " — these 'LTM' figures are actually the latest fiscal-year "
              "values.")
    if "FCFE approximation" in (bundle["basis"].get("fcff") or ""):
        add("note", "FCFF approximation",
            "Interest expense was unavailable, so FCFF falls back to "
            "OCF - capex (a levered, FCFE-like figure) — implied growth for "
            "the FCFF method will be slightly overstated for levered firms.")

    if bundle.get("fetch_log"):
        add("note", "Fetch log",
            "Could not fetch: " + ", ".join(bundle["fetch_log"]) + ".")

    warns = sum(1 for lv, _, _ in checks if lv == "warn")
    confidence = "HIGH" if warns == 0 else "MEDIUM" if warns <= 2 else "LOW"
    return checks, confidence


def build_memo(ticker, bundle, res, sig, price, shares, net_debt, fcf0, eps,
               ebitda, wacc, coe, tgr, years, exit_multiple, n_sims,
               scenarios, checks, confidence, proxy_used):
    """Plain-markdown one-pager for download (built in memory, no disk I/O)."""
    ev = res["ev"]
    mcap = price * shares
    lines = [
        f"# Reverse DCF quick check — {bundle['name']} ({ticker})",
        f"*Generated {datetime.date.today().isoformat()} · data through "
        f"{bundle.get('ltm_period') or 'n/a'} · data confidence: "
        f"{confidence}*", "",
        f"**Price** ${price:,.2f} · **Market cap** {money_b(mcap)} · "
        f"**EV** {money_b(ev)} · **Sector** {bundle.get('sector') or 'n/a'}",
        "",
        "## Assumptions",
        f"- Horizon {years}y · terminal growth {pct(tgr)} · exit multiple "
        f"{exit_multiple:.1f}x · Monte Carlo {n_sims:,} trials",
        f"- WACC {pct(wacc, 2)} · cost of equity {pct(coe, 2)}"
        + (" · FCFF base is the NOPAT proxy (negative LTM FCF)"
           if proxy_used else ""),
        "",
        "## Market-implied growth (what today's price requires)",
    ]
    for key, label in METHOD_NAMES.items():
        m = sig["per_method"][key]
        lines.append(f"- **{label}**: {pct(m['implied'])} implied vs "
                     f"{m['hist_label']} {pct(m['hist'])} -> "
                     f"{m['signal'] or 'N/A'}")
    lines += [
        f"- **Weighted consensus**: {pct(res['consensus'])} "
        f"(weights {res['weights']['fcf']:.0%}/{res['weights']['eps']:.0%}/"
        f"{res['weights']['ebitda']:.0%}; simple median "
        f"{pct(res['simple_median'])})",
    ]
    if res["divergence"] is not None and res["divergence"] > 0.10:
        lines.append(f"- **CAUTION — method divergence "
                     f"{res['divergence'] * 100:.0f}pp**: the methods "
                     "materially disagree; the blended consensus can "
                     "mislead.")
    lines += [
        "",
        "## Monte Carlo",
    ]
    for key, label in METHOD_NAMES.items():
        s = res["stats"][key]
        if s:
            lines.append(f"- {label}: P10 {pct(s['p10'])} · P50 "
                         f"{pct(s['p50'])} · P90 {pct(s['p90'])} "
                         f"(convergence {pct(s['converged'] / s['total'], 0)})")
    if res["prob_justified"] is not None:
        lines.append(f"- Probability today's price is justified if the "
                     f"historical FCFF CAGR simply repeats: "
                     f"{pct(res['prob_justified'], 0)}")
    lines += ["", "## Scenarios"]
    for name, g_s, w_s in scenarios:
        v = forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt, shares)
        if math.isfinite(v) and v > 0:
            lines.append(f"- {name}: g {pct(g_s)} @ WACC {pct(w_s, 2)} -> "
                         f"${v:,.2f} ({(v / price - 1) * 100:+.1f}% vs price)")
        else:
            lines.append(f"- {name}: not computable at g {pct(g_s)} / "
                         f"WACC {pct(w_s, 2)}")
    if sig["verdict"]:
        lines += ["", "## Verdict", f"{verdict_sentence(sig)}."]
    warn_lines = [f"- {label}: {detail}" for lv, label, detail in checks
                  if lv != "pass"]
    if warn_lines:
        lines += ["", "## Data caveats"] + warn_lines
    lines += ["", "---",
              "*Source: Yahoo Finance via yfinance. Analytical tool for "
              "framing market expectations — not investment advice.*"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------
def render_snapshot(ticker, bundle, price, shares, fcf_in, eps, ebitda,
                    net_debt, ev):
    mcap = price * shares
    rev = bundle["revenue"]

    cards = [
        ("P/E", f"{price / eps:,.1f}x" if eps and eps > 0 else "N/A"),
        ("EV/EBITDA", ratio_or_na(ev, ebitda)),
        ("EV/Sales", ratio_or_na(ev, rev)),
        ("P/FCF", ratio_or_na(mcap, bundle["fcf"])),
        ("EV/EBIT", ratio_or_na(ev, bundle["ebit"])),
        ("Price/Book", f"{price / bundle['book_value_ps']:,.1f}x"
         if bundle["book_value_ps"] and bundle["book_value_ps"] > 0
         else "N/A"),
    ]
    for col, (label, value) in zip(st.columns(6), cards):
        col.metric(label, value)

    st.divider()
    left, right = st.columns([1, 2])

    with left:
        st.subheader("FCF Quality Score")
        ocf, ni = bundle["ocf"], bundle["net_income"]
        if ocf is not None and ni is not None and ni > 0:
            q = ocf / ni
            help_txt = ("Operating cash flow divided by net income. Above "
                        "1.0 means every dollar of reported profit is backed "
                        "by more than a dollar of actual cash — earnings are "
                        "cash-rich, not accrual-driven. Persistently low "
                        "ratios can signal aggressive revenue recognition.")
            st.metric("OCF / Net Income", f"{q:.2f}", help=help_txt)
            if q > 1.1:
                st.success("**High Quality** — earnings are strongly "
                           "cash-backed.")
            elif q >= 0.8:
                st.warning("**Adequate** — cash conversion is acceptable "
                           "but unremarkable.")
            else:
                st.error("**Accrual Risk** — reported earnings are running "
                         "well ahead of cash generation.")
        else:
            st.info("Not computable — operating cash flow or positive net "
                    "income unavailable.")

    with right:
        st.subheader("Buyback Contribution to EPS Growth")
        df = hist_df(bundle, ["net_income", "shares"])
        if df is not None and df.dropna().shape[0] >= 2:
            d = df.dropna()
            yrs, earn, buyb = [], [], []
            for prev, cur in zip(d.index[:-1], d.index[1:]):
                ni0, ni1 = d.loc[prev, "net_income"], d.loc[cur, "net_income"]
                s0, s1 = d.loc[prev, "shares"], d.loc[cur, "shares"]
                if min(ni0, ni1, s0, s1) <= 0:
                    continue
                ni_g = ni1 / ni0 - 1
                eps_g = (ni1 / s1) / (ni0 / s0) - 1
                yrs.append(str(cur))
                earn.append(ni_g * 100)
                buyb.append((eps_g - ni_g) * 100)
            if yrs:
                fig = base_fig(330)
                fig.add_trace(go.Bar(x=yrs, y=earn,
                                     name="EPS growth from earnings",
                                     marker_color="#1f77b4"))
                fig.add_trace(go.Bar(x=yrs, y=buyb,
                                     name="EPS growth from buybacks",
                                     marker_color="#ff7f0e"))
                fig.update_layout(barmode="relative",
                                  yaxis_title="EPS growth (%)")
                st.plotly_chart(fig, width="stretch")
                tot_eps = series_cagr(list(
                    (d["net_income"] / d["shares"]).values), len(d) - 1)
                tot_ni = series_cagr(list(d["net_income"].values), len(d) - 1)
                if tot_eps is not None and tot_ni is not None:
                    st.caption(f"Over the period shown, EPS compounded at "
                               f"{pct(tot_eps)} vs net income at "
                               f"{pct(tot_ni)} — roughly "
                               f"{pct(tot_eps - tot_ni)} per year of EPS "
                               "growth came from share-count reduction.")
            else:
                st.info("Insufficient overlapping share-count and earnings "
                        "history.")
        else:
            st.info("Share-count history unavailable from Yahoo Finance.")

    st.subheader("Capital Allocation — last 3 fiscal years")
    h = bundle["hist"]

    def last3(key):
        vals = [v for v in h.get(key, []) if math.isfinite(v)]
        return sum(vals[-3:]) if vals else None

    ocf3 = last3("ocf")
    if ocf3 and ocf3 > 0:
        capex3 = last3("capex") or 0.0
        div3 = last3("dividends") or 0.0
        bb3 = last3("buybacks") or 0.0
        repaid3 = (last3("debt_repaid") or 0.0) - (last3("debt_issued") or 0.0)
        repaid3 = max(repaid3, 0.0)
        used = capex3 + div3 + bb3 + repaid3
        retained = max(ocf3 - used, 0.0)
        labels = ["Capex", "Dividends", "Buybacks", "Net debt paydown",
                  "Retained / other"]
        values = [capex3, div3, bb3, repaid3, retained]
        pairs = [(lab, v) for lab, v in zip(labels, values) if v > 0]
        if pairs:
            fig = go.Figure(go.Pie(labels=[p[0] for p in pairs],
                                   values=[p[1] for p in pairs], hole=0.5,
                                   textinfo="label+percent"))
            fig.update_layout(template="plotly_white", height=360,
                              margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Deployment of {money_b(ocf3)} of operating cash "
                       "flow generated over the last three fiscal years. "
                       "If uses exceeded OCF, the excess was funded by debt "
                       "or cash balances.")
    else:
        st.info("Cash flow statement detail unavailable for the capital "
                "allocation breakdown.")


def render_history(bundle):
    h = bundle["hist"]
    if not h.get("years") or len(h["years"]) < 2:
        st.info("Yahoo Finance returned insufficient annual history for "
                "this ticker. This tab needs at least two fiscal years.")
        return
    years_str = [str(y) for y in h["years"]]

    st.subheader("A · Multi-Period CAGRs")
    metrics = [("Revenue", "revenue"), ("EBITDA", "ebitda"), ("EBIT", "ebit"),
               ("Net Income", "net_income"), ("EPS", "eps"), ("FCF", "fcf"),
               ("Operating CF", "ocf")]
    horizons = [("1Y", 1), ("3Y", 3), ("5Y", 5), ("10Y", 10)]
    rows = {}
    for label, key in metrics:
        vals = h.get(key, [])
        rows[label] = [series_cagr(vals, k) for _, k in horizons]
    cagr_df = pd.DataFrame(rows, index=[hl for hl, _ in horizons]).T * 100

    def colorize(d):
        css = pd.DataFrame("", index=d.index, columns=d.columns)
        for ridx in d.index:
            for j, col in enumerate(d.columns):
                v = d.loc[ridx, col]
                if pd.isna(v):
                    css.loc[ridx, col] = "color:#999;"
                    continue
                longer = next((d.loc[ridx, c] for c in d.columns[j + 1:]
                               if not pd.isna(d.loc[ridx, c])), None)
                if v < 0 or (longer is not None and v < longer):
                    css.loc[ridx, col] = "background-color:#fdecea;color:#9c2a23;"
                elif longer is not None and v > longer:
                    css.loc[ridx, col] = "background-color:#e7f4e8;color:#1b5e20;"
        return css

    # Pre-format to strings: st.dataframe renders raw NaN cells as "None"
    # regardless of the Styler's na_rep, so formatting must happen here.
    cagr_disp = cagr_df.map(
        lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%")
    st.dataframe(cagr_disp.style.apply(lambda _: colorize(cagr_df),
                                       axis=None), width="stretch")
    st.caption("Green = positive and accelerating vs the longer horizon; "
               "red = negative or decelerating. Yahoo's free statements "
               "cover ~4–5 fiscal years, so 5Y/10Y may be N/A.")

    st.subheader("B · Margin Trends")
    rev = np.array(h["revenue"], dtype=float)
    with np.errstate(all="ignore"):
        margins = {
            "Gross margin": np.array(h["gross_profit"], dtype=float) / rev,
            "EBITDA margin": np.array(h["ebitda"], dtype=float) / rev,
            "EBIT margin": np.array(h["ebit"], dtype=float) / rev,
            "Net margin": np.array(h["net_income"], dtype=float) / rev,
            "FCF margin": np.array(h["fcf"], dtype=float) / rev,
        }
    ltm_margins = {}
    if bundle["revenue"]:
        for label, key in [("Gross margin", "gross_profit"),
                           ("EBITDA margin", "ebitda"), ("EBIT margin", "ebit"),
                           ("Net margin", "net_income"), ("FCF margin", "fcf")]:
            v = bundle.get(key)
            ltm_margins[label] = (v / bundle["revenue"]) if v is not None \
                else math.nan
    x_axis = years_str + (["LTM"] if ltm_margins else [])
    fig = base_fig(400)
    plotted = False
    for label, vals in margins.items():
        series = list(vals * 100)
        if ltm_margins:
            series.append(ltm_margins.get(label, math.nan) * 100)
        if np.isfinite(np.array(series, dtype=float)).any():
            fig.add_trace(go.Scatter(x=x_axis, y=series, name=label,
                                     mode="lines+markers"))
            plotted = True
    if plotted:
        if ltm_margins:
            fig.add_vline(x=len(years_str) - 0.5, line_dash="dash",
                          line_color="#888",
                          annotation_text="historical | LTM")
        fig.update_layout(yaxis_title="Margin (%)", xaxis_title="Fiscal year")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Margin inputs unavailable.")

    st.subheader("C · DuPont Decomposition (ROE drivers)")
    df = hist_df(bundle, ["net_income", "revenue", "total_assets", "equity"])
    if df is not None:
        d = df.dropna()
        neg_equity_years = int((d["equity"] <= 0).sum()) if len(d) else 0
        d = d[(d["revenue"] > 0) & (d["total_assets"] > 0) & (d["equity"] > 0)]
        if len(d) >= 2:
            npm = d["net_income"] / d["revenue"] * 100
            at = d["revenue"] / d["total_assets"]
            em = d["total_assets"] / d["equity"]
            roe = d["net_income"] / d["equity"] * 100
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            x = [str(i) for i in d.index]
            fig.add_trace(go.Scatter(x=x, y=roe, name="ROE (%)",
                                     line=dict(color="#111", width=3)),
                          secondary_y=False)
            fig.add_trace(go.Scatter(x=x, y=npm, name="Net profit margin (%)",
                                     line=dict(color="#1f77b4", dash="dot")),
                          secondary_y=False)
            fig.add_trace(go.Scatter(x=x, y=at, name="Asset turnover (x)",
                                     line=dict(color="#ff7f0e", dash="dot")),
                          secondary_y=True)
            fig.add_trace(go.Scatter(x=x, y=em, name="Equity multiplier (x)",
                                     line=dict(color="#2ca02c", dash="dot")),
                          secondary_y=True)
            fig.update_layout(template="plotly_white", height=400,
                              legend=dict(orientation="h", y=1.12),
                              margin=dict(l=10, r=10, t=30, b=10))
            fig.update_yaxes(title_text="ROE / margin (%)", secondary_y=False)
            fig.update_yaxes(title_text="Turnover / leverage (x)",
                             secondary_y=True)
            st.plotly_chart(fig, width="stretch")
            note = ("ROE = net profit margin × asset turnover × equity "
                    "multiplier. The dotted factor lines show whether ROE "
                    "is driven by profitability, asset efficiency, or "
                    "leverage.")
            if neg_equity_years:
                note += (f" {neg_equity_years} year(s) with non-positive "
                         "book equity were excluded — DuPont is undefined "
                         "there.")
            st.caption(note)
        else:
            st.info("Insufficient (or negative-equity) balance-sheet history "
                    "for DuPont — the decomposition is undefined when book "
                    "equity is non-positive.")
    else:
        st.info("Balance-sheet history unavailable for DuPont.")

    st.subheader("D · FCF Conversion and Quality")
    df = hist_df(bundle, ["net_income", "ocf", "fcf"])
    if df is not None and df.dropna(how="all").shape[0] >= 2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        x = years_str
        fig.add_trace(go.Bar(x=x, y=np.array(h["net_income"]) / 1e6,
                             name="Net income ($M)", marker_color="#9467bd"),
                      secondary_y=False)
        fig.add_trace(go.Bar(x=x, y=np.array(h["ocf"]) / 1e6,
                             name="Operating CF ($M)", marker_color="#1f77b4"),
                      secondary_y=False)
        fig.add_trace(go.Bar(x=x, y=np.array(h["fcf"]) / 1e6,
                             name="FCF ($M)", marker_color="#2ca02c"),
                      secondary_y=False)
        with np.errstate(all="ignore"):
            ratio = (np.array(h["ocf"], dtype=float)
                     / np.array(h["net_income"], dtype=float))
        fig.add_trace(go.Scatter(x=x, y=ratio, name="OCF / Net income (x)",
                                 line=dict(color="#d62728", width=3)),
                      secondary_y=True)
        fig.update_layout(template="plotly_white", height=400,
                          barmode="group",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text="$ millions", secondary_y=False)
        fig.update_yaxes(title_text="OCF / NI (x)", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Cash-flow history unavailable.")

    st.subheader("E · Revenue and Earnings Trend")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=years_str, y=np.array(h["revenue"]) / 1e6,
                         name="Revenue ($M)", marker_color="#aec7e8"),
                  secondary_y=False)
    fig.add_trace(go.Bar(x=years_str, y=np.array(h["ebitda"]) / 1e6,
                         name="EBITDA ($M)", marker_color="#1f77b4"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=years_str,
                             y=np.array(h["net_income"]) / 1e6,
                             name="Net income ($M)",
                             line=dict(color="#d62728", width=3)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=years_str, y=h["eps"], name="Diluted EPS ($)",
                             line=dict(color="#2ca02c", dash="dot", width=3)),
                  secondary_y=True)
    fig.update_layout(template="plotly_white", height=400, barmode="group",
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(title_text="$ millions", secondary_y=False)
    fig.update_yaxes(title_text="EPS ($)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")

    st.subheader("F · Balance Sheet Health")
    df = hist_df(bundle, ["net_debt", "total_debt", "cash", "ebitda"])
    if df is not None and df.dropna(how="all").shape[0] >= 2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for key, label, color in [("total_debt", "Total debt ($M)", "#d62728"),
                                  ("cash", "Cash ($M)", "#2ca02c"),
                                  ("net_debt", "Net debt ($M)", "#1f77b4")]:
            fig.add_trace(go.Scatter(x=years_str,
                                     y=np.array(h[key], dtype=float) / 1e6,
                                     name=label, mode="lines+markers",
                                     line=dict(color=color)),
                          secondary_y=False)
        with np.errstate(all="ignore"):
            nd_ebitda = (np.array(h["net_debt"], dtype=float)
                         / np.array(h["ebitda"], dtype=float))
        fig.add_trace(go.Scatter(x=years_str, y=nd_ebitda,
                                 name="Net debt / EBITDA (x)",
                                 line=dict(color="#9467bd", dash="dash",
                                           width=3)),
                      secondary_y=True)
        fig.update_layout(template="plotly_white", height=400,
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text="$ millions", secondary_y=False)
        fig.update_yaxes(title_text="Net debt / EBITDA (x)", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Balance-sheet history unavailable.")


def render_reverse_dcf(ticker, bundle, res, sig, price, shares, net_debt,
                       fcf0, eps, ebitda, wacc, coe, tgr, years,
                       exit_multiple, proxy_used, scenarios):
    ev = res["ev"]
    point, stats, weights = res["point"], res["stats"], res["weights"]

    coe_pe = min(1.0 / max(coe - tgr, 1e-9), TERMINAL_PE_CAP)
    bullets = {
        "fcf": [f"Base: LTM FCFF {money_m(fcf0)}"
                + (" (NOPAT proxy)" if proxy_used else "")
                if fcf0 else "Base: FCFF unavailable",
                f"Discount rate: WACC {pct(wacc, 2)}",
                f"Terminal: Gordon Growth at {pct(tgr)} vs {money_b(ev)} EV"],
        "eps": [f"Base: LTM diluted EPS ${eps:,.2f}" if eps is not None
                else "Base: EPS unavailable",
                f"Discount rate: cost of equity {pct(coe, 2)} (CAPM)",
                f"Terminal: P/E 1/(CoE − TGR) = {coe_pe:.1f}x (capped 35x)"],
        "ebitda": [f"Base: LTM EBITDA {money_m(ebitda)}"
                   if ebitda is not None else "Base: EBITDA unavailable",
                   f"Discount rate: WACC {pct(wacc, 2)} (return-consistent: "
                   "interim FCFF + discounted exit proceeds repay today's EV)",
                   f"Terminal: exit at {exit_multiple:.1f}x year-{years} "
                   "EBITDA"
                   + (f" · break-even (0% return) EBITDA CAGR: "
                      f"{pct(res['breakeven'])}"
                      if res["breakeven"] is not None else "")],
    }
    base_missing = {
        "fcf": fcf0 is None or fcf0 <= 0,
        "eps": eps is None or eps <= 0,
        "ebitda": ebitda is None or ebitda <= 0,
    }
    base_names = {"fcf": "FCFF", "eps": "diluted EPS", "ebitda": "EBITDA"}
    for col, key in zip(st.columns(3), METHOD_NAMES):
        with col:
            st.subheader(METHOD_NAMES[key])
            g = point[key]
            if g is None and base_missing[key]:
                st.metric("Implied annual growth", "Not applicable",
                          help=f"This method needs a positive LTM "
                               f"{base_names[key]} base, which is missing "
                               "or non-positive for this company. It is "
                               "excluded rather than guessed at.")
            elif g is None:
                st.metric("Implied annual growth", "Model bounds exceeded",
                          help=BOUNDS_TOOLTIP)
            else:
                st.metric("Implied annual growth", pct(g),
                          help=f"Growth rate sustained for {years} years "
                               "that exactly reproduces today's valuation "
                               "while earning the investor the discount "
                               "rate.")
            st.caption(f"Consensus weight: {weights[key] * 100:.0f}%")
            st.markdown("\n".join(f"- {b}" for b in bullets[key]))

    reason = res["weight_reason"]
    if res["consensus_fallback"]:
        reason += (" — CAUTION: the excluded method(s) were the only ones "
                   "that produced a distribution, so the consensus falls "
                   "back to them; interpret with care")
    st.info(f"**Weighted consensus implied growth: {pct(res['consensus'])}** "
            f"— weights {weights['fcf']:.0%} FCFF / {weights['eps']:.0%} "
            f"earnings / {weights['ebitda']:.0%} EBITDA ({reason}; OCF/NI = "
            + (f"{res['ocf_ni']:.2f}" if res["ocf_ni"] is not None else "N/A")
            + f"). Simple median of method medians: "
            f"{pct(res['simple_median'])}.")
    if res["divergence"] is not None and res["divergence"] > 0.10:
        st.warning(f"**Method divergence: {res['divergence'] * 100:.0f}pp** "
                   "between the highest and lowest method medians. The "
                   "methods materially disagree about what the price "
                   "implies, so the blended consensus can be misleading — "
                   "check each method's base value (FCFF, EPS, EBITDA) and "
                   "lean on the one with the most trustworthy inputs.")

    avail = {k: v for k, v in point.items() if v is not None}
    if avail:
        fig = go.Figure(go.Bar(
            y=[METHOD_NAMES[k] for k in avail],
            x=[v * 100 for v in avail.values()], orientation="h",
            marker_color=[METHOD_COLORS[k] for k in avail],
            text=[pct(v) for v in avail.values()], textposition="outside"))
        fcff_hist = bundle["hist"].get("fcff", [])
        refs = [("1Y", series_cagr(fcff_hist, 1), "dash"),
                ("3Y", series_cagr(fcff_hist, 3), "dot"),
                ("5Y", series_cagr(fcff_hist, 5), "dashdot")]
        for label, v, dash in refs:
            if v is not None:
                fig.add_vline(x=v * 100, line_dash=dash, line_color="#666",
                              annotation_text=f"{label} hist FCFF CAGR",
                              annotation_position="top")
        fig.update_layout(template="plotly_white", height=320,
                          xaxis_title="Implied growth rate (% per year)",
                          margin=dict(l=10, r=40, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("Implied ROIC Check")
    ic = bundle["invested_capital"]
    nopat = (bundle["ebit"] * (1 - bundle["tax_rate"])
             if bundle["ebit"] is not None and bundle["tax_rate"] is not None
             else None)
    if ic and ic > 0 and nopat and nopat > 0 and res["consensus"] is not None:
        roic = nopat / ic
        spread = roic - wacc
        gauge_max = max(roic, wacc) * 100 * 1.6
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=roic * 100,
            number=dict(suffix="%", valueformat=".1f"),
            delta=dict(reference=wacc * 100, suffix="pp vs WACC",
                       valueformat=".1f"),
            gauge=dict(
                axis=dict(range=[0, gauge_max], ticksuffix="%"),
                bar=dict(color="#1f77b4"),
                steps=[dict(range=[0, wacc * 100], color="#f6d3d1"),
                       dict(range=[wacc * 100, gauge_max], color="#d9ecd9")],
                threshold=dict(line=dict(color="#d62728", width=3),
                               value=wacc * 100)),
            title=dict(text="Current ROIC (NOPAT / invested capital)")))
        fig.update_layout(template="plotly_white", height=320,
                          margin=dict(l=30, r=30, t=60, b=10))
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(fig, width="stretch")
        with c2:
            g = res["consensus"]
            rr = g * ic / nopat            # required reinvestment = g/ROIC
            verdict = ("**value creation** — returns clear the cost of "
                       "capital" if spread > 0 else
                       "**value destruction** — growth at returns below the "
                       "cost of capital destroys value")
            st.markdown(
                f"- Current ROIC: **{pct(roic)}** vs WACC **{pct(wacc, 2)}** "
                f"→ spread **{spread * 100:+.1f}pp** ({verdict}).\n"
                f"- Sustaining the consensus implied growth of "
                f"**{pct(g)}** requires adding ≈ {money_b(g * ic)} of "
                f"invested capital per year (growth × capital base of "
                f"{money_b(ic)}).\n"
                f"- That is a required reinvestment rate of **{rr * 100:.0f}%"
                f" of NOPAT** ({money_b(nopat)}). "
                + ("Above 100% means the implied growth is not self-fundable "
                   "at current returns — it would require external capital "
                   "or a step-change in ROIC." if rr > 1.0 else
                   "Below 100%, so the implied growth is self-fundable at "
                   "current returns."))
    else:
        st.info("Implied ROIC check unavailable — needs EBIT, tax rate, "
                "invested capital (equity + debt − cash) and a usable "
                "consensus growth rate.")

    st.divider()

    st.subheader("Bear / Base / Bull Scenarios")
    for col, (name, g_s, w_s) in zip(st.columns(3), scenarios):
        with col:
            value = forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt,
                                      shares)
            if not math.isfinite(value) or value <= 0:
                st.info(f"**{name}** — not computable (check that WACC "
                        f"{pct(w_s, 2)} exceeds TGR {pct(tgr)} and FCFF is "
                        "positive).")
                continue
            upside = value / price - 1
            body = (f"**{name}**\n\n"
                    f"FCFF growth {pct(g_s)} · WACC {pct(w_s, 2)}\n\n"
                    f"Intrinsic value **${value:,.2f}** vs price "
                    f"${price:,.2f}\n\n"
                    f"{'Upside' if upside >= 0 else 'Downside'}: "
                    f"**{upside * 100:+.1f}%**")
            if price > value * 1.2:
                st.error(body + "\n\nCurrent price is a >20% premium to "
                                "this scenario's value.")
            elif price < value:
                st.success(body + "\n\nCurrent price is at a discount to "
                                  "this scenario's value.")
            else:
                st.warning(body)

    st.divider()

    st.subheader("Signal vs History")
    for col, key in zip(st.columns(3), METHOD_NAMES):
        m = sig["per_method"][key]
        with col:
            st.markdown(f"**{METHOD_NAMES[key]}**")
            body = (f"Implied {pct(m['implied'])} vs {m['hist_label']} "
                    f"{pct(m['hist'])}")
            s = m["signal"]
            if s == "PRICED FOR OUTPERFORMANCE":
                st.error(f"**PRICED FOR OUTPERFORMANCE**\n\n{body} — the "
                         "market demands more than history suggests.")
            elif s == "FAIRLY ANCHORED":
                st.warning(f"**FAIRLY ANCHORED**\n\n{body} — expectations "
                           "are within ±3pp of the historical run-rate.")
            elif s == "PRICED FOR DECLINE":
                st.success(f"**PRICED FOR DECLINE**\n\n{body} — the bar is "
                           "set below what the company has delivered.")
            elif s == "NO BASELINE":
                st.info(f"**NO BASELINE**\n\nImplied {pct(m['implied'])}, "
                        "but no historical CAGR could be fetched to compare "
                        "against.")
            else:
                st.info("**NO SIGNAL**\n\nThis method did not produce an "
                        "implied growth rate.")

    if sig["verdict"]:
        st.info(f"**Overall:** {verdict_sentence(sig)}.")
    else:
        st.info("**Overall:** insufficient data to render a verdict.")


def render_monte_carlo(bundle, res, n_sims, tgr, proxy_used):
    stats = res["stats"]
    st.caption(f"{n_sims:,} trials per method, fully vectorized NumPy — "
               f"computed in {res['mc_seconds']:.2f}s. Sampled per trial: "
               "rate shock ~ N(0, 1.0%) applied to WACC and CoE together · "
               f"TGR ~ U({pct(max(0.005, tgr - 0.01))}, {pct(tgr + 0.01)}) "
               "· FCFF ~ N(base, 10%) · EPS ~ N(base, 8%) · exit multiple ~ "
               "Triangular(m−3, m, m+4). The multiple distribution is "
               "right-skewed, so the EV/EBITDA MC median sits slightly "
               "below its point estimate by construction.")

    if res["prob_justified"] is not None:
        base_desc = "the NOPAT proxy" if proxy_used else "LTM FCFF"
        st.metric("Probability current price is justified",
                  pct(res["prob_justified"], 0),
                  help="Share of Monte Carlo trials in which a DCF grown at "
                       "the company's historical FCFF CAGR — applied to "
                       f"{base_desc} under that trial's sampled WACC, "
                       "terminal growth, and base cash flow — produces an "
                       "intrinsic value at or above today's price. High = "
                       "history repeating is enough to justify the price; "
                       "low = the price needs growth above the historical "
                       "run-rate.")
    else:
        st.info("Probability-of-justified-price unavailable — it needs a "
                "computable historical FCFF CAGR and a positive FCFF base "
                "(no proxy fallbacks are silently substituted).")

    hist_cagr = bundle["hist_fcf_cagr"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for key in METHOD_NAMES:
            arr = res["mc"][key]
            arr = arr[np.isfinite(arr)] * 100
            if arr.size:
                fig.add_trace(go.Histogram(
                    x=arr, name=METHOD_NAMES[key], opacity=0.55,
                    marker_color=METHOD_COLORS[key], nbinsx=60))
        if hist_cagr is not None:
            fig.add_vline(x=hist_cagr * 100, line_dash="dash",
                          line_color="#444",
                          annotation_text="Historical FCFF CAGR",
                          annotation_position="top left")
        if res["consensus"] is not None:
            fig.add_vline(x=res["consensus"] * 100, line_dash="dot",
                          line_color="#d62728",
                          annotation_text="Weighted consensus",
                          annotation_position="top right")
        fig.update_layout(template="plotly_white", barmode="overlay",
                          height=380, xaxis_title="Implied growth rate (%)",
                          yaxis_title="Frequency",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        for key in METHOD_NAMES:
            s = stats[key]
            if s is None:
                continue
            fig.add_trace(go.Box(
                x=[METHOD_NAMES[key]], name=METHOD_NAMES[key],
                q1=[s["p25"] * 100], median=[s["p50"] * 100],
                q3=[s["p75"] * 100], lowerfence=[s["p10"] * 100],
                upperfence=[s["p90"] * 100],
                marker_color=METHOD_COLORS[key]))
        fig.update_layout(template="plotly_white", height=380,
                          yaxis_title="Implied growth rate (%)",
                          showlegend=False,
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.add_annotation(text="Whiskers = P10 / P90", xref="paper",
                           yref="paper", x=1, y=1.08, showarrow=False,
                           font=dict(size=11, color="#666"))
        st.plotly_chart(fig, width="stretch")

    rows = []
    for key in METHOD_NAMES:
        s = stats[key]
        if s is None:
            rows.append([METHOD_NAMES[key]] + ["N/A"] * 12)
            continue
        b = s["buckets"]
        rows.append([METHOD_NAMES[key], pct(s["p10"]), pct(s["p25"]),
                     pct(s["p50"]), pct(s["p75"]), pct(s["p90"]),
                     pct(s["mean"]), pct(s["std"]),
                     pct(s["converged"] / s["total"], 0),
                     pct(b["aggressive"]), pct(b["achievable"]),
                     pct(b["modest"]), pct(b["decline"])])
    mc_df = pd.DataFrame(rows, columns=[
        "Method", "P10", "P25", "P50 (median)", "P75", "P90", "Mean",
        "Std Dev", "Convergence", "> 15% (aggressive)", "8–15% (achievable)",
        "0–8% (modest)", "< 0% (decline)"]).set_index("Method")
    st.dataframe(mc_df, width="stretch")
    nonconv = [f"{METHOD_NAMES[k]}: {s['total'] - s['converged']:,} trials"
               for k, s in stats.items()
               if s is not None and s["converged"] < s["total"]]
    if nonconv:
        st.caption("Censored tails — trials requiring growth outside "
                   "[-50%, +150%] are excluded from the statistics ("
                   + " · ".join(nonconv) + "). Percentiles and bucket "
                   "shares understate the censored side accordingly.")


def render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt, shares,
                       scenarios, proxy_used):
    st.subheader("Sensitivity Heatmaps")
    tab1, tab2 = st.tabs(["Implied FCFF Growth vs WACC / TGR",
                          "Implied Stock Price vs Growth / WACC"])
    with tab1:
        st.caption("Implied FCFF CAGR (Method 1) that reprices today's "
                   "enterprise value. Green = the market needs less growth "
                   "(favorable); red = more. Centered on the base case.")
        center1 = res["point"]["fcf"] * 100 if res["point"]["fcf"] is not None \
            else None
        st.plotly_chart(heatmap_fig(res["t1"], center1, "%",
                                    "Terminal growth rate", "WACC",
                                    low_favorable=True), width="stretch")
    with tab2:
        st.caption("Standard-DCF share price for each growth/WACC pair "
                   f"(TGR fixed at {pct(tgr)}). Green = above today's "
                   f"${price:,.2f} price (upside); red = below. Hover any "
                   "cell for exact values.")
        st.plotly_chart(heatmap_fig(res["t2"], float(price), "$",
                                    "WACC", "FCFF growth",
                                    low_favorable=False, height=560),
                        width="stretch")

    st.divider()
    st.subheader("Scenario Return Table")
    rows = []
    for name, g_s, w_s in scenarios:
        value = forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt, shares)
        if math.isfinite(value) and value > 0:
            upside = value / price - 1
            label = ("Overvalued" if price > value * 1.15 else
                     "Undervalued" if price < value * 0.85 else
                     "Fairly Valued")
            rows.append([name, pct(g_s), pct(w_s, 2), f"${value:,.2f}",
                         f"{upside * 100:+.1f}%", label])
        else:
            rows.append([name, pct(g_s), pct(w_s, 2), "N/A", "N/A",
                         "Not computable"])
    st.dataframe(pd.DataFrame(rows, columns=[
        "Scenario", "FCFF growth", "WACC", "Intrinsic value",
        "Upside / downside", "Verdict (±15% band)"]).set_index("Scenario"),
        width="stretch")

    st.divider()
    st.subheader("Forward FCFF Paths — Bear / Base / Bull")
    if fcf0 and fcf0 > 0:
        yrs = list(range(1, years + 1))
        paths = {name: [fcf0 * (1 + g_s) ** t / 1e6 for t in yrs]
                 for name, g_s, _ in scenarios}
        names = [s[0] for s in scenarios]
        fig = base_fig(400)
        lo_name, hi_name = names[0], names[-1]
        fig.add_trace(go.Scatter(x=yrs, y=paths[lo_name], name=lo_name,
                                 line=dict(color="#d62728")))
        fig.add_trace(go.Scatter(x=yrs, y=paths[hi_name], name=hi_name,
                                 fill="tonexty",
                                 fillcolor="rgba(31,119,180,0.12)",
                                 line=dict(color="#2ca02c")))
        if len(names) > 2:
            fig.add_trace(go.Scatter(x=yrs, y=paths[names[1]], name=names[1],
                                     line=dict(color="#1f77b4", width=3)))
        fig.add_hline(y=fcf0 / 1e6, line_dash="dot", line_color="#666",
                      annotation_text="LTM FCFF")
        fig.update_layout(xaxis_title="Year",
                          yaxis_title="Projected FCFF ($M)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("FCFF paths unavailable — no positive FCFF base.")

    st.divider()
    st.subheader("Forward Projection at the Weighted Consensus Growth Rate")
    if res["proj"] is None:
        st.info("No forward projection available — no usable consensus "
                "growth rate or FCFF base.")
        return
    st.markdown(f"Consensus implied growth: **{pct(res['consensus'])}** · "
                f"FCFF discounted at WACC **{pct(wacc, 2)}**"
                + (" · FCFF base is the NOPAT proxy" if proxy_used else ""))
    proj = res["proj"]
    disp = pd.DataFrame({
        "Year": proj["Year"],
        "Projected FCFF": proj["fcf"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Projected EPS": proj["eps"].map(
            lambda v: f"${v:,.2f}" if math.isfinite(v) else "N/A"),
        "PV of FCFF": proj["pv"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Cumulative PV": proj["cum_pv"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Projected Revenue": proj["revenue"].map(
            lambda v: f"${v / 1e6:,.0f}M" if math.isfinite(v) else "N/A"),
    }).set_index("Year")
    st.dataframe(disp, width="stretch")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=proj["Year"], y=proj["fcf"] / 1e6,
                             name="Projected FCFF ($M)", mode="lines+markers",
                             line=dict(color="#1f77b4")), secondary_y=False)
    fig.add_trace(go.Scatter(x=proj["Year"], y=proj["cum_pv"] / 1e6,
                             name="Cumulative PV ($M)", mode="lines+markers",
                             line=dict(color="#9467bd")), secondary_y=False)
    if np.isfinite(proj["revenue"]).any():
        fig.add_trace(go.Scatter(x=proj["Year"], y=proj["revenue"] / 1e6,
                                 name="Projected Revenue ($M)",
                                 mode="lines+markers",
                                 line=dict(color="#2ca02c", dash="dot")),
                      secondary_y=True)
    fig.update_layout(template="plotly_white", height=380,
                      xaxis_title="Year",
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(title_text="FCFF / Cumulative PV ($M)", secondary_y=False)
    fig.update_yaxes(title_text="Revenue ($M)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")


def render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0, eps,
                   wacc, coe, tgr, years):
    ev = res["ev"]

    st.subheader("Reverse P/E Calculator")
    c1, c2, c3 = st.columns(3)
    current_pe = price / eps if eps and eps > 0 else None
    target_pe = c1.number_input(
        "Target P/E (x)", min_value=1.0, max_value=500.0,
        value=bounded(round(current_pe, 1), 1.0, 500.0) if current_pe
        else 20.0, step=0.5, key=f"{ticker}_target_pe")
    term_pe = c2.number_input(
        "Terminal P/E at exit (x)", min_value=1.0, max_value=60.0,
        value=bounded(round(current_pe, 1), 1.0, 35.0) if current_pe
        else 15.0, step=0.5, key=f"{ticker}_term_pe")
    g_pe = solve_growth_for_target_pe(target_pe, coe, term_pe, years)
    with c3:
        if g_pe is None:
            st.metric("Required EPS growth", "Model bounds exceeded",
                      help=BOUNDS_TOOLTIP)
        else:
            st.metric("Required EPS growth", pct(g_pe),
                      help=f"EPS growth sustained for {years} years that "
                           f"makes a {target_pe:.1f}x P/E fair value at the "
                           f"{pct(coe, 2)} cost of equity, exiting at "
                           f"{term_pe:.1f}x.")
    hist_eps = bundle["hist_eps_cagr"]
    if g_pe is not None and hist_eps is not None:
        st.caption(f"Context: justifying {target_pe:.1f}x requires "
                   f"{pct(g_pe)} EPS growth vs the historical diluted-EPS "
                   f"CAGR of {pct(hist_eps)} — "
                   + ("an acceleration." if g_pe > hist_eps else
                      "below what the company has already delivered."))

    st.divider()

    st.subheader("What-If Price Target")
    c1, c2 = st.columns(2)
    g_wi = c1.number_input("Your FCFF growth assumption (%)", min_value=-30.0,
                           max_value=60.0, value=8.0, step=0.5,
                           key=f"{ticker}_wi_g") / 100.0
    w_wi = c2.number_input("Your WACC (%)", min_value=1.0, max_value=50.0,
                           value=bounded(round(wacc * 100, 2), 1.0, 50.0),
                           step=0.25, key=f"{ticker}_wi_w") / 100.0
    value = forward_dcf_price(fcf0, g_wi, w_wi, tgr, years, net_debt, shares)
    entry_15 = forward_dcf_price(fcf0, g_wi, 0.15, tgr, years, net_debt,
                                 shares)
    m1, m2, m3 = st.columns(3)
    if math.isfinite(value) and value > 0:
        m1.metric("Intrinsic value / share", f"${value:,.2f}")
        m2.metric("Upside vs current price",
                  f"{(value / price - 1) * 100:+.1f}%")
    else:
        m1.metric("Intrinsic value / share", "N/A",
                  help="Needs positive FCFF and WACC above the terminal "
                       "growth rate.")
    if math.isfinite(entry_15) and entry_15 > 0:
        m3.metric("Entry price for a 15% enterprise IRR", f"${entry_15:,.2f}",
                  help="The DCF value with FCFF discounted at 15% — buying "
                       "at or below this price earns ~15% annually at the "
                       "ENTERPRISE level if your growth assumption plays "
                       "out. The realized equity IRR will differ with "
                       "leverage.")

    st.divider()

    st.subheader("IRR Calculator (enterprise-level)")
    irr = st.number_input("Target IRR (%)", min_value=2.0, max_value=40.0,
                          value=15.0, step=0.5,
                          key=f"{ticker}_irr") / 100.0
    g_irr = solve_implied_fcf_growth(ev, fcf0, irr, tgr, years) \
        if irr - tgr >= MIN_SPREAD else None
    c1, c2, c3 = st.columns(3)
    if g_irr is None:
        c1.metric("Required FCFF growth", "Model bounds exceeded",
                  help=BOUNDS_TOOLTIP + " Also requires the target IRR to "
                       "exceed the terminal growth rate.")
    else:
        c1.metric("Required FCFF growth", pct(g_irr),
                  help=f"FCFF growth at which the ENTERPRISE (equity plus "
                       f"net debt) earns {pct(irr, 0)} per year over "
                       f"{years} years at today's EV. The equity IRR will "
                       "be amplified above this when the enterprise return "
                       "exceeds the cost of debt, and dampened below it "
                       "otherwise.")
    c2.metric("Historical FCFF CAGR", pct(bundle["hist_fcf_cagr"]))
    c3.metric("Market-implied growth (at WACC)", pct(res["point"]["fcf"]))
    if g_irr is not None and bundle["hist_fcf_cagr"] is not None:
        st.caption("If the required growth is far above the historical "
                   "CAGR, today's price makes that IRR unlikely without a "
                   "fundamental acceleration.")

    st.divider()

    st.subheader("Earnings Quality Flags")
    h = bundle["hist"]
    flags = []

    def add_flag(name, value_str, threshold, ok, explanation):
        flags.append([name, value_str, threshold,
                      "✅ Pass" if ok else "🚩 Flag" if ok is not None
                      else "— No data", explanation])

    ocf, ni, fcf_raw = bundle["ocf"], bundle["net_income"], bundle["fcf"]
    if ocf is not None and ni is not None and ni > 0:
        r = ocf / ni
        add_flag("OCF / Net Income", f"{r:.2f}", "≥ 0.80", r >= 0.8,
                 "Earnings should be backed by operating cash, not accruals.")
    else:
        add_flag("OCF / Net Income", "N/A", "≥ 0.80", None,
                 "Earnings should be backed by operating cash, not accruals.")
    if fcf_raw is not None and ni is not None and ni > 0:
        r = fcf_raw / ni
        add_flag("FCF / Net Income", f"{r:.2f}", "≥ 0.60", r >= 0.6,
                 "Profit that never converts to free cash cannot fund "
                 "returns to shareholders.")
    else:
        add_flag("FCF / Net Income", "N/A", "≥ 0.60", None,
                 "Profit that never converts to free cash cannot fund "
                 "returns to shareholders.")
    rec_g = series_cagr(h.get("receivables", []), 1)
    rev_g = series_cagr(h.get("revenue", []), 1)
    if rec_g is not None and rev_g is not None:
        add_flag("Receivables vs revenue growth",
                 f"{pct(rec_g)} vs {pct(rev_g)}",
                 "receivables ≤ revenue + 2pp", rec_g <= rev_g + 0.02,
                 "Receivables growing faster than sales can signal pulled-"
                 "forward or low-quality revenue.")
    else:
        add_flag("Receivables vs revenue growth", "N/A",
                 "receivables ≤ revenue + 2pp", None,
                 "Receivables growing faster than sales can signal pulled-"
                 "forward or low-quality revenue.")
    capex_l, rev_l = h.get("capex", []), h.get("revenue", [])
    intensities = [c / r for c, r in zip(capex_l, rev_l)
                   if math.isfinite(c) and math.isfinite(r) and r > 0]
    if len(intensities) >= 3:
        latest, avg_prior = intensities[-1], float(np.mean(intensities[:-1]))
        add_flag("Capex intensity (capex / revenue)",
                 f"{latest * 100:.1f}% vs {avg_prior * 100:.1f}% avg",
                 "≤ 1.2× prior average", latest <= avg_prior * 1.2,
                 "A sustained rise in capital intensity pressures future "
                 "free cash flow margins.")
    else:
        add_flag("Capex intensity (capex / revenue)", "N/A",
                 "≤ 1.2× prior average", None,
                 "A sustained rise in capital intensity pressures future "
                 "free cash flow margins.")
    nd, eb = h.get("net_debt", []), h.get("ebitda", [])
    lev = [n / e for n, e in zip(nd, eb)
           if math.isfinite(n) and math.isfinite(e) and e > 0]
    if len(lev) >= 4:
        rising3 = all(lev[i] > lev[i - 1] for i in range(len(lev) - 3,
                                                        len(lev)))
        add_flag("Net debt / EBITDA trend",
                 " → ".join(f"{v:.1f}x" for v in lev[-4:]),
                 "not rising 3+ consecutive years", not rising3,
                 "Leverage compounding upward for years narrows the margin "
                 "for error.")
    else:
        add_flag("Net debt / EBITDA trend",
                 " → ".join(f"{v:.1f}x" for v in lev[-4:]) if lev else "N/A",
                 "not rising 3+ consecutive years", None,
                 "Leverage compounding upward for years narrows the margin "
                 "for error.")
    st.dataframe(pd.DataFrame(
        flags, columns=["Flag", "Current value", "Threshold", "Status",
                        "Why it matters"]).set_index("Flag"),
        width="stretch")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Reverse DCF", page_icon="📉", layout="wide")

    # ----------------------------- sidebar -----------------------------------
    st.sidebar.title("📉 Reverse DCF")
    with st.sidebar.form("run_form", border=False):
        ticker_in = st.text_input("Stock ticker",
                                  placeholder="e.g. NKE, AAPL, TSLA")
        submitted = st.form_submit_button("▶  Run Analysis", type="primary",
                                          width="stretch")
    if submitted:
        cleaned = ticker_in.strip().lstrip("$").strip().upper()
        if cleaned:
            st.session_state["ticker"] = cleaned
        else:
            st.sidebar.warning("Enter a ticker first.")

    ticker = st.session_state.get("ticker")
    if not ticker:
        st.title("Reverse DCF — what growth is the market pricing in?")
        st.markdown(
            "Instead of guessing what a stock is *worth*, this tool back-"
            "solves the **growth rate already embedded in today's price** "
            "using three return-consistent reverse-DCF methods, stress-tests "
            "the answer with a Monte Carlo simulation, and surrounds it with "
            "historical context, integrity checks on the data itself, "
            "scenarios, and an analyst toolkit.\n\n"
            "**Enter a ticker in the sidebar and click Run Analysis.** All "
            "data is fetched free from Yahoo Finance — no API keys, no "
            "logins.")
        st.stop()

    if st.sidebar.button("↻ Refresh Yahoo data", width="stretch",
                         help="Clear the 1-hour data cache and refetch "
                              "everything from Yahoo Finance."):
        fetch_bundle.clear()
        fetch_risk_free.clear()
        run_analysis.clear()

    with st.spinner("Fetching data and running analysis..."):
        bundle = fetch_bundle(ticker)
    if not bundle["ok"]:
        # Never cache a failed fetch — the next click must retry for real.
        try:
            fetch_bundle.clear(ticker)
        except Exception:                              # noqa: BLE001
            fetch_bundle.clear()
        failed = bundle.get("fetch_log") or []
        detail = (" Yahoo endpoints that failed: " + ", ".join(failed) + ".") \
            if failed else ""
        st.error(f"Could not fetch usable data for ticker **{ticker}**."
                 f"{detail}\n\n"
                 "- If the symbol is wrong, correct it (examples: NKE, AAPL, "
                 "RY.TO, AZN.L).\n"
                 "- If the symbol is right, Yahoo Finance is likely "
                 "rate-limiting this server — wait a minute and click "
                 "**Run Analysis** again.")
        st.stop()

    # -- overrides ---------------------------------------------------------------
    with st.sidebar.expander("Override Fetched Data"):
        st.caption("Pre-filled from Yahoo Finance. Edit any value to "
                   "override it.")
        price = override_input("Stock price ($/share)", bundle["price"], 1.0,
                               f"{ticker}_price")
        shares = override_input("Shares outstanding (millions)",
                                bundle["shares"], 1e6, f"{ticker}_shares")
        fcff_in = override_input(
            "LTM FCFF ($ millions) — OCF + after-tax interest − capex",
            bundle["fcff"], 1e6, f"{ticker}_fcff")
        eps = override_input("LTM diluted EPS ($/share)", bundle["eps"], 1.0,
                             f"{ticker}_eps")
        ebitda = override_input("LTM EBITDA ($ millions)", bundle["ebitda"],
                                1e6, f"{ticker}_ebitda")
        net_debt = override_input("Net debt ($ millions, debt − cash)",
                                  bundle["net_debt"], 1e6, f"{ticker}_netdebt")
        revenue = override_input("LTM revenue ($ millions)", bundle["revenue"],
                                 1e6, f"{ticker}_rev")
        ebit = override_input("LTM EBIT ($ millions)", bundle["ebit"], 1e6,
                              f"{ticker}_ebit")
        tax_in = override_input("Effective tax rate (%)", bundle["tax_rate"],
                                0.01, f"{ticker}_tax")
        beta_in = override_input("Beta", bundle["beta"], 1.0, f"{ticker}_beta")
    bundle = dict(bundle)
    bundle["revenue"], bundle["ebit"] = revenue, ebit
    bundle["tax_rate"] = min(max(tax_in, 0.0), 0.99) if tax_in is not None \
        else None
    bundle["beta"] = beta_in

    # -- model parameters -----------------------------------------------------
    st.sidebar.subheader("Model Parameters")
    years = st.sidebar.slider("Forecast period (years)", 5, 15, 10)

    rf = fetch_risk_free()
    rf_used = rf if rf is not None else 0.04
    beta = bundle["beta"] if bundle["beta"] is not None else 1.0
    coe = min(max(rf_used + beta * ERP, COE_FLOOR), COE_CAP)

    # True WACC: E/V x CoE + D/V x Kd x (1 - tax)
    mcap_est = (price or 0) * (shares or 0)
    debt_est = bundle.get("total_debt")
    if debt_est is None and net_debt is not None:
        debt_est = max(net_debt, 0.0)
    kd_note = ""
    if bundle.get("interest") and debt_est and debt_est > 0:
        kd = bundle["interest"] / debt_est
        kd = min(max(kd, rf_used * 0.8), rf_used + 0.10)
    else:
        kd = rf_used + 0.015
        kd_note = " (estimated: rf + 1.5%)"
    tax_for_wacc = bundle["tax_rate"] if bundle["tax_rate"] is not None \
        else 0.21
    if mcap_est > 0 and debt_est is not None and debt_est >= 0 \
            and mcap_est + debt_est > 0:
        wacc_raw = ((mcap_est * coe + debt_est * kd * (1 - tax_for_wacc))
                    / (mcap_est + debt_est))
        d_v = debt_est / (mcap_est + debt_est)
    else:
        wacc_raw, d_v = coe, 0.0
    wacc_default = round(min(max(wacc_raw, WACC_FLOOR), WACC_CAP) * 100, 2)
    wacc_pct = st.sidebar.number_input(
        "WACC (%)", min_value=0.1, max_value=50.0,
        value=bounded(wacc_default, 0.1, 50.0), step=0.25,
        key=f"{ticker}_wacc")
    wacc = wacc_pct / 100.0
    rf_note = f"{rf_used * 100:.2f}%" + ("" if rf is not None
                                         else " (fallback — ^TNX failed)")
    beta_note = f"{beta:.2f}" + ("" if bundle["beta"] is not None
                                 else " (assumed)")
    st.sidebar.caption(
        f"CoE (CAPM) = rf {rf_note} + beta {beta_note} × 5.5% ERP = "
        f"{pct(coe, 2)} · Kd = {pct(kd, 2)}{kd_note} · D/V = "
        f"{d_v * 100:.0f}% → WACC = {wacc_default:.2f}% (bounded "
        f"[{WACC_FLOOR * 100:.0f}%, {WACC_CAP * 100:.0f}%]). The earnings "
        f"method always discounts at the CAPM CoE ({pct(coe, 2)}) — the "
        "WACC override applies to the FCFF and EBITDA methods."
        + (" **:orange[Manual WACC override active.]**"
           if abs(wacc_pct - wacc_default) > 1e-9 else ""))

    tgr = st.sidebar.slider("Terminal growth rate (%)", 1.0, 4.5, 2.5, 0.1,
                            format="%.1f%%") / 100.0
    if tgr > TGR_SOFT_CAP:
        st.sidebar.warning("**TGR above 3.5% exceeds long-run nominal GDP "
                           "consensus. This inflates implied values "
                           "significantly.** Proceeding anyway — interpret "
                           "with care.")
    exit_multiple = st.sidebar.slider("Terminal EV/EBITDA multiple (x)",
                                      6.0, 20.0, 12.0, 0.5, format="%.1fx")
    n_sims = st.sidebar.selectbox("Monte Carlo simulations",
                                  [1000, 2000, 5000], index=1)

    # -- validation ---------------------------------------------------------------
    problems = []
    if price is None or price <= 0:
        problems.append("stock price (must be > 0)")
    if shares is None or shares <= 0:
        problems.append("shares outstanding (must be > 0)")
    if net_debt is None:
        problems.append("net debt")
    if problems:
        st.error("Cannot run the analysis without a valid: "
                 + ", ".join(problems) + ". Please fix these under "
                 "**Override Fetched Data** in the sidebar.")
        st.stop()
    if wacc - tgr < MIN_SPREAD:
        st.error(f"WACC ({pct(wacc)}) must exceed the terminal growth rate "
                 f"({pct(tgr)}) for the Gordon Growth terminal value to be "
                 "defined. Raise WACC or lower the terminal growth rate.")
        st.stop()

    # -- negative-FCFF proxy substitution ----------------------------------------
    fcf0, proxy_used, proxy_note = fcff_in, False, ""
    if fcff_in is not None and fcff_in <= 0:
        if bundle["ebit"] is not None and bundle["tax_rate"] is not None:
            fcf0 = bundle["ebit"] * (1.0 - bundle["tax_rate"])
            proxy_used = True
            proxy_note = (
                f"LTM FCFF is negative (${fcff_in / 1e6:,.0f}M). "
                f"Substituting the NOPAT proxy EBIT × (1 − tax rate) = "
                f"${bundle['ebit'] / 1e6:,.0f}M × "
                f"{1 - bundle['tax_rate']:.2f} = ${fcf0 / 1e6:,.0f}M for all "
                "FCFF-based calculations.")
        else:
            fcf0 = None
            proxy_note = ("LTM FCFF is negative and the EBIT × (1 − tax "
                          "rate) proxy could not be built (EBIT or tax rate "
                          "missing). FCFF-based methods are unavailable.")

    # Historical FCFF baseline — used ONLY when it genuinely exists
    hist_g = bundle["hist_fcf_cagr"]
    with st.spinner("Fetching data and running analysis..."):
        res = run_analysis(price, shares, net_debt, fcf0, eps, ebitda,
                           bundle["revenue"], bundle["ocf"],
                           bundle["net_income"], fcff_in, wacc, coe, tgr,
                           years, exit_multiple, n_sims, hist_g)
    ev = res["ev"]
    mcap = price * shares
    sig = compute_signals(bundle, res["stats"], res["point"])
    checks, confidence = integrity_checks(bundle, price, shares, eps, ebitda,
                                          net_debt)

    # -- scenario inputs (defaults depend on the consensus, so rendered last) --
    cons = res["consensus"]
    base_g_default = round((cons if cons is not None else 0.06) * 100, 1)
    with st.sidebar.expander("Scenarios (Bear / Base / Bull)", expanded=False):
        cols = st.columns(3)
        defaults = [
            ("Bear", 3.0, bounded(wacc * 100 + 2.0, 1.0, 50.0)),
            ("Base", bounded(base_g_default, -30.0, 60.0),
             bounded(wacc * 100, 1.0, 50.0)),
            ("Bull", bounded(base_g_default + 5.0, -30.0, 60.0),
             bounded(max(wacc * 100 - 1.5, tgr * 100 + 0.6), 1.0, 50.0)),
        ]
        scenarios = []
        for col, (name, g_d, w_d) in zip(cols, defaults):
            with col:
                st.markdown(f"**{name}**")
                g_s = st.number_input("g %", value=g_d, step=0.5,
                                      min_value=-30.0, max_value=60.0,
                                      key=f"{ticker}_{name}_g") / 100.0
                w_s = st.number_input("WACC %", value=w_d, step=0.25,
                                      min_value=1.0, max_value=50.0,
                                      key=f"{ticker}_{name}_w") / 100.0
                scenarios.append((name, g_s, w_s))

    # ====================== company header band ======================
    sector = f" · {bundle['sector']}" if bundle["sector"] else ""
    ltm_label = bundle["ltm_period"] or "n/a"
    ccy = bundle.get("fin_ccy") or bundle.get("trade_ccy") or "USD"
    conf_color = {"HIGH": "#2e7d32", "MEDIUM": "#b26a00",
                  "LOW": "#c62828"}[confidence]
    st.markdown(
        f"""<div style="background:linear-gradient(90deg,#0e1726,#16263d);
        color:#fff;padding:18px 26px;border-radius:12px;display:flex;
        flex-wrap:wrap;gap:14px 40px;align-items:baseline;margin-bottom:6px;">
        <div><span style="font-size:1.45rem;font-weight:700;">{bundle['name']}
        </span>&nbsp;<span style="opacity:.65;font-size:1.05rem;">({ticker}
        {sector})</span></div>
        <div style="opacity:.85;">Price&nbsp;<b style="font-size:1.15rem;">
        ${price:,.2f}</b></div>
        <div style="opacity:.85;">Market cap&nbsp;<b style="font-size:1.15rem;">
        {money_b(mcap)}</b></div>
        <div style="opacity:.85;">Enterprise value&nbsp;
        <b style="font-size:1.15rem;">{money_b(ev)}</b></div>
        <div style="opacity:.85;">LTM through&nbsp;<b>{ltm_label}</b>
        &nbsp;·&nbsp;{ccy}</div>
        <div><span style="background:{conf_color};padding:3px 12px;
        border-radius:12px;font-size:.85rem;font-weight:600;">DATA
        CONFIDENCE: {confidence}</span></div>
        </div>""", unsafe_allow_html=True)

    if proxy_note:
        st.warning(proxy_note)

    # ====================== executive summary ======================
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Market-implied growth", pct(res["consensus"]),
              help="Weighted consensus of the three methods' Monte Carlo "
                   "medians.")
    e2.metric("Historical FCFF CAGR", pct(bundle["hist_fcf_cagr"]),
              help=f"Longest span available "
                   f"({bundle['hist_span_years'] or '~5'} years).")
    verdict_short = {"PRICED FOR OUTPERFORMANCE": "Outperformance",
                     "FAIRLY ANCHORED": "Anchored",
                     "PRICED FOR DECLINE": "Decline",
                     "MIXED SIGNALS": "Mixed"}
    e3.metric("Verdict", verdict_short.get(sig["verdict"], "N/A"),
              help="Majority signal across the three methods vs their "
                   "historical baselines.")
    e4.metric("P(price justified by history)",
              pct(res["prob_justified"], 0) if res["prob_justified"]
              is not None else "N/A",
              help="Monte Carlo share of trials where repeating the "
                   "historical FCFF CAGR supports today's price.")
    ic, ebit_b, tax_b = (bundle["invested_capital"], bundle["ebit"],
                         bundle["tax_rate"])
    roic_spread = ((ebit_b * (1 - tax_b)) / ic - wacc
                   if ic and ic > 0 and ebit_b and tax_b is not None
                   and ebit_b > 0 else None)
    e5.metric("ROIC − WACC spread",
              f"{roic_spread * 100:+.1f}pp" if roic_spread is not None
              else "N/A",
              help="Positive = the business earns above its cost of "
                   "capital; growth creates value.")
    if sig["verdict"]:
        st.markdown(f"**Bottom line:** {verdict_sentence(sig)}.")

    # ---- integrity panel + memo download --------------------------------------
    warn_ct = sum(1 for lv, _, _ in checks if lv == "warn")
    note_ct = sum(1 for lv, _, _ in checks if lv == "note")
    with st.expander(f"🛡️ Data integrity checks — {warn_ct} warning(s), "
                     f"{note_ct} note(s)"):
        for lv, label, detail in checks:
            icon = {"pass": "✅", "note": "ℹ️", "warn": "⚠️"}[lv]
            st.markdown(f"{icon} **{label}** — {detail}")
    memo = build_memo(ticker, bundle, res, sig, price, shares, net_debt,
                      fcf0, eps, ebitda, wacc, coe, tgr, years,
                      exit_multiple, n_sims, scenarios, checks, confidence,
                      proxy_used)
    st.download_button("⬇️ Download analyst memo (Markdown)", data=memo,
                       file_name=f"{ticker}_reverse_dcf_memo.md",
                       mime="text/markdown")

    # ====================== six tabs ======================
    tabs = st.tabs(["📋 Company Snapshot", "📜 Historical Deep Dive",
                    "🔁 Reverse DCF Results", "🎲 Monte Carlo Simulation",
                    "🌡️ Sensitivity & Scenarios", "🧰 Analyst Toolkit"])
    with tabs[0]:
        render_snapshot(ticker, bundle, price, shares, fcff_in, eps, ebitda,
                        net_debt, ev)
    with tabs[1]:
        render_history(bundle)
    with tabs[2]:
        render_reverse_dcf(ticker, bundle, res, sig, price, shares, net_debt,
                           fcf0, eps, ebitda, wacc, coe, tgr, years,
                           exit_multiple, proxy_used, scenarios)
    with tabs[3]:
        render_monte_carlo(bundle, res, n_sims, tgr, proxy_used)
    with tabs[4]:
        render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt,
                           shares, scenarios, proxy_used)
    with tabs[5]:
        render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0,
                       eps, wacc, coe, tgr, years)

    st.caption("Data: Yahoo Finance via yfinance (cached for 1 hour). This "
               "tool frames market expectations; it is not investment advice.")


if __name__ == "__main__":
    main()
