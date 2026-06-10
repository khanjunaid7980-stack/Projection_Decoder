"""
Reverse DCF — Streamlit equity research terminal.

Back-solves the growth expectations embedded in a stock's current price
(three reverse-DCF methods), stress-tests them with a vectorized Monte
Carlo simulation, and surrounds the answer with historical context:
multi-period CAGRs, margin trends, DuPont decomposition, FCF quality,
buyback decomposition, scenarios, and an analyst toolkit.

Free to run: all data comes from Yahoo Finance via yfinance. No API keys,
no logins, no paid services. Deployable as-is on Streamlit Community Cloud.
"""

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
# Model constants (financial logic identical to the original terminal script)
# ---------------------------------------------------------------------------
G_LO, G_HI = -0.50, 1.50          # bisection search range for implied growth
BISECT_ITERS = 300
MIN_SPREAD = 0.0025               # minimum (discount rate - TGR) for Gordon TV
TERMINAL_PE_CAP = 35.0
WACC_FLOOR, WACC_CAP = 0.06, 0.18
ERP = 0.055
TGR_SOFT_CAP = 0.035              # warn (don't block) above long-run GDP
MC_SEED = 20240613                # fixed seed -> reproducible, cache-friendly

METHOD_NAMES = {"fcf": "FCF-Based", "eps": "Earnings-Based",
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
    """PV of an N-year FCF stream plus Gordon Growth terminal value."""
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


def solve_growth_for_target_pe(target_pe, coe, terminal_pe, years):
    """EPS growth such that the PV of $1 of EPS exiting at terminal_pe = target_pe."""
    if target_pe is None or target_pe <= 0 or terminal_pe <= 0:
        return None
    return bisect_growth(
        lambda g: float(pv_eps_with_pe(1.0, g, coe, terminal_pe, years)),
        target_pe)


def implied_ebitda_cagr(ev, exit_multiple, ebitda0, years):
    if ev is None or ebitda0 is None or ebitda0 <= 0 or exit_multiple <= 0:
        return None
    ratio = (ev / exit_multiple) / ebitda0
    if ratio <= 0:
        return None
    return ratio ** (1.0 / years) - 1.0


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


def draw_samples(fcf0, eps0, wacc, exit_multiple, n, rng):
    """Pre-generate all random parameter vectors for the Monte Carlo at once."""
    wacc_s = rng.normal(wacc, 0.010, n)                        # sigma = 1.0%
    tgr_s = rng.uniform(0.015, 0.035, n)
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
    return {"wacc": wacc_s, "tgr": tgr_s, "fcf": fcf_s, "eps": eps_s,
            "mult": mult_s}


def run_monte_carlo(ev, price, fcf0, eps0, ebitda0, wacc, exit_multiple,
                    years, n, rng):
    """Reverse-solve all three methods for every trial, fully vectorized."""
    s = draw_samples(fcf0, eps0, wacc, exit_multiple, n, rng)
    return solve_mc(s, ev, price, ebitda0, years)


def solve_mc(s, ev, price, ebitda0, years):
    n = s["wacc"].size
    spread_ok = (s["wacc"] - s["tgr"]) >= MIN_SPREAD

    valid1 = spread_ok & np.isfinite(s["fcf"]) & (s["fcf"] > 0)
    g1 = _vector_bisect(
        lambda g: pv_fcf_total(s["fcf"], g, s["wacc"], s["tgr"], years) - ev,
        n, valid1)

    valid2 = np.isfinite(s["eps"]) & (s["eps"] > 0)
    g2 = _vector_bisect(
        lambda g: pv_eps_total(s["eps"], g, s["wacc"], s["tgr"], years) - price,
        n, valid2)

    if ebitda0 is not None and ebitda0 > 0:
        with np.errstate(all="ignore"):
            ratio = ev / (s["mult"] * ebitda0)
            g3 = np.where(ratio > 0, ratio ** (1.0 / years) - 1.0, np.nan)
    else:
        g3 = np.full(n, np.nan)

    return {"fcf": g1, "eps": g2, "ebitda": g3}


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
    """Standard (forward) DCF share price from an assumed FCF growth rate."""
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


# ---------------------------------------------------------------------------
# Data fetching (cached; refreshes hourly)
# ---------------------------------------------------------------------------
def _row_value(df, labels, col=0):
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            vals = df.loc[label].dropna()
            if len(vals) > col:
                v = float(vals.iloc[col])
                if math.isfinite(v):
                    return v
    return None


def _ltm_sum(qdf, labels):
    if qdf is None or getattr(qdf, "empty", True):
        return None
    for label in labels:
        if label in qdf.index:
            row = qdf.loc[label].dropna()
            if len(row) >= 4:
                return float(row.iloc[:4].sum())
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
                            f = float(df.at[lab, c])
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
    clean = [(i, v) for i, v in enumerate(vals) if math.isfinite(v)]
    if len(clean) < 2:
        return None, None
    (i0, a), (i1, b) = clean[0], clean[-1]
    span = i1 - i0
    if span < 1 or a <= 0 or b <= 0:
        return None, span if span >= 1 else None
    return (b / a) ** (1.0 / span) - 1.0, span


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bundle(ticker: str) -> dict:
    """Fetch everything from yfinance. Missing fields are None, never zero."""
    out = {k: None for k in
           ("name", "sector", "price", "shares", "total_debt", "cash",
            "net_debt", "revenue", "gross_profit", "ebitda", "ebit",
            "net_income", "ocf", "capex", "fcf", "eps", "beta", "tax_rate",
            "book_value_ps", "invested_capital", "hist_rev_cagr",
            "hist_fcf_cagr", "hist_eps_cagr", "hist_ebitda_cagr",
            "hist_span_years", "ltm_period")}
    out["ok"] = False
    out["hist"] = {"years": []}
    try:
        tk = yf.Ticker(ticker)

        def safe(fn):
            try:
                return fn()
            except Exception:                          # noqa: BLE001
                return None

        info = safe(lambda: tk.info) or {}
        fast = safe(lambda: tk.fast_info)
        q_is = safe(lambda: tk.quarterly_income_stmt)
        a_is = safe(lambda: tk.income_stmt)
        q_cf = safe(lambda: tk.quarterly_cashflow)
        a_cf = safe(lambda: tk.cashflow)
        q_bs = safe(lambda: tk.quarterly_balance_sheet)
        a_bs = safe(lambda: tk.balance_sheet)

        out["name"] = info.get("longName") or info.get("shortName") or ticker
        out["sector"] = info.get("sector")

        def fast_attr(name):
            try:
                v = getattr(fast, name)
                return float(v) if v else None
            except Exception:                          # noqa: BLE001
                return None

        out["price"] = (fast_attr("last_price") or info.get("currentPrice")
                        or info.get("regularMarketPrice"))
        if out["price"] is None:
            hist = safe(lambda: tk.history(period="5d"))
            if hist is not None and not hist.empty:
                out["price"] = float(hist["Close"].iloc[-1])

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

        def ltm(labels, q_df, a_df, info_key=None):
            v = _ltm_sum(q_df, labels)
            if v is not None:
                return v
            if info_key and info.get(info_key) is not None:
                return float(info[info_key])
            return _row_value(a_df, labels)

        out["revenue"] = ltm(["Total Revenue"], q_is, a_is, "totalRevenue")
        out["gross_profit"] = ltm(["Gross Profit"], q_is, a_is)
        out["ebitda"] = ltm(["EBITDA", "Normalized EBITDA"], q_is, a_is,
                            "ebitda")
        out["ebit"] = ltm(["EBIT", "Operating Income"], q_is, a_is)
        out["net_income"] = ltm(["Net Income",
                                 "Net Income Common Stockholders"], q_is, a_is)
        out["ocf"] = ltm(["Operating Cash Flow",
                          "Cash Flow From Continuing Operating Activities"],
                         q_cf, a_cf, "operatingCashflow")
        capex = ltm(["Capital Expenditure"], q_cf, a_cf)
        out["capex"] = abs(capex) if capex is not None else None
        if out["ocf"] is not None and out["capex"] is not None:
            out["fcf"] = out["ocf"] - out["capex"]

        if info.get("trailingEps") is not None:
            out["eps"] = float(info["trailingEps"])
        else:
            v = _ltm_sum(q_is, ["Diluted EPS"])
            if v is not None:
                out["eps"] = v
            elif out["net_income"] is not None and out["shares"]:
                out["eps"] = out["net_income"] / out["shares"]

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
        out["hist_rev_cagr"], span = _longest_cagr(h.get("revenue"))
        out["hist_span_years"] = span
        out["hist_fcf_cagr"], fspan = _longest_cagr(h.get("fcf"))
        out["hist_span_years"] = out["hist_span_years"] or fspan
        out["hist_eps_cagr"], _ = _longest_cagr(h.get("net_income"))
        out["hist_ebitda_cagr"], _ = _longest_cagr(h.get("ebitda"))

        out["ok"] = any(out[k] is not None
                        for k in ("price", "shares", "revenue"))
    except Exception:                                  # noqa: BLE001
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
                 ocf, net_income, fcf_raw, wacc, tgr, years, exit_multiple,
                 n_sims, hist_g):
    ev = price * shares + net_debt

    point = {
        "fcf": solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years),
        "eps": solve_implied_eps_growth(price, eps0, wacc, tgr, years),
        "ebitda": implied_ebitda_cagr(ev, exit_multiple, ebitda0, years),
    }

    t0 = time.time()
    rng = np.random.default_rng(MC_SEED)
    samples = draw_samples(fcf0, eps0, wacc, exit_multiple, n_sims, rng)
    mc = solve_mc(samples, ev, price, ebitda0, years)
    stats = {k: mc_stats(v) for k, v in mc.items()}
    mc_seconds = time.time() - t0

    # Weighted consensus (dynamic weights by FCF sign and cash conversion)
    weights, weight_reason, ocf_ni = consensus_weights(fcf_raw, ocf, net_income)
    avail = {k: stats[k]["p50"] for k in stats if stats[k] is not None}
    wsum = sum(weights[k] for k in avail)
    if avail and wsum > 0:
        consensus = sum(weights[k] * avail[k] for k in avail) / wsum
    elif avail:
        consensus = float(np.median(list(avail.values())))
    else:
        consensus = None

    # Probability today's price is justified if history simply repeats:
    # per trial, value the company at the historical FCF CAGR under sampled
    # WACC / TGR / base-FCF and compare to the current price.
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

    # Sensitivity 1: implied FCF growth across WACC (rows) x TGR (cols)
    wacc_rows = [wacc - 0.02 + 0.005 * i for i in range(9)]
    tgr_cols = [0.015 + 0.005 * i for i in range(5)]

    def t1_cell(w, t):
        g = solve_implied_fcf_growth(ev, fcf0, w, t, years) if w > 0 else None
        return g * 100 if g is not None else np.nan

    t1 = pd.DataFrame(
        [[t1_cell(w, t) for t in tgr_cols] for w in wacc_rows],
        index=[f"{w * 100:.1f}%" for w in wacc_rows],
        columns=[f"{t * 100:.1f}%" for t in tgr_cols])

    # Sensitivity 2: DCF share price across FCF growth (rows) x WACC (cols)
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

    return {"ev": ev, "point": point, "mc": mc, "stats": stats,
            "weights": weights, "weight_reason": weight_reason,
            "ocf_ni": ocf_ni, "consensus": consensus,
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
        ("P/FCF", ratio_or_na(mcap, fcf_in)),
        ("EV/EBIT", ratio_or_na(ev, bundle["ebit"])),
        ("Price/Book", f"{price / bundle['book_value_ps']:,.1f}x"
         if bundle["book_value_ps"] and bundle["book_value_ps"] > 0
         else "N/A"),
    ]
    for col, (label, value) in zip(st.columns(6), cards):
        col.metric(label, value)

    st.divider()
    left, right = st.columns([1, 2])

    # ---- FCF quality score -----------------------------------------------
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

    # ---- Buyback contribution ---------------------------------------------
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

    # ---- Capital allocation -------------------------------------------------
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
        pairs = [(l, v) for l, v in zip(labels, values) if v > 0]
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

    # ---- A: multi-period CAGR table ---------------------------------------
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

    st.dataframe(cagr_df.style.apply(colorize, axis=None)
                 .format("{:.1f}%", na_rep="N/A"), width="stretch")
    st.caption("Green = positive and accelerating vs the longer horizon; "
               "red = negative or decelerating. Yahoo's free statements "
               "cover ~4–5 fiscal years, so 5Y/10Y may be N/A.")

    # ---- B: margin trends ------------------------------------------------------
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

    # ---- C: DuPont ---------------------------------------------------------------
    st.subheader("C · DuPont Decomposition (ROE drivers)")
    df = hist_df(bundle, ["net_income", "revenue", "total_assets", "equity"])
    if df is not None:
        d = df.dropna()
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
            st.caption("ROE = net profit margin × asset turnover × equity "
                       "multiplier. The dotted factor lines show whether ROE "
                       "is being driven by profitability, asset efficiency, "
                       "or leverage. (Multiplicative factors are shown as "
                       "lines rather than a stacked area because they do not "
                       "sum additively.)")
        else:
            st.info("Insufficient balance-sheet history for DuPont.")
    else:
        st.info("Balance-sheet history unavailable for DuPont.")

    # ---- D: FCF conversion ---------------------------------------------------------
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

    # ---- E: revenue & earnings trend ---------------------------------------------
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

    # ---- F: balance sheet health ---------------------------------------------------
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


def render_reverse_dcf(ticker, bundle, res, price, shares, net_debt, fcf0,
                       eps, ebitda, wacc, tgr, years, exit_multiple,
                       proxy_used, scenarios):
    ev = res["ev"]
    point, stats, weights = res["point"], res["stats"], res["weights"]

    coe_pe = min(1.0 / max(wacc - tgr, 1e-9), TERMINAL_PE_CAP)
    bullets = {
        "fcf": [f"Base: LTM FCF {money_m(fcf0)}"
                + (" (NOPAT proxy)" if proxy_used else "")
                if fcf0 else "Base: FCF unavailable",
                f"Discount rate: WACC {pct(wacc, 2)}",
                f"Terminal: Gordon Growth at {pct(tgr)} vs {money_b(ev)} EV"],
        "eps": [f"Base: LTM diluted EPS ${eps:,.2f}" if eps is not None
                else "Base: EPS unavailable",
                f"Discount rate: cost of equity {pct(wacc, 2)} (WACC proxy)",
                f"Terminal: P/E 1/(CoE − TGR) = {coe_pe:.1f}x (capped 35x)"],
        "ebitda": [f"Base: LTM EBITDA {money_m(ebitda)}"
                   if ebitda is not None else "Base: EBITDA unavailable",
                   "Discount rate: none (direct CAGR formula)",
                   f"Terminal: year-{years} EBITDA must reach EV ÷ "
                   f"{exit_multiple:.1f}x = {money_m(ev / exit_multiple)}"],
    }
    for col, key in zip(st.columns(3), METHOD_NAMES):
        with col:
            st.subheader(METHOD_NAMES[key])
            g = point[key]
            if g is None:
                st.metric("Implied annual growth", "Model bounds exceeded",
                          help=BOUNDS_TOOLTIP)
            else:
                st.metric("Implied annual growth", pct(g),
                          help=f"Growth rate sustained for {years} years "
                               "that exactly reproduces today's valuation.")
            st.caption(f"Consensus weight: {weights[key] * 100:.0f}%")
            st.markdown("\n".join(f"- {b}" for b in bullets[key]))

    st.info(f"**Weighted consensus implied growth: {pct(res['consensus'])}** "
            f"— weights {weights['fcf']:.0%} FCF / {weights['eps']:.0%} "
            f"earnings / {weights['ebitda']:.0%} EBITDA "
            f"({res['weight_reason']}; OCF/NI = "
            + (f"{res['ocf_ni']:.2f}" if res["ocf_ni"] is not None else "N/A")
            + ").")

    # ---- bar chart vs 1Y/3Y/5Y history --------------------------------------
    avail = {k: v for k, v in point.items() if v is not None}
    if avail:
        fig = go.Figure(go.Bar(
            y=[METHOD_NAMES[k] for k in avail],
            x=[v * 100 for v in avail.values()], orientation="h",
            marker_color=[METHOD_COLORS[k] for k in avail],
            text=[pct(v) for v in avail.values()], textposition="outside"))
        fcf_hist = bundle["hist"].get("fcf", [])
        refs = [("1Y", series_cagr(fcf_hist, 1), "#666", "dash"),
                ("3Y", series_cagr(fcf_hist, 3), "#666", "dot"),
                ("5Y", series_cagr(fcf_hist, 5), "#666", "dashdot")]
        for label, v, color, dash in refs:
            if v is not None:
                fig.add_vline(x=v * 100, line_dash=dash, line_color=color,
                              annotation_text=f"{label} hist FCF CAGR",
                              annotation_position="top")
        fig.update_layout(template="plotly_white", height=320,
                          xaxis_title="Implied growth rate (% per year)",
                          margin=dict(l=10, r=40, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    st.divider()

    # ---- implied ROIC check ----------------------------------------------------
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

    # ---- Bear / Base / Bull scenario cards --------------------------------------
    st.subheader("Bear / Base / Bull Scenarios")
    for col, (name, g_s, w_s) in zip(st.columns(3), scenarios):
        with col:
            value = forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt,
                                      shares)
            if not math.isfinite(value) or value <= 0:
                st.info(f"**{name}** — not computable (check that WACC "
                        f"{pct(w_s, 2)} exceeds TGR {pct(tgr)} and FCF is "
                        "positive).")
                continue
            upside = value / price - 1
            body = (f"**{name}**\n\n"
                    f"FCF growth {pct(g_s)} · WACC {pct(w_s, 2)}\n\n"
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

    # ---- signals (retained from v1) ----------------------------------------------
    st.subheader("Signal vs History")
    span = bundle["hist_span_years"]
    span_label = f"{span}-year" if span else "5-year"
    baselines = {
        "fcf": (bundle["hist_fcf_cagr"], f"historical {span_label} FCF CAGR"),
        "eps": ((bundle["hist_eps_cagr"], f"historical {span_label} earnings "
                 "CAGR") if bundle["hist_eps_cagr"] is not None else
                (bundle["hist_rev_cagr"], f"historical {span_label} revenue "
                 "CAGR (proxy)")),
        "ebitda": ((bundle["hist_ebitda_cagr"], f"historical {span_label} "
                    "EBITDA CAGR") if bundle["hist_ebitda_cagr"] is not None
                   else (bundle["hist_rev_cagr"], f"historical {span_label} "
                         "revenue CAGR (proxy)")),
    }
    signals = {}
    for col, key in zip(st.columns(3), METHOD_NAMES):
        s = stats[key]
        implied = s["p50"] if s else point[key]
        hist, hist_label = baselines[key]
        sig = classify_signal(implied, hist)
        signals[key] = sig
        with col:
            st.markdown(f"**{METHOD_NAMES[key]}**")
            body = f"Implied {pct(implied)} vs {hist_label} {pct(hist)}"
            if sig == "PRICED FOR OUTPERFORMANCE":
                st.error(f"**PRICED FOR OUTPERFORMANCE**\n\n{body} — the "
                         "market demands more than history suggests.")
            elif sig == "FAIRLY ANCHORED":
                st.warning(f"**FAIRLY ANCHORED**\n\n{body} — expectations "
                           "are within ±3pp of the historical run-rate.")
            elif sig == "PRICED FOR DECLINE":
                st.success(f"**PRICED FOR DECLINE**\n\n{body} — the bar is "
                           "set below what the company has delivered.")
            elif sig == "NO BASELINE":
                st.info(f"**NO BASELINE**\n\nImplied {pct(implied)}, but no "
                        "historical CAGR could be fetched to compare against.")
            else:
                st.info("**NO SIGNAL**\n\nThis method did not produce an "
                        "implied growth rate.")

    real = [s for s in signals.values()
            if s in ("PRICED FOR OUTPERFORMANCE", "FAIRLY ANCHORED",
                     "PRICED FOR DECLINE")]
    if real:
        counts = {s: real.count(s) for s in set(real)}
        verdict = max(counts, key=counts.get)
        meaning = {
            "PRICED FOR OUTPERFORMANCE":
                "the market is paying for growth meaningfully above what "
                f"{ticker} has delivered historically — the burden of proof "
                "is on the bulls.",
            "FAIRLY ANCHORED":
                "expectations embedded in the price are roughly in line with "
                f"{ticker}'s demonstrated history — the valuation is anchored "
                "to the past, for better or worse.",
            "PRICED FOR DECLINE":
                "the market is pricing in growth well below the historical "
                f"run-rate — {ticker} only has to avoid deterioration for "
                "today's price to look cheap.",
        }[verdict]
        st.info(f"**Overall: {counts[verdict]} of {len(real)} usable "
                f"method(s) say {verdict}** — {meaning}")
    else:
        st.info("**Overall:** insufficient data to render a verdict.")


def render_monte_carlo(bundle, res, n_sims):
    stats = res["stats"]
    st.caption(f"{n_sims:,} trials per method, fully vectorized NumPy — "
               f"computed in {res['mc_seconds']:.2f}s. Sampled per trial: "
               "WACC ~ N(base, 1.0%) · TGR ~ U(1.5%, 3.5%) · FCF ~ N(base, "
               "10%) · EPS ~ N(base, 8%) · exit multiple ~ Triangular(m−3, "
               "m, m+4)")

    # ---- headline: probability current price is justified -----------------------
    if res["prob_justified"] is not None:
        st.metric("Probability current price is justified",
                  pct(res["prob_justified"], 0),
                  help="Share of Monte Carlo trials in which a DCF run at "
                       "the company's HISTORICAL FCF CAGR — under that "
                       "trial's sampled WACC, terminal growth, and base FCF "
                       "— produces an intrinsic value at or above today's "
                       "price. High = history repeating is enough to "
                       "justify the price; low = the price needs growth "
                       "above the historical run-rate.")
    else:
        st.info("Probability-of-justified-price unavailable (needs a "
                "historical FCF CAGR and a positive FCF base).")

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
                          annotation_text="Historical CAGR")
        if res["consensus"] is not None:
            fig.add_vline(x=res["consensus"] * 100, line_dash="dot",
                          line_color="#d62728",
                          annotation_text="Weighted consensus")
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
    nonconv = [f"{METHOD_NAMES[k]}: {s['total'] - s['converged']:,} trials "
               "outside model bounds"
               for k, s in stats.items()
               if s is not None and s["converged"] < s["total"]]
    if nonconv:
        st.caption("Excluded from statistics — " + " · ".join(nonconv))


def render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt, shares,
                       scenarios, proxy_used, eps):
    st.subheader("Sensitivity Heatmaps")
    tab1, tab2 = st.tabs(["Implied FCF Growth vs WACC / TGR",
                          "Implied Stock Price vs Growth / WACC"])
    with tab1:
        st.caption("Implied FCF CAGR (Method 1) that reprices today's "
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
                                    "WACC", "FCF growth",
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
        "Scenario", "FCF growth", "WACC", "Intrinsic value",
        "Upside / downside", "Verdict (±15% band)"]).set_index("Scenario"),
        width="stretch")

    st.divider()
    st.subheader("Forward FCF Paths — Bear / Base / Bull")
    if fcf0 and fcf0 > 0:
        yrs = list(range(1, years + 1))
        paths = {name: [fcf0 * (1 + g_s) ** t / 1e6 for t in yrs]
                 for name, g_s, _ in scenarios}
        names = [s[0] for s in scenarios]
        fig = base_fig(400)
        # shaded band between the extreme scenarios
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
                      annotation_text="LTM FCF")
        fig.update_layout(xaxis_title="Year", yaxis_title="Projected FCF ($M)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("FCF paths unavailable — no positive FCF base.")

    st.divider()
    st.subheader("Forward Projection at the Weighted Consensus Growth Rate")
    if res["proj"] is None:
        st.info("No forward projection available — no usable consensus "
                "growth rate or FCF base.")
        return
    st.markdown(f"Consensus implied growth: **{pct(res['consensus'])}** · "
                f"FCF discounted at WACC **{pct(wacc, 2)}**"
                + (" · FCF base is the NOPAT proxy" if proxy_used else ""))
    proj = res["proj"]
    disp = pd.DataFrame({
        "Year": proj["Year"],
        "Projected FCF": proj["fcf"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Projected EPS": proj["eps"].map(
            lambda v: f"${v:,.2f}" if math.isfinite(v) else "N/A"),
        "PV of FCF": proj["pv"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Cumulative PV": proj["cum_pv"].map(lambda v: f"${v / 1e6:,.0f}M"),
        "Projected Revenue": proj["revenue"].map(
            lambda v: f"${v / 1e6:,.0f}M" if math.isfinite(v) else "N/A"),
    }).set_index("Year")
    st.dataframe(disp, width="stretch")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=proj["Year"], y=proj["fcf"] / 1e6,
                             name="Projected FCF ($M)", mode="lines+markers",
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
    fig.update_yaxes(title_text="FCF / Cumulative PV ($M)", secondary_y=False)
    fig.update_yaxes(title_text="Revenue ($M)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")


def render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0, eps,
                   wacc, tgr, years):
    ev = res["ev"]

    # ---- Reverse P/E -----------------------------------------------------------
    st.subheader("Reverse P/E Calculator")
    c1, c2, c3 = st.columns(3)
    current_pe = price / eps if eps and eps > 0 else None
    target_pe = c1.number_input(
        "Target P/E (x)", min_value=1.0, max_value=200.0,
        value=round(current_pe, 1) if current_pe else 20.0, step=0.5,
        key=f"{ticker}_target_pe")
    term_pe = c2.number_input(
        "Terminal P/E at exit (x)", min_value=1.0, max_value=60.0,
        value=min(round(current_pe, 1), 35.0) if current_pe else 15.0,
        step=0.5, key=f"{ticker}_term_pe")
    g_pe = solve_growth_for_target_pe(target_pe, wacc, term_pe, years)
    with c3:
        if g_pe is None:
            st.metric("Required EPS growth", "Model bounds exceeded",
                      help=BOUNDS_TOOLTIP)
        else:
            st.metric("Required EPS growth", pct(g_pe),
                      help=f"EPS growth sustained for {years} years that "
                           f"makes a {target_pe:.1f}x P/E fair value at a "
                           f"{pct(wacc, 2)} cost of equity, exiting at "
                           f"{term_pe:.1f}x.")
    hist_eps = bundle["hist_eps_cagr"]
    if g_pe is not None and hist_eps is not None:
        st.caption(f"Context: justifying {target_pe:.1f}x requires "
                   f"{pct(g_pe)} EPS growth vs the historical earnings CAGR "
                   f"of {pct(hist_eps)} — "
                   + ("an acceleration." if g_pe > hist_eps else
                      "below what the company has already delivered."))

    st.divider()

    # ---- What-if price target ------------------------------------------------------
    st.subheader("What-If Price Target")
    c1, c2 = st.columns(2)
    g_wi = c1.number_input("Your FCF growth assumption (%)", min_value=-30.0,
                           max_value=60.0, value=8.0, step=0.5,
                           key=f"{ticker}_wi_g") / 100.0
    w_wi = c2.number_input("Your WACC (%)", min_value=1.0, max_value=30.0,
                           value=round(wacc * 100, 2), step=0.25,
                           key=f"{ticker}_wi_w") / 100.0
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
                  help="Needs positive FCF and WACC above the terminal "
                       "growth rate.")
    if math.isfinite(entry_15) and entry_15 > 0:
        m3.metric("Entry price for a 15% IRR", f"${entry_15:,.2f}",
                  help="The DCF value with cash flows discounted at 15% — "
                       "buying at or below this price earns a 15% annual "
                       "return if your growth assumption plays out.")

    st.divider()

    # ---- IRR calculator ---------------------------------------------------------
    st.subheader("IRR Calculator")
    irr = st.number_input("Target IRR (%)", min_value=2.0, max_value=40.0,
                          value=15.0, step=0.5,
                          key=f"{ticker}_irr") / 100.0
    g_irr = solve_implied_fcf_growth(ev, fcf0, irr, tgr, years) \
        if irr - tgr >= MIN_SPREAD else None
    c1, c2, c3 = st.columns(3)
    if g_irr is None:
        c1.metric("Required FCF growth", "Model bounds exceeded",
                  help=BOUNDS_TOOLTIP + " Also requires the target IRR to "
                       "exceed the terminal growth rate.")
    else:
        c1.metric("Required FCF growth", pct(g_irr),
                  help=f"FCF growth needed for a buyer at today's price to "
                       f"earn {pct(irr, 0)} per year over {years} years.")
    c2.metric("Historical FCF CAGR", pct(bundle["hist_fcf_cagr"]))
    c3.metric("Market-implied growth (at WACC)", pct(res["point"]["fcf"]))
    if g_irr is not None and bundle["hist_fcf_cagr"] is not None:
        st.caption("If the required growth is far above the historical "
                   "CAGR, today's price makes that IRR unlikely without a "
                   "fundamental acceleration.")

    st.divider()

    # ---- Earnings quality flags ---------------------------------------------------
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
    ticker_in = st.sidebar.text_input("Stock ticker",
                                      placeholder="e.g. NKE, AAPL, TSLA")
    if st.sidebar.button("▶  Run Analysis", type="primary", width="stretch"):
        if ticker_in.strip():
            st.session_state["ticker"] = ticker_in.strip().upper()
        else:
            st.sidebar.warning("Enter a ticker first.")

    ticker = st.session_state.get("ticker")
    if not ticker:
        st.title("Reverse DCF — what growth is the market pricing in?")
        st.markdown(
            "Instead of guessing what a stock is *worth*, this tool back-"
            "solves the **growth rate already embedded in today's price** "
            "using three independent reverse-DCF methods, stress-tests the "
            "answer with a Monte Carlo simulation, and surrounds it with "
            "full historical context: multi-period CAGRs, margins, DuPont, "
            "FCF quality, buybacks, scenarios, and an analyst toolkit.\n\n"
            "**Enter a ticker in the sidebar and click Run Analysis.** All "
            "data is fetched free from Yahoo Finance — no API keys, no "
            "logins.")
        st.stop()

    with st.spinner("Fetching data and running analysis..."):
        bundle = fetch_bundle(ticker)
    if not bundle["ok"]:
        st.error(f"Could not fetch data for ticker {ticker}. "
                 "Please check the ticker and try again.")
        st.stop()

    # -- overrides ---------------------------------------------------------------
    with st.sidebar.expander("Override Fetched Data"):
        st.caption("Pre-filled from Yahoo Finance. Edit any value to "
                   "override it.")
        price = override_input("Stock price ($/share)", bundle["price"], 1.0,
                               f"{ticker}_price")
        shares = override_input("Shares outstanding (millions)",
                                bundle["shares"], 1e6, f"{ticker}_shares")
        fcf_in = override_input("LTM free cash flow ($ millions)",
                                bundle["fcf"], 1e6, f"{ticker}_fcf")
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
    capm_raw = rf_used + beta * ERP
    capm = min(max(capm_raw, WACC_FLOOR), WACC_CAP)
    capm_default = round(capm * 100, 2)
    wacc_pct = st.sidebar.number_input(
        "WACC (%)", min_value=0.1, max_value=50.0, value=capm_default,
        step=0.25, key=f"{ticker}_wacc")
    wacc = wacc_pct / 100.0
    rf_note = f"{rf_used * 100:.2f}% 10Y" + ("" if rf is not None
                                             else " (fallback — ^TNX failed)")
    beta_note = f"{beta:.2f}" + ("" if bundle["beta"] is not None
                                 else " (assumed)")
    st.sidebar.caption(f"CAPM build-up: risk-free {rf_note} + beta "
                       f"{beta_note} × 5.5% ERP = {capm_raw * 100:.2f}%, "
                       f"bounded to [6%, 18%]."
                       + (" **:orange[Manual Override active.]**"
                          if abs(wacc_pct - capm_default) > 1e-9 else ""))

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
    missing_core = [n for n, v in
                    [("stock price", price), ("shares outstanding", shares),
                     ("net debt", net_debt)] if v is None]
    if missing_core:
        st.error("Cannot run the analysis without: " + ", ".join(missing_core)
                 + ". Please fill these in under **Override Fetched Data** "
                 "in the sidebar.")
        st.stop()
    if wacc - tgr < MIN_SPREAD:
        st.error(f"WACC ({pct(wacc)}) must exceed the terminal growth rate "
                 f"({pct(tgr)}) for the Gordon Growth terminal value to be "
                 "defined. Raise WACC or lower the terminal growth rate.")
        st.stop()

    # -- negative-FCF proxy substitution ----------------------------------------
    fcf0, proxy_used, proxy_note = fcf_in, False, ""
    if fcf_in is not None and fcf_in <= 0:
        if bundle["ebit"] is not None and bundle["tax_rate"] is not None:
            fcf0 = bundle["ebit"] * (1.0 - bundle["tax_rate"])
            proxy_used = True
            proxy_note = (
                f"LTM free cash flow is negative (${fcf_in / 1e6:,.0f}M). "
                f"Substituting the NOPAT proxy EBIT × (1 − tax rate) = "
                f"${bundle['ebit'] / 1e6:,.0f}M × "
                f"{1 - bundle['tax_rate']:.2f} = ${fcf0 / 1e6:,.0f}M for all "
                "FCF-based calculations.")
        else:
            fcf0 = None
            proxy_note = ("LTM free cash flow is negative and the EBIT × "
                          "(1 − tax rate) proxy could not be built (EBIT or "
                          "tax rate missing). FCF-based methods are "
                          "unavailable.")

    hist_g = bundle["hist_fcf_cagr"] if bundle["hist_fcf_cagr"] is not None \
        else bundle["hist_rev_cagr"]
    with st.spinner("Fetching data and running analysis..."):
        res = run_analysis(price, shares, net_debt, fcf0, eps, ebitda,
                           bundle["revenue"], bundle["ocf"],
                           bundle["net_income"], fcf_in, wacc, tgr, years,
                           exit_multiple, n_sims, hist_g)
    ev = res["ev"]
    mcap = price * shares

    # -- scenario inputs (defaults depend on the consensus, so rendered last) --
    base_g_default = round((res["consensus"] or 0.06) * 100, 1)
    with st.sidebar.expander("Scenarios (Bear / Base / Bull)", expanded=False):
        cols = st.columns(3)
        defaults = [("Bear", 3.0, round(wacc * 100 + 2.0, 2)),
                    ("Base", base_g_default, round(wacc * 100, 2)),
                    ("Bull", base_g_default + 5.0,
                     round(max(wacc * 100 - 1.5, tgr * 100 + 0.6), 2))]
        scenarios = []
        for col, (name, g_d, w_d) in zip(cols, defaults):
            with col:
                st.markdown(f"**{name}**")
                g_s = st.number_input("g %", value=g_d, step=0.5,
                                      min_value=-30.0, max_value=60.0,
                                      key=f"{ticker}_{name}_g") / 100.0
                w_s = st.number_input("WACC %", value=w_d, step=0.25,
                                      min_value=1.0, max_value=30.0,
                                      key=f"{ticker}_{name}_w") / 100.0
                scenarios.append((name, g_s, w_s))

    # ====================== company header band ======================
    sector = f" · {bundle['sector']}" if bundle["sector"] else ""
    ltm_label = bundle["ltm_period"] or "n/a"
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
        <div style="opacity:.85;">LTM data through&nbsp;<b>{ltm_label}</b></div>
        </div>""", unsafe_allow_html=True)

    if proxy_note:
        st.warning(proxy_note)

    # ====================== six tabs ======================
    tabs = st.tabs(["📋 Company Snapshot", "📜 Historical Deep Dive",
                    "🔁 Reverse DCF Results", "🎲 Monte Carlo Simulation",
                    "🌡️ Sensitivity & Scenarios", "🧰 Analyst Toolkit"])
    with tabs[0]:
        render_snapshot(ticker, bundle, price, shares, fcf_in, eps, ebitda,
                        net_debt, ev)
    with tabs[1]:
        render_history(bundle)
    with tabs[2]:
        render_reverse_dcf(ticker, bundle, res, price, shares, net_debt,
                           fcf0, eps, ebitda, wacc, tgr, years,
                           exit_multiple, proxy_used, scenarios)
    with tabs[3]:
        render_monte_carlo(bundle, res, n_sims)
    with tabs[4]:
        render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt,
                           shares, scenarios, proxy_used, eps)
    with tabs[5]:
        render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0,
                       eps, wacc, tgr, years)

    st.caption("Data: Yahoo Finance via yfinance (cached for 1 hour). This "
               "tool frames market expectations; it is not investment advice.")


if __name__ == "__main__":
    main()
