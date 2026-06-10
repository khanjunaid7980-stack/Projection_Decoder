"""
Reverse DCF — Streamlit web application.

Back-solves the growth expectations embedded in a stock's current price
using three reverse-DCF methods (FCF vs enterprise value, EPS vs share
price, EV/EBITDA exit multiple), stress-tests them with a Monte Carlo
simulation, and renders sensitivity tables, a forward projection, and a
judgment signal.

Free to run: all data comes from Yahoo Finance via yfinance. No API keys,
no logins, no paid services. Deployable as-is on Streamlit Community Cloud.
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from scipy.stats import triang

# ---------------------------------------------------------------------------
# Model constants (identical to the original terminal version)
# ---------------------------------------------------------------------------
G_LO, G_HI = -0.50, 1.50          # bisection search range for implied growth
BISECT_ITERS = 300
MIN_SPREAD = 0.0025               # minimum WACC - TGR spread for Gordon TV
TERMINAL_PE_CAP = 35.0
WACC_FLOOR, WACC_CAP = 0.06, 0.18
ERP = 0.055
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
# Valuation engine (ported unchanged from the terminal script)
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


def implied_ebitda_cagr(ev, exit_multiple, ebitda0, years):
    if ev is None or ebitda0 is None or ebitda0 <= 0 or exit_multiple <= 0:
        return None
    ratio = (ev / exit_multiple) / ebitda0
    if ratio <= 0:
        return None
    return ratio ** (1.0 / years) - 1.0


def _vector_bisect(f, n, valid):
    """Vectorized bisection over n Monte Carlo trials."""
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


def run_monte_carlo(ev, price, fcf0, eps0, ebitda0, wacc, exit_multiple,
                    years, n, rng):
    """Sample parameter distributions; reverse-solve all 3 methods per trial."""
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

    spread_ok = (wacc_s - tgr_s) >= MIN_SPREAD

    valid1 = spread_ok & np.isfinite(fcf_s) & (fcf_s > 0)
    g1 = _vector_bisect(
        lambda g: pv_fcf_total(fcf_s, g, wacc_s, tgr_s, years) - ev, n, valid1)

    valid2 = np.isfinite(eps_s) & (eps_s > 0)
    g2 = _vector_bisect(
        lambda g: pv_eps_total(eps_s, g, wacc_s, tgr_s, years) - price,
        n, valid2)

    if ebitda0 is not None and ebitda0 > 0:
        with np.errstate(all="ignore"):
            ratio = ev / (mult_s * ebitda0)
            g3 = np.where(ratio > 0, ratio ** (1.0 / years) - 1.0, np.nan)
    else:
        g3 = np.full(n, np.nan)

    return {"fcf": g1, "eps": g2, "ebitda": g3}


def mc_stats(arr):
    """Percentiles, mean/std, growth buckets, convergence for one method."""
    ok = arr[np.isfinite(arr)]
    if ok.size == 0:
        return None
    pct = np.percentile(ok, [10, 25, 50, 75, 90])
    return {
        "p10": pct[0], "p25": pct[1], "p50": pct[2], "p75": pct[3],
        "p90": pct[4], "mean": float(ok.mean()), "std": float(ok.std()),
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


def _row_series(df, labels):
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            row = df.loc[label].dropna()
            if len(row) >= 2:
                return [(idx, float(v)) for idx, v in row.items()]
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


def _cagr_from_series(series):
    if not series or len(series) < 2:
        return None, None
    newest_date, newest = series[0]
    oldest_date, oldest = series[-1]
    try:
        span = round((newest_date - oldest_date).days / 365.25)
    except (TypeError, AttributeError):
        span = len(series) - 1
    span = max(int(span), 1)
    if oldest <= 0 or newest <= 0:
        return None, span
    return (newest / oldest) ** (1.0 / span) - 1.0, span


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bundle(ticker: str) -> dict:
    """Fetch everything from yfinance. Missing fields are None, never zero."""
    out = {k: None for k in
           ("name", "price", "shares", "total_debt", "cash", "net_debt",
            "revenue", "ebitda", "ebit", "net_income", "ocf", "capex", "fcf",
            "eps", "beta", "tax_rate", "hist_rev_cagr", "hist_fcf_cagr",
            "hist_eps_cagr", "hist_ebitda_cagr", "hist_span_years",
            "ltm_period")}
    out["ok"] = False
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

        tax = _ltm_sum(q_is, ["Tax Provision"])
        pretax = _ltm_sum(q_is, ["Pretax Income"])
        if tax is None or pretax is None or pretax == 0:
            tax = _row_value(a_is, ["Tax Provision"])
            pretax = _row_value(a_is, ["Pretax Income"])
        if tax is not None and pretax not in (None, 0) and pretax > 0:
            out["tax_rate"] = min(max(tax / pretax, 0.0), 0.50)

        for df in (q_is, q_cf, a_is):
            if df is not None and not getattr(df, "empty", True) \
                    and len(df.columns):
                try:
                    out["ltm_period"] = str(pd.Timestamp(df.columns[0]).date())
                    break
                except Exception:                      # noqa: BLE001
                    continue

        out["hist_rev_cagr"], span = _cagr_from_series(
            _row_series(a_is, ["Total Revenue"]))
        out["hist_span_years"] = span
        fcf_series = None
        if a_cf is not None and not getattr(a_cf, "empty", True):
            ocf_s = _row_series(
                a_cf, ["Operating Cash Flow",
                       "Cash Flow From Continuing Operating Activities"])
            cap_s = _row_series(a_cf, ["Capital Expenditure"])
            if ocf_s and cap_s:
                cap_map = dict(cap_s)
                fcf_series = [(dt, v - abs(cap_map[dt]))
                              for dt, v in ocf_s if dt in cap_map]
        out["hist_fcf_cagr"], fspan = _cagr_from_series(fcf_series)
        out["hist_span_years"] = out["hist_span_years"] or fspan
        out["hist_eps_cagr"], _ = _cagr_from_series(
            _row_series(a_is, ["Net Income", "Net Income Common Stockholders"]))
        out["hist_ebitda_cagr"], _ = _cagr_from_series(
            _row_series(a_is, ["EBITDA", "Normalized EBITDA"]))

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
                 wacc, tgr, years, exit_multiple, n_sims):
    ev = price * shares + net_debt

    point = {
        "fcf": solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years),
        "eps": solve_implied_eps_growth(price, eps0, wacc, tgr, years),
        "ebitda": implied_ebitda_cagr(ev, exit_multiple, ebitda0, years),
    }

    rng = np.random.default_rng(MC_SEED)
    mc = run_monte_carlo(ev, price, fcf0, eps0, ebitda0, wacc, exit_multiple,
                         years, n_sims, rng)
    stats = {k: mc_stats(v) for k, v in mc.items()}

    medians = [s["p50"] for s in stats.values() if s is not None]
    consensus = float(np.median(medians)) if medians else None

    # Sensitivity 1: implied FCF growth across WACC (rows) x TGR (cols)
    wacc_rows = [wacc - 0.02 + 0.005 * i for i in range(9)]
    tgr_cols = [0.015 + 0.005 * i for i in range(5)]

    def t1_cell(w, t):
        g = solve_implied_fcf_growth(ev, fcf0, w, t, years) if w > 0 else None
        return g * 100 if g is not None else np.nan

    t1 = pd.DataFrame(
        [[t1_cell(w, t) for t in tgr_cols] for w in wacc_rows],
        index=[f"WACC {w * 100:.1f}%" for w in wacc_rows],
        columns=[f"TGR {t * 100:.1f}%" for t in tgr_cols])

    # Sensitivity 2: DCF share price across FCF growth (rows) x WACC (cols)
    g_rows = [0.03 + 0.01 * i for i in range(18)]
    wacc_cols = [wacc - 0.02 + 0.01 * i for i in range(5)]
    t2 = pd.DataFrame(
        [[forward_dcf_price(fcf0, g, w, tgr, years, net_debt, shares)
          for w in wacc_cols] for g in g_rows],
        index=[f"g = {g * 100:.0f}%" for g in g_rows],
        columns=[f"WACC {w * 100:.1f}%" for w in wacc_cols])

    # Forward projection at the consensus implied growth rate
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
            "consensus": consensus, "t1": t1, "t2": t2, "proj": proj}


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def pct(x, dec=1):
    return "N/A" if x is None or (isinstance(x, float) and not
                                  math.isfinite(x)) else f"{x * 100:.{dec}f}%"


def override_input(label, fetched, scale, key, fmt="%.2f"):
    """Sidebar number input pre-filled from yfinance; red label when missing."""
    if fetched is None:
        v = st.number_input(f":red[{label} — Not found, please enter manually]",
                            value=None, format=fmt, key=key)
    else:
        v = st.number_input(label, value=float(fetched) / scale, format=fmt,
                            key=key)
    return None if v is None else float(v) * scale


def diverging_styler(df, center, favorable_low, fmt):
    """Pandas Styler with a green/white/red scale centered on the base case."""
    vals = df.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    span = 1.0
    if finite.size and center is not None and math.isfinite(center):
        span = max(abs(float(np.nanmax(finite)) - center),
                   abs(center - float(np.nanmin(finite)))) or 1.0

    def css(v):
        if pd.isna(v):
            return "background-color:#f2f2f2;color:#999;"
        t = (float(v) - center) / span if center is not None else 0.0
        t = max(-1.0, min(1.0, t))
        if not favorable_low:
            t = -t
        # t > 0 -> red (unfavorable), t < 0 -> green (favorable)
        target = (217, 83, 79) if t >= 0 else (92, 184, 92)
        w = abs(t)
        r, g, b = (int(255 + (target[i] - 255) * w) for i in range(3))
        return f"background-color:rgb({r},{g},{b});color:#1a1a1a;"

    colors = df.map(css) if hasattr(df, "map") else df.applymap(css)
    return df.style.apply(lambda _: colors, axis=None).format(fmt, na_rep="N/A")


def money_b(x):
    return "N/A" if x is None else f"${x / 1e9:,.1f}B"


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
            "using three independent reverse-DCF methods, then stress-tests "
            "the answer with a Monte Carlo simulation.\n\n"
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

    # -- overrides -------------------------------------------------------------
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

    # -- model parameters ----------------------------------------------------
    st.sidebar.subheader("Model Parameters")
    years = st.sidebar.slider("Forecast period (years)", 5, 15, 10)

    rf = fetch_risk_free()
    rf_used = rf if rf is not None else 0.04
    beta = bundle["beta"] if bundle["beta"] is not None else 1.0
    capm_raw = rf_used + beta * ERP
    capm = min(max(capm_raw, WACC_FLOOR), WACC_CAP)
    wacc_pct = st.sidebar.number_input(
        "WACC (%)", min_value=0.1, max_value=50.0,
        value=round(capm * 100, 2), step=0.25, key=f"{ticker}_wacc")
    wacc = wacc_pct / 100.0
    rf_note = f"{rf_used * 100:.2f}% 10Y" + ("" if rf is not None
                                             else " (fallback — ^TNX failed)")
    beta_note = f"{beta:.2f}" + ("" if bundle["beta"] is not None
                                 else " (assumed — not found)")
    st.sidebar.caption(f"CAPM build-up: risk-free {rf_note} + beta "
                       f"{beta_note} × 5.5% ERP = {capm_raw * 100:.2f}%, "
                       f"bounded to [6%, 18%]. Edit to override.")

    tgr = st.sidebar.slider("Terminal growth rate (%)", 1.0, 4.0, 2.5, 0.1,
                            format="%.1f%%") / 100.0
    exit_multiple = st.sidebar.slider("Terminal EV/EBITDA multiple (x)",
                                      6.0, 20.0, 12.0, 0.5, format="%.1fx")
    n_sims = st.sidebar.selectbox("Monte Carlo simulations",
                                  [1000, 2000, 5000], index=1)

    # -- validation -------------------------------------------------------------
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

    # -- negative-FCF proxy substitution -----------------------------------------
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

    with st.spinner("Fetching data and running analysis..."):
        res = run_analysis(price, shares, net_debt, fcf0, eps, ebitda,
                           bundle["revenue"], wacc, tgr, years, exit_multiple,
                           n_sims)
    ev = res["ev"]
    mcap = price * shares

    # ====================== SECTION 1: COMPANY HEADER ======================
    ltm_label = bundle["ltm_period"] or "n/a"
    st.markdown(
        f"""<div style="background:linear-gradient(90deg,#0e1726,#16263d);
        color:#fff;padding:18px 26px;border-radius:12px;display:flex;
        flex-wrap:wrap;gap:14px 40px;align-items:baseline;margin-bottom:6px;">
        <div><span style="font-size:1.45rem;font-weight:700;">{bundle['name']}
        </span>&nbsp;<span style="opacity:.65;font-size:1.05rem;">({ticker})
        </span></div>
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

    # ====================== SECTION 2: KEY METRICS ======================
    rev = bundle["revenue"]
    cards = [
        ("P/E", f"{price / eps:,.1f}x" if eps and eps > 0 else "N/A"),
        ("EV/EBITDA", f"{ev / ebitda:,.1f}x" if ebitda and ebitda > 0
         else "N/A"),
        ("EV/Sales", f"{ev / rev:,.1f}x" if rev and rev > 0 else "N/A"),
        ("P/FCF", f"{mcap / fcf_in:,.1f}x" if fcf_in and fcf_in > 0
         else "N/A"),
        ("LTM FCF", f"${fcf_in / 1e6:,.0f}M" if fcf_in is not None
         else "N/A"),
        ("LTM EPS", f"${eps:,.2f}" if eps is not None else "N/A"),
    ]
    for col, (label, value) in zip(st.columns(6), cards):
        col.metric(label, value)

    st.divider()

    # ====================== SECTION 3: REVERSE DCF RESULTS ======================
    st.header("Reverse DCF — implied growth at today's price")
    point = res["point"]
    coe_pe = min(1.0 / max(wacc - tgr, 1e-9), TERMINAL_PE_CAP)
    bullets = {
        "fcf": [f"Base: LTM FCF of ${fcf0 / 1e6:,.0f}M"
                + (" (NOPAT proxy)" if proxy_used else "")
                if fcf0 else "Base: FCF unavailable",
                f"Discount rate: WACC {pct(wacc, 2)}",
                f"Terminal: Gordon Growth at {pct(tgr)} vs "
                f"{money_b(ev)} EV"],
        "eps": [f"Base: LTM diluted EPS ${eps:,.2f}" if eps is not None
                else "Base: EPS unavailable",
                f"Discount rate: cost of equity {pct(wacc, 2)} (WACC proxy)",
                f"Terminal: P/E 1/(CoE − TGR) = {coe_pe:.1f}x (capped 35x) "
                f"vs ${price:,.2f} price"],
        "ebitda": [f"Base: LTM EBITDA ${ebitda / 1e6:,.0f}M"
                   if ebitda is not None else "Base: EBITDA unavailable",
                   "Discount rate: none (direct CAGR formula)",
                   f"Terminal: year-{years} EBITDA must reach EV ÷ "
                   f"{exit_multiple:.1f}x = "
                   + (f"${ev / exit_multiple / 1e6:,.0f}M"
                      if exit_multiple else "N/A")],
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
            st.markdown("\n".join(f"- {b}" for b in bullets[key]))

    avail = {k: v for k, v in point.items() if v is not None}
    if avail:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=[METHOD_NAMES[k] for k in avail],
            x=[v * 100 for v in avail.values()],
            orientation="h",
            marker_color=[METHOD_COLORS[k] for k in avail],
            text=[pct(v) for v in avail.values()], textposition="outside"))
        hist_cagr = bundle["hist_fcf_cagr"]
        if hist_cagr is not None:
            fig.add_vline(x=hist_cagr * 100, line_dash="dash",
                          line_color="#444",
                          annotation_text="Historical 5Y CAGR",
                          annotation_position="top")
        fig.update_layout(template="plotly_white", height=300,
                          xaxis_title="Implied growth rate (% per year)",
                          margin=dict(l=10, r=40, t=30, b=10))
        st.plotly_chart(fig, width="stretch")

    st.divider()

    # ====================== SECTION 4: MONTE CARLO ======================
    st.header(f"Monte Carlo simulation — {n_sims:,} trials")
    st.caption("Sampled per trial: WACC ~ N(base, 1.0%) · TGR ~ U(1.5%, 3.5%) "
               "· FCF ~ N(base, 10%) · EPS ~ N(base, 8%) · exit multiple ~ "
               "Triangular(m−3, m, m+4)")
    stats = res["stats"]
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
            rows.append([METHOD_NAMES[key]] + ["N/A"] * 11)
            continue
        b = s["buckets"]
        rows.append([METHOD_NAMES[key], pct(s["p10"]), pct(s["p25"]),
                     pct(s["p50"]), pct(s["p75"]), pct(s["p90"]),
                     pct(s["mean"]), pct(s["std"]), pct(b["aggressive"]),
                     pct(b["achievable"]), pct(b["modest"]), pct(b["decline"])])
    mc_df = pd.DataFrame(rows, columns=[
        "Method", "P10", "P25", "P50 (median)", "P75", "P90", "Mean",
        "Std Dev", "> 15% (aggressive)", "8–15% (achievable)",
        "0–8% (modest)", "< 0% (decline)"]).set_index("Method")
    st.dataframe(mc_df, width="stretch")
    nonconv = [f"{METHOD_NAMES[k]}: {s['total'] - s['converged']:,} of "
               f"{s['total']:,} trials outside model bounds"
               for k, s in stats.items()
               if s is not None and s["converged"] < s["total"]]
    if nonconv:
        st.caption("Excluded from statistics — " + " · ".join(nonconv))

    st.divider()

    # ====================== SECTION 5: SENSITIVITY TABLES ======================
    st.header("Sensitivity tables")
    tab1, tab2 = st.tabs(["Implied FCF Growth vs WACC / TGR",
                          "Implied Stock Price vs Growth / WACC"])
    with tab1:
        st.caption("Implied FCF CAGR (Method 1) that reprices today's "
                   "enterprise value. Green = the market needs less growth "
                   "(favorable); red = more. Centered on the base case.")
        center1 = point["fcf"] * 100 if point["fcf"] is not None else None
        st.dataframe(diverging_styler(res["t1"], center1, favorable_low=True,
                                      fmt="{:.1f}%"), width="stretch")
    with tab2:
        st.caption("Standard-DCF share price for each growth/WACC pair "
                   f"(TGR fixed at {pct(tgr)}). Green = above today's "
                   f"${price:,.2f} price (upside); red = below.")
        st.dataframe(diverging_styler(res["t2"], float(price),
                                      favorable_low=False, fmt="${:,.2f}"),
                     width="stretch")

    st.divider()

    # ====================== SECTION 6: FORWARD PROJECTION ======================
    st.header("Forward projection at the consensus implied growth rate")
    consensus = res["consensus"]
    if consensus is None or res["proj"] is None:
        st.info("No forward projection available — no method produced a "
                "usable implied growth rate (or the FCF base is unusable).")
    else:
        st.markdown(f"Consensus implied growth (median of the three method "
                    f"medians): **{pct(consensus)}** · FCF discounted at "
                    f"WACC **{pct(wacc, 2)}**"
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
        fig.update_layout(template="plotly_white", height=400,
                          xaxis_title="Year",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text="FCF / Cumulative PV ($M)",
                         secondary_y=False)
        fig.update_yaxes(title_text="Revenue ($M)", secondary_y=True)
        st.plotly_chart(fig, width="stretch")

    st.divider()

    # ====================== SECTION 7: SIGNAL / JUDGMENT ======================
    st.header("Signal")
    span = bundle["hist_span_years"]
    span_label = f"{span}-year" if span else "5-year"

    def median_of(key):
        s = stats[key]
        return s["p50"] if s else None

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
        implied = median_of(key) if key != "ebitda" else \
            (median_of("ebitda") or point["ebitda"])
        hist, hist_label = baselines[key]
        sig = classify_signal(implied, hist)
        signals[key] = sig
        with col:
            st.markdown(f"**{METHOD_NAMES[key]}**")
            body = (f"Implied {pct(implied)} vs {hist_label} {pct(hist)}")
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
        st.info("**Overall:** insufficient data to render a verdict — no "
                "method produced both an implied growth rate and a "
                "historical baseline.")

    st.caption("Data: Yahoo Finance via yfinance (cached for 1 hour). This "
               "tool frames market expectations; it is not investment advice.")


if __name__ == "__main__":
    main()
