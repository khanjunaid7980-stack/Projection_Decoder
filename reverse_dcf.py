#!/usr/bin/env python3
"""
Reverse DCF Terminal Application
================================

Back-solves the growth expectations embedded in a stock's current price
using three independent reverse-DCF methods, then stress-tests them with
a Monte Carlo simulation and sensitivity tables.

Free to run: all data comes from Yahoo Finance via the `yfinance` library.
No paid APIs, no logins, no files written to disk.

Usage:
    python3 reverse_dcf.py [TICKER]
"""

import importlib.util
import sys

# ---------------------------------------------------------------------------
# Dependency check (before any third-party import)
# ---------------------------------------------------------------------------
_REQUIRED = ("yfinance", "numpy", "scipy", "tabulate")
_missing = [m for m in _REQUIRED if importlib.util.find_spec(m) is None]
if _missing:
    print("=" * 64)
    print("Missing required packages: " + ", ".join(_missing))
    print()
    print("Install them (all free) with:")
    print("    pip install " + " ".join(_REQUIRED))
    print("=" * 64)
    sys.exit(1)

import math
import time
from dataclasses import dataclass, field

import numpy as np
import yfinance as yf
from scipy.stats import triang
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Solver / model constants
# ---------------------------------------------------------------------------
G_LO, G_HI = -0.50, 1.50          # bisection search range for implied growth
BISECT_ITERS = 300                # fixed iteration count (spec minimum)
MIN_SPREAD = 0.0025               # minimum WACC - TGR spread for Gordon TV
TERMINAL_PE_CAP = 35.0
WACC_FLOOR, WACC_CAP = 0.06, 0.18

NO_CONVERGENCE_MSG = ("No convergence: market may be pricing in growth "
                      "beyond model bounds")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_pct(x, decimals=1):
    """Format a decimal fraction as 'X.X%'."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x * 100:.{decimals}f}%"


def fmt_money(x):
    """Format a dollar amount with two decimals."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.2f}"


def fmt_big(x):
    """Format large dollar amounts in K / M / B / T with a label."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e12:
        return f"{sign}${a / 1e12:,.2f}T"
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.2f}M"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.2f}K"
    return f"{sign}${a:,.2f}"


def hr(char="=", width=72):
    print(char * width)


def section(title):
    print()
    hr()
    print(title)
    hr()


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------
def parse_money(text):
    """Parse '1.5B', '250M', '12,345.67', '3.2T', '500K' into float dollars."""
    s = text.strip().upper().replace(",", "").replace("$", "")
    if not s:
        raise ValueError("empty input")
    mult = 1.0
    if s[-1] in "TBMK":
        mult = {"T": 1e12, "B": 1e9, "M": 1e6, "K": 1e3}[s[-1]]
        s = s[:-1]
    return float(s) * mult


def ask_money(label, default=None):
    """Prompt for a dollar amount; accepts suffixes B/M/K. Loops until valid."""
    suffix = f" [{fmt_big(default)}]" if default is not None else ""
    while True:
        raw = input(f"  {label}{suffix} (e.g. 1.5B, 250M, 1234.56): ").strip()
        if not raw and default is not None:
            return float(default)
        try:
            return parse_money(raw)
        except ValueError:
            print("    Could not parse that amount. Try again (e.g. 51.5B).")


def ask_float(label, default=None, lo=None, hi=None, allow_skip=False):
    """Prompt for a plain float. Loops until valid."""
    suffix = f" [{default}]" if default is not None else ""
    if allow_skip:
        suffix += " (or 'skip')"
    while True:
        raw = input(f"  {label}{suffix}: ").strip()
        if not raw and default is not None:
            return float(default)
        if allow_skip and raw.lower() == "skip":
            return None
        try:
            v = float(raw.replace(",", "").replace("%", ""))
        except ValueError:
            print("    Please enter a number.")
            continue
        if lo is not None and v < lo:
            print(f"    Value must be >= {lo}.")
            continue
        if hi is not None and v > hi:
            print(f"    Value must be <= {hi}.")
            continue
        return v


def ask_pct(label, default=None, lo=None, hi=None, allow_skip=False):
    """Prompt for a percentage entered as e.g. '5.5'; returns decimal 0.055."""
    default_str = None if default is None else f"{default * 100:.2f}".rstrip("0").rstrip(".")
    v = ask_float(f"{label} (%)", default=default_str, lo=lo, hi=hi,
                  allow_skip=allow_skip)
    return None if v is None else float(v) / 100.0


def ask_int(label, default=None, lo=None, hi=None):
    while True:
        v = ask_float(label, default=default, lo=lo, hi=hi)
        if v == int(v):
            return int(v)
        print("    Please enter a whole number.")


def ask_optional_pct(label):
    """Blank means 'not provided' -> returns None. Otherwise decimal fraction."""
    while True:
        raw = input(f"  {label}: ").strip()
        if not raw:
            return None
        try:
            return float(raw.replace(",", "").replace("%", "")) / 100.0
        except ValueError:
            print("    Please enter a number (e.g. 8.5) or leave blank.")


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class CompanyData:
    ticker: str = ""
    name: str = ""
    currency: str = "USD"

    price: float = None
    shares: float = None
    total_debt: float = None
    cash: float = None

    revenue: float = None            # LTM
    ebitda: float = None             # LTM
    ebit: float = None               # LTM
    net_income: float = None         # LTM
    ocf: float = None                # LTM operating cash flow
    capex: float = None              # LTM capital expenditure (positive number)
    eps: float = None                # LTM diluted EPS

    beta: float = None
    tax_rate: float = None           # effective, decimal

    hist_rev_cagr: float = None      # decimal, may be None
    hist_fcf_cagr: float = None
    hist_eps_cagr: float = None      # net-income based proxy
    hist_ebitda_cagr: float = None
    hist_span_years: int = None      # actual span available from annual data

    sources: dict = field(default_factory=dict)   # field -> provenance string
    fcf_is_proxy: bool = False       # True when EBIT*(1-tax) replaced negative FCF

    # ---- derived quantities -------------------------------------------------
    @property
    def market_cap(self):
        if self.price is None or self.shares is None:
            return None
        return self.price * self.shares

    @property
    def net_debt(self):
        if self.total_debt is None or self.cash is None:
            return None
        return self.total_debt - self.cash

    @property
    def enterprise_value(self):
        if self.market_cap is None or self.net_debt is None:
            return None
        return self.market_cap + self.net_debt

    @property
    def fcf(self):
        if self.ocf is None or self.capex is None:
            return None
        return self.ocf - self.capex


# ---------------------------------------------------------------------------
# yfinance fetching
# ---------------------------------------------------------------------------
def _row_value(df, labels, col=0):
    """First non-NaN value from the first matching row label, or None."""
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            row = df.loc[label]
            try:
                vals = row.dropna()
            except AttributeError:
                return None
            if len(vals) > col:
                v = float(vals.iloc[col])
                if math.isfinite(v):
                    return v
    return None


def _row_series(df, labels):
    """Whole row (most-recent first) as a list of (date, value), or None."""
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            row = df.loc[label].dropna()
            if len(row) >= 2:
                return [(idx, float(v)) for idx, v in row.items()]
    return None


def _ltm_sum(qdf, labels):
    """Sum of the most recent 4 quarters for a row, or None if < 4 quarters."""
    if qdf is None or getattr(qdf, "empty", True):
        return None
    for label in labels:
        if label in qdf.index:
            row = qdf.loc[label].dropna()
            if len(row) >= 4:
                return float(row.iloc[:4].sum())
    return None


def _cagr_from_series(series):
    """CAGR between the oldest and newest points of a yfinance annual row.

    Series comes most-recent first. Returns (cagr, span_years) or (None, span).
    """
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


def fetch_company_data(ticker_symbol):
    """Pull everything we can from yfinance. Missing fields stay None."""
    d = CompanyData(ticker=ticker_symbol.upper())
    tk = yf.Ticker(d.ticker)

    print(f"\nFetching data for {d.ticker} from Yahoo Finance (free, no API key)...")

    def safe(fn, what):
        try:
            return fn()
        except Exception as exc:                       # noqa: BLE001
            print(f"  ! Could not fetch {what}: {type(exc).__name__}: {exc}")
            return None

    info = safe(lambda: tk.info, "company info") or {}
    fast = safe(lambda: tk.fast_info, "fast info")
    q_is = safe(lambda: tk.quarterly_income_stmt, "quarterly income statement")
    a_is = safe(lambda: tk.income_stmt, "annual income statement")
    q_cf = safe(lambda: tk.quarterly_cashflow, "quarterly cash flow statement")
    a_cf = safe(lambda: tk.cashflow, "annual cash flow statement")
    q_bs = safe(lambda: tk.quarterly_balance_sheet, "quarterly balance sheet")
    a_bs = safe(lambda: tk.balance_sheet, "annual balance sheet")

    d.name = info.get("longName") or info.get("shortName") or d.ticker
    d.currency = info.get("currency") or "USD"

    # --- price & shares ----------------------------------------------------
    def fast_attr(name):
        if fast is None:
            return None
        try:
            v = getattr(fast, name)
            return float(v) if v else None
        except Exception:                              # noqa: BLE001
            return None

    d.price = fast_attr("last_price") or info.get("currentPrice") \
        or info.get("regularMarketPrice")
    if d.price is None:
        hist = safe(lambda: tk.history(period="5d"), "recent price history")
        if hist is not None and not hist.empty:
            d.price = float(hist["Close"].iloc[-1])
    d.sources["price"] = "live quote"

    d.shares = fast_attr("shares") or info.get("sharesOutstanding")
    if d.shares:
        d.shares = float(d.shares)
    d.sources["shares"] = "yfinance"

    # --- balance sheet: debt & cash -----------------------------------------
    bs = q_bs if (q_bs is not None and not getattr(q_bs, "empty", True)) else a_bs
    d.total_debt = info.get("totalDebt")
    if d.total_debt is None:
        d.total_debt = _row_value(bs, ["Total Debt"])
    if d.total_debt is None:
        lt = _row_value(bs, ["Long Term Debt And Capital Lease Obligation",
                             "Long Term Debt"])
        st = _row_value(bs, ["Current Debt And Capital Lease Obligation",
                             "Current Debt"])
        if lt is not None:
            d.total_debt = lt + (st or 0.0)
    d.sources["total_debt"] = "balance sheet"

    d.cash = info.get("totalCash")
    if d.cash is None:
        d.cash = _row_value(bs, ["Cash Cash Equivalents And Short Term Investments",
                                 "Cash And Cash Equivalents"])
    d.sources["cash"] = "balance sheet"

    # --- LTM income statement items ------------------------------------------
    def ltm(labels, q_df, a_df, info_key=None):
        v = _ltm_sum(q_df, labels)
        if v is not None:
            return v, "LTM (4 quarters)"
        if info_key and info.get(info_key) is not None:
            return float(info[info_key]), "yfinance trailing"
        v = _row_value(a_df, labels)
        if v is not None:
            return v, "latest annual (LTM unavailable)"
        return None, "missing"

    d.revenue, src = ltm(["Total Revenue"], q_is, a_is, "totalRevenue")
    d.sources["revenue"] = src
    d.ebitda, src = ltm(["EBITDA", "Normalized EBITDA"], q_is, a_is, "ebitda")
    d.sources["ebitda"] = src
    d.ebit, src = ltm(["EBIT", "Operating Income"], q_is, a_is)
    d.sources["ebit"] = src
    d.net_income, src = ltm(["Net Income", "Net Income Common Stockholders"],
                            q_is, a_is)
    d.sources["net_income"] = src
    d.ocf, src = ltm(["Operating Cash Flow",
                      "Cash Flow From Continuing Operating Activities"],
                     q_cf, a_cf, "operatingCashflow")
    d.sources["ocf"] = src
    capex_signed, src = ltm(["Capital Expenditure"], q_cf, a_cf)
    if capex_signed is not None:
        d.capex = abs(capex_signed)   # yfinance reports capex as an outflow (negative)
    d.sources["capex"] = src

    # --- diluted EPS ----------------------------------------------------------
    if info.get("trailingEps") is not None:
        d.eps = float(info["trailingEps"])
        d.sources["eps"] = "yfinance trailing EPS"
    else:
        v = _ltm_sum(q_is, ["Diluted EPS"])
        if v is not None:
            d.eps = v
            d.sources["eps"] = "LTM (4 quarters)"
        elif d.net_income is not None and d.shares:
            d.eps = d.net_income / d.shares
            d.sources["eps"] = "net income / shares (approx)"
        else:
            d.sources["eps"] = "missing"

    # --- beta -----------------------------------------------------------------
    if info.get("beta") is not None:
        d.beta = float(info["beta"])
        d.sources["beta"] = "yfinance"
    else:
        d.sources["beta"] = "missing"

    # --- effective tax rate -----------------------------------------------------
    tax = _ltm_sum(q_is, ["Tax Provision"])
    pretax = _ltm_sum(q_is, ["Pretax Income"])
    if tax is None or pretax is None or pretax == 0:
        tax = _row_value(a_is, ["Tax Provision"])
        pretax = _row_value(a_is, ["Pretax Income"])
    if tax is not None and pretax not in (None, 0) and pretax > 0:
        d.tax_rate = min(max(tax / pretax, 0.0), 0.50)
        d.sources["tax_rate"] = "income statement"
    else:
        d.sources["tax_rate"] = "missing"

    # --- historical CAGRs (annual statements, ~4-5 fiscal years on free Yahoo) --
    rev_series = _row_series(a_is, ["Total Revenue"])
    d.hist_rev_cagr, span = _cagr_from_series(rev_series)
    d.hist_span_years = span

    fcf_series = None
    if a_cf is not None and not getattr(a_cf, "empty", True):
        ocf_s = _row_series(a_cf, ["Operating Cash Flow",
                                   "Cash Flow From Continuing Operating Activities"])
        cap_s = _row_series(a_cf, ["Capital Expenditure"])
        if ocf_s and cap_s:
            cap_map = dict(cap_s)
            fcf_series = [(dt, v - abs(cap_map[dt]))
                          for dt, v in ocf_s if dt in cap_map]
    d.hist_fcf_cagr, fspan = _cagr_from_series(fcf_series)
    d.hist_span_years = d.hist_span_years or fspan

    ni_series = _row_series(a_is, ["Net Income", "Net Income Common Stockholders"])
    d.hist_eps_cagr, _ = _cagr_from_series(ni_series)

    ebitda_series = _row_series(a_is, ["EBITDA", "Normalized EBITDA"])
    d.hist_ebitda_cagr, _ = _cagr_from_series(ebitda_series)

    return d


def fetch_risk_free_rate():
    """Current US 10-year Treasury yield via ^TNX, as a decimal. None on failure."""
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
# Missing-field handling + confirmation / override
# ---------------------------------------------------------------------------
MONEY_FIELDS = {
    "price": ("Current stock price", fmt_money),
    "shares": ("Shares outstanding", lambda v: f"{v / 1e6:,.1f}M" if v else "n/a"),
    "total_debt": ("Total debt", fmt_big),
    "cash": ("Cash & equivalents", fmt_big),
    "revenue": ("LTM revenue", fmt_big),
    "ebitda": ("LTM EBITDA", fmt_big),
    "ebit": ("LTM EBIT", fmt_big),
    "net_income": ("LTM net income", fmt_big),
    "ocf": ("LTM operating cash flow", fmt_big),
    "capex": ("LTM capex", fmt_big),
    "eps": ("LTM diluted EPS", fmt_money),
}
RATE_FIELDS = {
    "beta": ("Beta", lambda v: f"{v:.2f}" if v is not None else "n/a"),
    "tax_rate": ("Effective tax rate", fmt_pct),
    "hist_rev_cagr": ("Historical revenue CAGR", fmt_pct),
    "hist_fcf_cagr": ("Historical FCF CAGR", fmt_pct),
}
REQUIRED_FIELDS = ["price", "shares", "total_debt", "cash", "revenue", "ebitda",
                   "ebit", "net_income", "ocf", "capex", "eps", "beta",
                   "tax_rate", "hist_rev_cagr", "hist_fcf_cagr"]


def prompt_missing_fields(d):
    """Every unfetchable field is flagged and requested from the user."""
    missing = [f for f in REQUIRED_FIELDS if getattr(d, f) is None]
    if not missing:
        return
    section("MISSING DATA — MANUAL INPUT REQUIRED")
    print(f"{len(missing)} field(s) could not be fetched from Yahoo Finance.")
    print("Nothing is silently set to zero; please supply each value.\n")
    for f in missing:
        if f in MONEY_FIELDS:
            label = MONEY_FIELDS[f][0]
            if f == "price":
                setattr(d, f, ask_float(label + " ($)", lo=0.0001))
            elif f == "eps":
                setattr(d, f, ask_float(label + " ($/share)"))
            elif f == "shares":
                setattr(d, f, ask_money("Shares outstanding (count, e.g. 1.5B)"))
            else:
                setattr(d, f, ask_money(label))
        elif f == "beta":
            setattr(d, f, ask_float("Beta (suggest 1.0 if unknown)", lo=-2, hi=5))
        elif f == "tax_rate":
            setattr(d, f, ask_pct("Effective tax rate", default=0.21, lo=0, hi=60))
        elif f in ("hist_rev_cagr", "hist_fcf_cagr"):
            label = RATE_FIELDS[f][0]
            v = ask_pct(label + " — used only for the signal section",
                        allow_skip=True)
            setattr(d, f, v)
            if v is None:
                print(f"    Skipped: the signal for this metric will show NO BASELINE.")
        d.sources[f] = "manual input"


def apply_fcf_proxy_if_needed(d):
    """If LTM FCF <= 0, substitute EBIT * (1 - tax rate) and flag it loudly."""
    if d.fcf is not None and d.fcf <= 0:
        proxy = d.ebit * (1.0 - d.tax_rate)
        print()
        hr("!")
        print(f"WARNING: LTM free cash flow is negative ({fmt_big(d.fcf)}).")
        print(f"Substituting NOPAT proxy: EBIT x (1 - tax rate) = "
              f"{fmt_big(d.ebit)} x {1 - d.tax_rate:.2f} = {fmt_big(proxy)}")
        print("All FCF-based results below use this proxy.")
        hr("!")
        if proxy <= 0:
            print("The proxy is ALSO non-positive; FCF-based methods will not "
                  "converge and will be reported as such.")
        d.fcf_is_proxy = True
        return proxy
    return d.fcf


def confirm_and_override(d):
    """Show fetched summary; let the user override any figure before running."""
    fields = list(MONEY_FIELDS.keys()) + list(RATE_FIELDS.keys())
    while True:
        section(f"FETCHED DATA SUMMARY — {d.name} ({d.ticker})")
        rows = []
        for i, f in enumerate(fields, start=1):
            label, fmt = (MONEY_FIELDS.get(f) or RATE_FIELDS.get(f))
            rows.append([i, label, fmt(getattr(d, f)),
                         d.sources.get(f, "fetched")])
        rows.append(["-", "Market capitalization", fmt_big(d.market_cap), "derived"])
        rows.append(["-", "Net debt", fmt_big(d.net_debt), "derived"])
        rows.append(["-", "Enterprise value", fmt_big(d.enterprise_value), "derived"])
        rows.append(["-", "LTM FCF (OCF - capex)", fmt_big(d.fcf), "derived"])
        print(tabulate(rows, headers=["#", "Field", "Value", "Source"],
                       tablefmt="simple"))
        print()
        choice = input("Press Enter to confirm, or type a field # to override: ").strip()
        if not choice:
            return
        try:
            idx = int(choice)
            f = fields[idx - 1]
        except (ValueError, IndexError):
            print("Not a valid field number.")
            continue
        label = (MONEY_FIELDS.get(f) or RATE_FIELDS.get(f))[0]
        if f == "price":
            setattr(d, f, ask_float(label + " ($)", lo=0.0001))
        elif f == "eps":
            setattr(d, f, ask_float(label + " ($/share)"))
        elif f == "beta":
            setattr(d, f, ask_float(label, lo=-2, hi=5))
        elif f in RATE_FIELDS:
            setattr(d, f, ask_pct(label))
        elif f == "shares":
            setattr(d, f, ask_money("Shares outstanding (count, e.g. 1.5B)"))
        else:
            setattr(d, f, ask_money(label))
        d.sources[f] = "manual override"


# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
@dataclass
class ModelParams:
    years: int = 10
    risk_free: float = 0.04
    erp: float = 0.055
    wacc: float = 0.08
    wacc_overridden: bool = False
    tgr: float = 0.025
    exit_multiple: float = 12.0
    n_sims: int = 2000


def gather_parameters(d):
    section("MODEL PARAMETERS  (press Enter to accept the [default])")
    p = ModelParams()

    p.years = ask_int("Forecast period (years)", default=10, lo=1, hi=50)

    rf = fetch_risk_free_rate()
    if rf is None:
        print("  ! Could not fetch the US 10-year yield (^TNX); please enter it.")
        p.risk_free = ask_pct("Risk-free rate", default=0.04, lo=0, hi=25)
    else:
        p.risk_free = ask_pct(f"Risk-free rate (live 10Y yield {fmt_pct(rf, 2)})",
                              default=rf, lo=0, hi=25)

    p.erp = ask_pct("Equity risk premium", default=0.055, lo=0, hi=20)

    override = ask_optional_pct(
        "WACC override (%) — leave blank to compute via CAPM")
    if override is not None:
        p.wacc = override
        p.wacc_overridden = True
        if p.wacc <= 0 or p.wacc > 0.50:
            print(f"  ! Unusual WACC override: {fmt_pct(p.wacc)} — using as given.")
        print(f"  Using WACC override: {fmt_pct(p.wacc)}")
    else:
        raw = p.risk_free + d.beta * p.erp
        p.wacc = min(max(raw, WACC_FLOOR), WACC_CAP)
        note = ""
        if raw < WACC_FLOOR:
            note = f" (floored at {fmt_pct(WACC_FLOOR)})"
        elif raw > WACC_CAP:
            note = f" (capped at {fmt_pct(WACC_CAP)})"
        print(f"  CAPM WACC = {fmt_pct(p.risk_free, 2)} + {d.beta:.2f} x "
              f"{fmt_pct(p.erp, 2)} = {fmt_pct(raw, 2)}{note} -> "
              f"using {fmt_pct(p.wacc, 2)}")

    p.tgr = ask_pct("Terminal growth rate", default=0.025, lo=-5, hi=10)
    if p.wacc - p.tgr < MIN_SPREAD:
        print(f"  ! WACC ({fmt_pct(p.wacc)}) does not exceed the terminal growth "
              f"rate ({fmt_pct(p.tgr)}).")
        print("    The Gordon Growth terminal value is undefined for that "
              "combination. Please pick a lower TGR.")
        while p.wacc - p.tgr < MIN_SPREAD:
            p.tgr = ask_pct("Terminal growth rate",
                            default=max(p.wacc - 0.02, 0.0), lo=-5, hi=10)

    p.exit_multiple = ask_float("Terminal EV/EBITDA exit multiple (x)",
                                default=12, lo=0.5, hi=200)
    p.n_sims = ask_int("Number of Monte Carlo simulations", default=2000,
                       lo=100, hi=1_000_000)
    return p


# ---------------------------------------------------------------------------
# Core valuation math (closed-form PVs; vectorizable with numpy)
# ---------------------------------------------------------------------------
def pv_growing_stream(base, g, disc, years):
    """PV of base*(1+g)^t for t=1..N discounted at `disc`. Closed form.

    Works on scalars or numpy arrays.
    """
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
    """PV per share of an N-year EPS stream plus a terminal P/E exit.

    Terminal P/E = 1 / (cost of equity - TGR), capped at TERMINAL_PE_CAP.
    """
    spread = coe - tgr
    pe = np.where(spread > 1e-9,
                  np.minimum(1.0 / np.maximum(spread, 1e-9), TERMINAL_PE_CAP),
                  TERMINAL_PE_CAP)
    stream = pv_growing_stream(eps0, g, coe, years)
    tv = eps0 * (1.0 + g) ** years * pe
    return stream + tv / (1.0 + coe) ** years


def bisect_growth(pv_func, target, lo=G_LO, hi=G_HI, iters=BISECT_ITERS):
    """Scalar bisection: find g with pv_func(g) == target. None if unbracketed.

    pv_func must be monotonically increasing in g (true for both PV models).
    """
    f_lo = pv_func(lo) - target
    f_hi = pv_func(hi) - target
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)):
        return None
    if f_lo > 0 or f_hi < 0:
        return None                      # solution outside [-50%, +150%]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if pv_func(mid) - target < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years):
    """Method 1: implied FCF growth that reprices today's enterprise value."""
    if ev is None or fcf0 is None or fcf0 <= 0 or ev <= 0:
        return None
    if wacc - tgr < MIN_SPREAD:
        return None
    return bisect_growth(lambda g: pv_fcf_total(fcf0, g, wacc, tgr, years), ev)


def solve_implied_eps_growth(price, eps0, coe, tgr, years):
    """Method 2: implied EPS growth that reprices today's share price."""
    if price is None or eps0 is None or eps0 <= 0 or price <= 0:
        return None
    return bisect_growth(lambda g: pv_eps_total(eps0, g, coe, tgr, years), price)


def implied_ebitda_cagr(ev, exit_multiple, ebitda0, years):
    """Method 3: EBITDA CAGR needed so year-N EBITDA = EV / exit multiple."""
    if ev is None or ebitda0 is None or ebitda0 <= 0 or exit_multiple <= 0:
        return None
    required = ev / exit_multiple
    ratio = required / ebitda0
    if ratio <= 0:
        return None
    return ratio ** (1.0 / years) - 1.0


# ---------------------------------------------------------------------------
# Vectorized bisection for the Monte Carlo
# ---------------------------------------------------------------------------
def _vector_bisect(f, n, valid):
    """Vector bisection over n trials; f maps a growth array to PV - target."""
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


def run_monte_carlo(d, p, fcf0, rng):
    """Sample parameter distributions; reverse-solve all 3 methods per trial.

    Returns dict method -> array of implied growth rates (NaN = no convergence).
    """
    n = p.n_sims
    ev = d.enterprise_value
    years = p.years

    wacc_s = rng.normal(p.wacc, 0.010, n)                       # sigma = 1.0%
    tgr_s = rng.uniform(0.015, 0.035, n)
    fcf_s = rng.normal(fcf0, 0.10 * abs(fcf0), n) if fcf0 else np.full(n, np.nan)
    eps0 = d.eps
    eps_s = (rng.normal(eps0, 0.08 * abs(eps0), n)
             if eps0 is not None and eps0 != 0 else np.full(n, np.nan))

    # Triangular exit multiple: min = m-3 (not below 0.1), mode = m, max = m+4
    m = p.exit_multiple
    t_lo, t_hi = max(m - 3.0, 0.1), m + 4.0
    t_mode = min(max(m, t_lo), t_hi)
    c = (t_mode - t_lo) / (t_hi - t_lo)
    mult_s = triang.rvs(c, loc=t_lo, scale=t_hi - t_lo, size=n, random_state=rng)

    spread_ok = (wacc_s - tgr_s) >= MIN_SPREAD

    # Method 1 — FCF vs enterprise value
    valid1 = spread_ok & np.isfinite(fcf_s) & (fcf_s > 0)
    g1 = _vector_bisect(
        lambda g: pv_fcf_total(fcf_s, g, wacc_s, tgr_s, years) - ev, n, valid1)

    # Method 2 — EPS vs share price (cost of equity proxied by WACC)
    valid2 = np.isfinite(eps_s) & (eps_s > 0)
    g2 = _vector_bisect(
        lambda g: pv_eps_total(eps_s, g, wacc_s, tgr_s, years) - d.price, n, valid2)

    # Method 3 — EV/EBITDA exit multiple (direct formula, no bisection)
    if d.ebitda is not None and d.ebitda > 0:
        with np.errstate(all="ignore"):
            ratio = ev / (mult_s * d.ebitda)
            g3 = np.where(ratio > 0, ratio ** (1.0 / years) - 1.0, np.nan)
    else:
        g3 = np.full(n, np.nan)

    return {"fcf": g1, "eps": g2, "ebitda": g3}


def mc_stats(arr):
    """Percentiles, mean/std, growth buckets, and convergence rate for one method."""
    ok = arr[np.isfinite(arr)]
    if ok.size == 0:
        return None
    pct = np.percentile(ok, [10, 25, 50, 75, 90])
    buckets = {
        "aggressive": float(np.mean(ok > 0.15)),
        "achievable": float(np.mean((ok > 0.08) & (ok <= 0.15))),
        "modest": float(np.mean((ok >= 0.0) & (ok <= 0.08))),
        "decline": float(np.mean(ok < 0.0)),
    }
    return {
        "p10": pct[0], "p25": pct[1], "p50": pct[2], "p75": pct[3], "p90": pct[4],
        "mean": float(ok.mean()), "std": float(ok.std()),
        "buckets": buckets,
        "converged": ok.size, "total": arr.size,
    }


# ---------------------------------------------------------------------------
# Output sections
# ---------------------------------------------------------------------------
METHOD_TITLES = {
    "fcf": "Method 1: FCF-based (vs enterprise value)",
    "eps": "Method 2: Earnings-based (vs share price)",
    "ebitda": "Method 3: EV/EBITDA exit multiple",
}


def _nonconvergence_reason(key, d, p, fcf0):
    """A specific, knowable reason a method cannot converge, else None."""
    if key == "fcf":
        if fcf0 is None or fcf0 <= 0:
            return ("FCF base is non-positive (even after the proxy); a "
                    "positive enterprise value cannot be repriced from it.")
        if p.wacc - p.tgr < MIN_SPREAD:
            return ("WACC does not exceed the terminal growth rate; the "
                    "Gordon Growth terminal value is undefined.")
    elif key == "eps" and (d.eps is None or d.eps <= 0):
        return ("LTM diluted EPS is non-positive; the earnings method is "
                "not meaningful for a loss-making company.")
    elif key == "ebitda" and (d.ebitda is None or d.ebitda <= 0):
        return ("LTM EBITDA is non-positive; the CAGR to the required "
                "terminal EBITDA is undefined.")
    return None


def print_point_estimates(d, p, fcf0, results):
    section("REVERSE DCF — POINT ESTIMATES (base parameters)")
    print(f"Enterprise value to reprice: {fmt_big(d.enterprise_value)}   "
          f"Share price: {fmt_money(d.price)}")
    print(f"WACC {fmt_pct(p.wacc, 2)} | TGR {fmt_pct(p.tgr, 2)} | "
          f"{p.years}-year horizon | exit multiple {p.exit_multiple:.1f}x\n")
    for key, label in METHOD_TITLES.items():
        g = results.get(key)
        if g is None:
            print(f"{label}:")
            reason = _nonconvergence_reason(key, d, p, fcf0)
            print(f"  {reason}" if reason else f"  {NO_CONVERGENCE_MSG}")
        else:
            print(f"{label}:")
            print(f"  Implied growth rate: {fmt_pct(g)} per year for "
                  f"{p.years} years")
        print()
    if d.fcf_is_proxy:
        print("Note: FCF figures use the EBIT x (1 - tax) proxy because LTM "
              "FCF was negative.")


def print_mc_results(stats_by_method, p):
    section(f"MONTE CARLO SIMULATION — {p.n_sims:,} trials per method")
    print("Sampled per trial: WACC ~ N(base, 1.0%), TGR ~ U(1.5%, 3.5%),")
    print("FCF ~ N(base, 10%), EPS ~ N(base, 8%), exit multiple ~ "
          "Triangular(m-3, m, m+4)\n")

    rows = []
    for key, label in METHOD_TITLES.items():
        s = stats_by_method.get(key)
        if s is None:
            rows.append([label, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a",
                         "n/a", "0%"])
            continue
        conv = s["converged"] / s["total"]
        rows.append([label, fmt_pct(s["p10"]), fmt_pct(s["p25"]),
                     fmt_pct(s["p50"]), fmt_pct(s["p75"]), fmt_pct(s["p90"]),
                     fmt_pct(s["mean"]), fmt_pct(s["std"]), fmt_pct(conv, 0)])
    print(tabulate(rows, headers=["Method", "P10", "P25", "P50 (median)",
                                  "P75", "P90", "Mean", "StdDev", "Conv."],
                   tablefmt="simple"))

    print("\nShare of converged trials by implied-growth regime:")
    rows = []
    for key, label in METHOD_TITLES.items():
        s = stats_by_method.get(key)
        if s is None:
            rows.append([label, "n/a", "n/a", "n/a", "n/a"])
            continue
        b = s["buckets"]
        rows.append([label, fmt_pct(b["aggressive"]), fmt_pct(b["achievable"]),
                     fmt_pct(b["modest"]), fmt_pct(b["decline"])])
    print(tabulate(rows, headers=["Method", ">15% aggressive", "8-15% achievable",
                                  "0-8% modest", "<0% decline"],
                   tablefmt="simple"))

    for key, label in METHOD_TITLES.items():
        s = stats_by_method.get(key)
        if s is None:
            print(f"\n! {label}: {NO_CONVERGENCE_MSG}")
        elif s["converged"] < s["total"]:
            n_bad = s["total"] - s["converged"]
            print(f"\n! {label}: {n_bad:,} of {s['total']:,} trials did not "
                  f"converge (growth outside [-50%, +150%] or invalid "
                  f"WACC-TGR spread); they are excluded from the statistics.")


def print_forward_projection(d, p, fcf0, consensus_g):
    section("FORWARD PROJECTION AT THE CONSENSUS IMPLIED GROWTH RATE")
    if consensus_g is None:
        print("No consensus growth rate available (no method converged); "
              "skipping the projection.")
        return
    print(f"Consensus implied growth (median of the three method medians): "
          f"{fmt_pct(consensus_g)}")
    print(f"Discounting FCF at WACC = {fmt_pct(p.wacc, 2)}\n")

    rows, cum = [], 0.0
    for t in range(1, p.years + 1):
        fcf_t = fcf0 * (1 + consensus_g) ** t if fcf0 else None
        eps_t = d.eps * (1 + consensus_g) ** t if d.eps is not None else None
        pv_t = fcf_t / (1 + p.wacc) ** t if fcf_t is not None else None
        if pv_t is not None:
            cum += pv_t
        rows.append([t,
                     fmt_big(fcf_t),
                     fmt_money(eps_t) if eps_t is not None else "n/a",
                     fmt_big(pv_t),
                     fmt_big(cum if pv_t is not None else None)])
    print(tabulate(rows, headers=["Year", "Projected FCF", "Projected EPS",
                                  "PV of FCF", "Cumulative PV"],
                   tablefmt="simple"))

    if fcf0 and d.revenue and d.revenue > 0:
        margin = fcf0 / d.revenue
        if margin <= 0:
            print("\nFCF margin is non-positive; revenue requirement not shown.")
            return
        print(f"\nLTM FCF margin: {fmt_pct(margin)} (FCF {fmt_big(fcf0)} / "
              f"revenue {fmt_big(d.revenue)})")
        for yr in (5, 10):
            req_rev = fcf0 * (1 + consensus_g) ** yr / margin
            print(f"  Revenue needed in year {yr} at a constant FCF margin: "
                  f"{fmt_big(req_rev)}  ({fmt_big(d.revenue)} today)")
    else:
        print("\nRevenue or FCF unavailable; revenue requirement not shown.")


def forward_dcf_price(d, fcf0, g, wacc, tgr, years):
    """Standard (forward) DCF: implied share price from an assumed FCF growth."""
    if fcf0 is None or fcf0 <= 0 or wacc - tgr < MIN_SPREAD:
        return None
    ev = float(pv_fcf_total(fcf0, g, wacc, tgr, years))
    equity = ev - d.net_debt
    if d.shares is None or d.shares <= 0:
        return None
    return max(equity, 0.0) / d.shares


def print_sensitivity_tables(d, p, fcf0):
    section("SENSITIVITY TABLE 1 — IMPLIED FCF GROWTH vs WACC AND TGR")
    print("Each cell: implied FCF CAGR (Method 1) that reprices today's "
          "enterprise value.\n")
    wacc_rows = [p.wacc - 0.02 + 0.005 * i for i in range(9)]
    tgr_cols = [0.015 + 0.005 * i for i in range(5)]
    table = []
    for w in wacc_rows:
        row = [f"WACC {fmt_pct(w)}"]
        for t in tgr_cols:
            if w <= 0:
                row.append("n/a")
                continue
            g = solve_implied_fcf_growth(d.enterprise_value, fcf0, w, t, p.years)
            row.append(fmt_pct(g) if g is not None else "n/a")
        table.append(row)
    print(tabulate(table, headers=[""] + [f"TGR {fmt_pct(t)}" for t in tgr_cols],
                   tablefmt="simple"))

    section("SENSITIVITY TABLE 2 — IMPLIED STOCK PRICE vs FCF GROWTH AND WACC")
    print("Each cell: standard-DCF share price for the assumed FCF growth and "
          f"WACC (TGR fixed at {fmt_pct(p.tgr)}).\n")
    g_rows = [0.03 + 0.01 * i for i in range(18)]                 # 3% .. 20%
    wacc_cols = [p.wacc - 0.02 + 0.01 * i for i in range(5)]
    table = []
    for g in g_rows:
        row = [f"g = {fmt_pct(g, 0)}"]
        for w in wacc_cols:
            price = forward_dcf_price(d, fcf0, g, w, p.tgr, p.years) \
                if w > 0 else None
            row.append(fmt_money(price) if price is not None else "n/a")
        table.append(row)
    print(tabulate(table,
                   headers=[""] + [f"WACC {fmt_pct(w)}" for w in wacc_cols],
                   tablefmt="simple"))
    print(f"\nCurrent market price for reference: {fmt_money(d.price)}")


def classify_signal(implied, historical):
    """Compare implied growth vs the historical baseline -> signal string."""
    if implied is None:
        return "NO SIGNAL (method did not converge)"
    if historical is None:
        return "NO BASELINE (historical CAGR unavailable)"
    diff = implied - historical
    if diff > 0.03:
        return "PRICED FOR OUTPERFORMANCE"
    if diff < -0.03:
        return "PRICED FOR DECLINE"
    return "FAIRLY ANCHORED"


def print_signals(d, stats_by_method, ebitda_point):
    section("CONTEXT AND SIGNAL")

    def median_of(key):
        s = stats_by_method.get(key)
        return s["p50"] if s else None

    med_fcf, med_eps, med_ebitda = (median_of("fcf"), median_of("eps"),
                                    median_of("ebitda"))
    if med_ebitda is None:
        med_ebitda = ebitda_point

    span = f"{d.hist_span_years}y" if d.hist_span_years else "5y"

    def baseline(preferred, preferred_label):
        if preferred is not None:
            return preferred, f"historical {span} {preferred_label}"
        return d.hist_rev_cagr, f"historical {span} revenue CAGR (proxy)"

    eps_hist, eps_label = baseline(d.hist_eps_cagr, "earnings CAGR")
    ebitda_hist, ebitda_label = baseline(d.hist_ebitda_cagr, "EBITDA CAGR")
    comparisons = [
        ("Implied FCF CAGR (median)", med_fcf,
         f"historical {span} FCF CAGR", d.hist_fcf_cagr),
        ("Implied EPS CAGR (median)", med_eps, eps_label, eps_hist),
        ("Implied EBITDA CAGR", med_ebitda, ebitda_label, ebitda_hist),
    ]
    print(f"Historical {span} revenue CAGR: {fmt_pct(d.hist_rev_cagr)}   "
          f"FCF CAGR: {fmt_pct(d.hist_fcf_cagr)}\n")

    signals = []
    for label, implied, hist_label, hist in comparisons:
        sig = classify_signal(implied, hist)
        signals.append(sig)
        print(f"{label}: {fmt_pct(implied)}  vs  {hist_label}: {fmt_pct(hist)}")
        print(f"  -> {sig}\n")

    real = [s for s in signals if s.startswith("PRICED") or s == "FAIRLY ANCHORED"]
    if not real:
        print("Overall: insufficient data to render a verdict — no method "
              "produced both an implied rate and a historical baseline.")
        return
    counts = {s: real.count(s) for s in set(real)}
    verdict = max(counts, key=counts.get)
    agree = counts[verdict]
    if verdict == "PRICED FOR OUTPERFORMANCE":
        meaning = ("the market is paying for growth meaningfully above what "
                   f"{d.ticker} has delivered historically — the burden of "
                   "proof is on the bulls")
    elif verdict == "PRICED FOR DECLINE":
        meaning = ("the market is pricing in growth well below the historical "
                   f"run-rate — {d.ticker} only has to avoid deterioration "
                   "for today's price to look cheap")
    else:
        meaning = ("expectations embedded in the price are roughly in line "
                   f"with {d.ticker}'s demonstrated history — the valuation "
                   "is anchored to the past, for better or worse")
    print(f"Overall: {agree} of {len(real)} usable method(s) say "
          f"{verdict}: {meaning}.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    start = time.time()

    hr()
    print("REVERSE DCF TERMINAL — what growth is the market pricing in?")
    print("Data: Yahoo Finance via yfinance (free; no API key, no login).")
    hr()

    ticker = (sys.argv[1].strip() if len(sys.argv) > 1 else "")
    while not ticker:
        ticker = input("\nEnter a stock ticker (e.g. NKE, AAPL, TSLA): ").strip()
    d = fetch_company_data(ticker)

    if d.price is None and d.shares is None and d.revenue is None:
        print(f"\nNothing could be fetched for '{ticker.upper()}'. Check the "
              "ticker symbol and your internet connection.")
        if input("Enter all data manually instead? [y/N]: ").strip().lower() != "y":
            sys.exit(1)

    prompt_missing_fields(d)
    confirm_and_override(d)

    p = gather_parameters(d)
    fcf0 = apply_fcf_proxy_if_needed(d)

    # --- point estimates ------------------------------------------------------
    point = {
        "fcf": solve_implied_fcf_growth(d.enterprise_value, fcf0, p.wacc,
                                        p.tgr, p.years),
        "eps": solve_implied_eps_growth(d.price, d.eps, p.wacc, p.tgr, p.years),
        "ebitda": implied_ebitda_cagr(d.enterprise_value, p.exit_multiple,
                                      d.ebitda, p.years),
    }
    print_point_estimates(d, p, fcf0, point)

    # --- Monte Carlo ------------------------------------------------------------
    print(f"Running {p.n_sims:,} Monte Carlo trials across all three methods...")
    rng = np.random.default_rng()
    mc = run_monte_carlo(d, p, fcf0, rng)
    stats_by_method = {k: mc_stats(v) for k, v in mc.items()}
    print_mc_results(stats_by_method, p)

    # --- consensus + forward projection ------------------------------------------
    medians = [s["p50"] for s in stats_by_method.values() if s is not None]
    consensus_g = float(np.median(medians)) if medians else None
    print_forward_projection(d, p, fcf0, consensus_g)

    # --- sensitivity tables --------------------------------------------------------
    print_sensitivity_tables(d, p, fcf0)

    # --- signals ----------------------------------------------------------------
    print_signals(d, stats_by_method, point["ebitda"])

    print()
    hr()
    print(f"Total runtime: {time.time() - start:.1f} seconds")
    hr()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nAborted.")
        sys.exit(130)
