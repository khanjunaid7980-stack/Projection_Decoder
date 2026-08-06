"""Data acquisition and normalisation.

Everything Yahoo-shaped enters the app through here and leaves as a flat
`bundle` dict of plain floats (or None — never a silent zero). Two dicts ride
along with it:

  bundle['basis']      how each LTM figure was actually built
  bundle['fetch_log']  what could not be fetched, for the integrity panel

Nothing in this module raises: a failed fetch degrades to None and is
recorded, because a research tool that crashes on a thin ticker is worse than
one that says "not available".
"""

from __future__ import annotations

import datetime
import math
import time

import pandas as pd
import yfinance as yf

STALE_DAYS = 270                # LTM statement age that triggers a warning

# Sectors where an unlevered FCFF / enterprise-value framework is the wrong
# tool: for banks and insurers debt is raw material, not financing, so
# "enterprise value" and "FCFF" have no economic meaning.
FCFF_INVALID_SECTORS = {"Financial Services", "Financials"}

_IS_LABELS = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "gross_profit": ["Gross Profit"],
    "ebitda": ["EBITDA", "Normalized EBITDA"],
    "ebit": ["EBIT", "Operating Income"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "eps": ["Diluted EPS"],
    "interest": ["Interest Expense", "Interest Expense Non Operating"],
    "pretax": ["Pretax Income"],
    "tax": ["Tax Provision"],
}
_CF_LABELS = {
    "ocf": ["Operating Cash Flow",
            "Cash Flow From Continuing Operating Activities"],
    "capex": ["Capital Expenditure"],
    "dividends": ["Cash Dividends Paid", "Common Stock Dividend Paid"],
    "buybacks": ["Repurchase Of Capital Stock", "Common Stock Payments"],
    "sbc": ["Stock Based Compensation"],
    "dep_amort": ["Depreciation And Amortization",
                  "Depreciation Amortization Depletion"],
    "debt_issued": ["Issuance Of Debt", "Long Term Debt Issuance"],
    "debt_repaid": ["Repayment Of Debt", "Long Term Debt Payments"],
}
_BS_LABELS = {
    "total_assets": ["Total Assets"],
    "equity": ["Stockholders Equity", "Common Stock Equity",
               "Total Equity Gross Minority Interest"],
    "receivables": ["Accounts Receivable", "Receivables"],
    "cash": ["Cash Cash Equivalents And Short Term Investments",
             "Cash And Cash Equivalents"],
    "total_debt": ["Total Debt"],
    "current_liabilities": ["Current Liabilities",
                            "Total Current Liabilities"],
    "current_debt": ["Current Debt And Capital Lease Obligation",
                     "Current Debt"],
    "shares": ["Ordinary Shares Number", "Share Issued"],
    "goodwill": ["Goodwill And Other Intangible Assets", "Goodwill"],
}


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------
def _first_row(df, label):
    """df.loc[label] normalised to a Series even with duplicated labels."""
    row = df.loc[label]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row


def _row_value(df, labels, col=0):
    """Most recent non-null value for the first label that exists."""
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
            except (TypeError, ValueError, IndexError):
                continue
    return None


def _ltm_sum(qdf, labels):
    """Sum of the last four reported quarters."""
    if qdf is None or getattr(qdf, "empty", True):
        return None
    for label in labels:
        if label in qdf.index:
            try:
                row = _first_row(qdf, label).dropna()
                if len(row) >= 4:
                    v = float(row.iloc[:4].sum())
                    if math.isfinite(v):
                        return v
            except (TypeError, ValueError):
                continue
    return None


def _retry(fn, attempts=2, delay=0.6):
    """Retry a flaky fetch; return None (never raise) on failure."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:                                   # noqa: BLE001
            if i + 1 < attempts:
                time.sleep(delay)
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
    for key, labels in _IS_LABELS.items():
        h[key] = grab(a_is, y_is, labels, absolute=(key == "interest"))
    for key, labels in _CF_LABELS.items():
        h[key] = grab(a_cf, y_cf, labels,
                      absolute=key in ("capex", "dividends", "buybacks",
                                       "debt_issued", "debt_repaid"))
    for key, labels in _BS_LABELS.items():
        h[key] = grab(a_bs, y_bs, labels)

    def sub(a, b):
        return [x - y if math.isfinite(x) and math.isfinite(y) else math.nan
                for x, y in zip(a, b)]

    h["fcf"] = sub(h["ocf"], h["capex"])
    # EPS fallback: net income / period-end shares where the row is missing
    h["eps"] = [e if math.isfinite(e)
                else (ni / sh if math.isfinite(ni) and math.isfinite(sh)
                      and sh > 0 else math.nan)
                for e, ni, sh in zip(h["eps"], h["net_income"], h["shares"])]
    h["net_debt"] = sub(h["total_debt"], h["cash"])
    h["effective_tax"] = [t / p if math.isfinite(t) and math.isfinite(p)
                          and p > 0 else math.nan
                          for t, p in zip(h["tax"], h["pretax"])]
    return h


def operating_invested_capital(total_assets, cash, current_liabilities,
                               current_debt):
    """Invested capital from the asset side of the balance sheet.

    IC = (total assets - cash) - (non-interest-bearing current liabilities)

    The book-equity route (equity + debt - cash) collapses for any company
    that has bought back more stock than it has retained earnings: Starbucks
    carries roughly -$8bn of book equity, which makes equity-based invested
    capital a small residual and sends ROIC to absurd levels. Working from
    operating assets avoids that entirely.
    """
    if total_assets is None or total_assets <= 0:
        return None
    cash = cash or 0.0
    nibcl = 0.0
    if current_liabilities is not None and current_liabilities > 0:
        nibcl = max(current_liabilities - (current_debt or 0.0), 0.0)
    ic = (total_assets - cash) - nibcl
    return ic if ic > 0 else None


# ---------------------------------------------------------------------------
# Analyst consensus
# ---------------------------------------------------------------------------
def _consensus(tk, info):
    """Sell-side estimates, when Yahoo exposes them.

    A reverse DCF says what the price requires. Consensus says what
    professional analysts actually forecast. The gap between the two is the
    whole point of the exercise, so it belongs in the model, not in a
    separate browser tab.
    """
    out = {"target_mean": None, "target_high": None, "target_low": None,
           "n_analysts": None, "forward_eps": None, "eps_growth_1y": None,
           "eps_growth_lt": None, "rev_growth_1y": None, "source": []}

    if info.get("targetMeanPrice") is not None:
        out["target_mean"] = float(info["targetMeanPrice"])
        out["source"].append("info.targetMeanPrice")
    for key, dest in (("targetHighPrice", "target_high"),
                      ("targetLowPrice", "target_low")):
        if info.get(key) is not None:
            out[dest] = float(info[key])
    if info.get("numberOfAnalystOpinions") is not None:
        out["n_analysts"] = int(info["numberOfAnalystOpinions"])
    if info.get("forwardEps") is not None:
        out["forward_eps"] = float(info["forwardEps"])

    targets = _retry(lambda: tk.analyst_price_targets, attempts=1)
    if isinstance(targets, dict):
        for key, dest in (("mean", "target_mean"), ("high", "target_high"),
                          ("low", "target_low")):
            v = targets.get(key)
            if v is not None:
                try:
                    out[dest] = float(v)
                except (TypeError, ValueError):
                    pass
        out["source"].append("analyst_price_targets")

    def _pick(df, rows, col):
        if df is None or getattr(df, "empty", True) or col not in df.columns:
            return None
        for r in rows:
            if r in df.index:
                try:
                    v = float(df.loc[r, col])
                except (TypeError, ValueError, KeyError):
                    continue
                if math.isfinite(v):
                    return v
        return None

    ge = _retry(lambda: tk.growth_estimates, attempts=1)
    if ge is not None and not getattr(ge, "empty", True):
        col = "stockTrend" if "stockTrend" in ge.columns else ge.columns[0]
        out["eps_growth_1y"] = _pick(ge, ["+1y", "0y"], col)
        out["eps_growth_lt"] = _pick(ge, ["+5y", "LT Growth", "+5Y"], col)
        out["source"].append("growth_estimates")

    ee = _retry(lambda: tk.earnings_estimate, attempts=1)
    if ee is not None and not getattr(ee, "empty", True):
        if out["forward_eps"] is None:
            out["forward_eps"] = _pick(ee, ["+1y"], "avg")
        if out["eps_growth_1y"] is None:
            out["eps_growth_1y"] = _pick(ee, ["+1y"], "growth")
        out["source"].append("earnings_estimate")

    re_ = _retry(lambda: tk.revenue_estimate, attempts=1)
    if re_ is not None and not getattr(re_, "empty", True):
        out["rev_growth_1y"] = _pick(re_, ["+1y"], "growth")
        out["source"].append("revenue_estimate")

    if out["eps_growth_1y"] is None and info.get("earningsGrowth") is not None:
        try:
            out["eps_growth_1y"] = float(info["earningsGrowth"])
        except (TypeError, ValueError):
            pass
    return out


def _fx_rate(from_ccy, to_ccy):
    """Spot FX so a pence-quoted price can meet dollar-reported statements."""
    if not from_ccy or not to_ccy or from_ccy == to_ccy:
        return 1.0
    pair = f"{from_ccy}{to_ccy}=X"
    tk = _retry(lambda: yf.Ticker(pair), attempts=1)
    if tk is None:
        return None
    for getter in (lambda: float(tk.fast_info.last_price),
                   lambda: float(tk.history(period="5d")["Close"].iloc[-1])):
        v = _retry(getter, attempts=1)
        if v and math.isfinite(v) and v > 0:
            return float(v)
    return None


# ---------------------------------------------------------------------------
# Main fetch
# ---------------------------------------------------------------------------
def fetch_bundle(ticker: str) -> dict:
    """Fetch and normalise everything the app needs for one ticker."""
    keys = ("name", "sector", "industry", "price", "shares", "total_debt",
            "cash", "net_debt", "revenue", "gross_profit", "ebitda", "ebit",
            "net_income", "ocf", "capex", "fcf", "fcff", "fcff_sbc",
            "interest", "eps", "beta", "tax_rate", "book_value_ps",
            "invested_capital", "invested_capital_basis", "roic",
            "market_cap_yf", "trade_ccy", "fin_ccy", "fx_rate", "ltm_period",
            "sbc", "dep_amort", "current_liabilities", "current_debt",
            "total_assets", "equity", "payout_ratio", "week52_high",
            "week52_low", "dividend_yield", "forward_pe", "current_ev_ebitda")
    out = {k: None for k in keys}
    out.update({"ok": False, "hist": {"years": []}, "basis": {},
                "fetch_log": [], "growth": {}, "consensus": {},
                "price_history": None})

    try:
        tk = yf.Ticker(ticker)

        def safe(fn, what):
            v = _retry(fn)
            if v is None:
                out["fetch_log"].append(what)
            return v

        info = safe(lambda: tk.info, "company info") or {}
        fast = _retry(lambda: tk.fast_info)
        q_is = safe(lambda: tk.quarterly_income_stmt, "quarterly income stmt")
        a_is = safe(lambda: tk.income_stmt, "annual income statement")
        q_cf = safe(lambda: tk.quarterly_cashflow, "quarterly cash flow")
        a_cf = safe(lambda: tk.cashflow, "annual cash flow statement")
        q_bs = safe(lambda: tk.quarterly_balance_sheet, "quarterly balance sheet")
        a_bs = safe(lambda: tk.balance_sheet, "annual balance sheet")

        out["name"] = info.get("longName") or info.get("shortName") or ticker
        out["sector"] = info.get("sector")
        out["industry"] = info.get("industry")
        out["trade_ccy"] = info.get("currency")
        out["fin_ccy"] = info.get("financialCurrency")
        for src, dest in (("marketCap", "market_cap_yf"),
                          ("fiftyTwoWeekHigh", "week52_high"),
                          ("fiftyTwoWeekLow", "week52_low"),
                          ("dividendYield", "dividend_yield"),
                          ("forwardPE", "forward_pe"),
                          ("payoutRatio", "payout_ratio")):
            if info.get(src) is not None:
                try:
                    out[dest] = float(info[src])
                except (TypeError, ValueError):
                    pass

        def fast_attr(name):
            try:
                v = getattr(fast, name)
                return float(v) if v else None
            except Exception:                               # noqa: BLE001
                return None

        out["price"] = (fast_attr("last_price") or info.get("currentPrice")
                        or info.get("regularMarketPrice"))
        if out["price"] is None:
            hist = _retry(lambda: tk.history(period="5d"))
            if hist is not None and not hist.empty:
                out["price"] = float(hist["Close"].iloc[-1])

        # London and a few other venues quote in minor units (pence).
        if out["trade_ccy"] == "GBp" and out["price"] is not None:
            out["price"] = out["price"] / 100.0
            out["trade_ccy"] = "GBP"
            for k in ("week52_high", "week52_low"):
                if out[k] is not None:
                    out[k] = out[k] / 100.0
            out["basis"]["price"] = "converted from pence (GBp) to GBP"

        # Price quoted in a different currency from the statements: convert
        # the price so market cap and enterprise value stay internally
        # consistent instead of silently mixing two currencies.
        tc, fc = out["trade_ccy"], out["fin_ccy"]
        if tc and fc and tc != fc:
            rate = _fx_rate(tc, fc)
            if rate:
                out["fx_rate"] = rate
                for k in ("price", "week52_high", "week52_low"):
                    if out[k] is not None:
                        out[k] = out[k] * rate
                out["basis"]["fx"] = (f"price converted {tc}->{fc} at "
                                      f"{rate:.4f}")
            else:
                out["fetch_log"].append(f"{tc}->{fc} exchange rate")

        shares = fast_attr("shares") or info.get("sharesOutstanding")
        out["shares"] = float(shares) if shares else None

        bs = q_bs if (q_bs is not None and not getattr(q_bs, "empty", True)) \
            else a_bs
        debt = info.get("totalDebt")
        debt_bs = _row_value(bs, _BS_LABELS["total_debt"])
        if debt is None:
            debt = debt_bs
        if debt is None:
            lt = _row_value(bs, ["Long Term Debt And Capital Lease Obligation",
                                 "Long Term Debt"])
            stb = _row_value(bs, _BS_LABELS["current_debt"])
            debt = (lt + (stb or 0.0)) if lt is not None else None
        out["total_debt"] = debt
        # Yahoo's summary totalDebt sometimes folds in operating leases while
        # the statement row does not. That is a multi-billion swing in EV for
        # any lease-heavy retailer, so record it for the integrity panel.
        if debt is not None and debt_bs is not None and debt_bs > 0:
            gap = abs(debt - debt_bs) / debt_bs
            if gap > 0.15:
                out["basis"]["debt_gap"] = (
                    f"Yahoo summary total debt ({debt / 1e9:,.1f}B) differs "
                    f"from the balance-sheet Total Debt row "
                    f"({debt_bs / 1e9:,.1f}B) by {gap * 100:.0f}% — most "
                    "often capitalised operating leases.")

        cash = info.get("totalCash")
        if cash is None:
            cash = _row_value(bs, _BS_LABELS["cash"])
        out["cash"] = cash
        if debt is not None and cash is not None:
            out["net_debt"] = debt - cash

        for key in ("total_assets", "current_liabilities", "current_debt",
                    "equity"):
            out[key] = _row_value(bs, _BS_LABELS[key])

        def ltm(field, labels, q_df, a_df, info_key=None, absolute=False):
            v = _ltm_sum(q_df, labels)
            if v is not None:
                out["basis"][field] = "LTM (sum of last 4 quarters)"
                return abs(v) if absolute else v
            if info_key and info.get(info_key) is not None:
                try:
                    out["basis"][field] = "trailing (Yahoo summary)"
                    return float(info[info_key])
                except (TypeError, ValueError):
                    pass
            v = _row_value(a_df, labels)
            if v is not None:
                out["basis"][field] = "latest ANNUAL figure (LTM unavailable)"
                return abs(v) if absolute else v
            out["basis"][field] = "missing"
            return None

        out["revenue"] = ltm("revenue", _IS_LABELS["revenue"], q_is, a_is,
                             "totalRevenue")
        out["gross_profit"] = ltm("gross_profit", _IS_LABELS["gross_profit"],
                                  q_is, a_is)
        out["ebitda"] = ltm("ebitda", _IS_LABELS["ebitda"], q_is, a_is,
                            "ebitda")
        out["ebit"] = ltm("ebit", _IS_LABELS["ebit"], q_is, a_is)
        out["net_income"] = ltm("net_income", _IS_LABELS["net_income"],
                                q_is, a_is)
        out["interest"] = ltm("interest", _IS_LABELS["interest"], q_is, a_is,
                              absolute=True)
        out["ocf"] = ltm("ocf", _CF_LABELS["ocf"], q_cf, a_cf,
                         "operatingCashflow")
        out["capex"] = ltm("capex", _CF_LABELS["capex"], q_cf, a_cf,
                           absolute=True)
        out["sbc"] = ltm("sbc", _CF_LABELS["sbc"], q_cf, a_cf, absolute=True)
        out["dep_amort"] = ltm("dep_amort", _CF_LABELS["dep_amort"], q_cf,
                               a_cf, absolute=True)
        if out["ocf"] is not None and out["capex"] is not None:
            out["fcf"] = out["ocf"] - out["capex"]

        if info.get("trailingEps") is not None:
            out["eps"] = float(info["trailingEps"])
            out["basis"]["eps"] = "trailing diluted EPS (Yahoo summary)"
        else:
            v = _ltm_sum(q_is, _IS_LABELS["eps"])
            if v is not None:
                out["eps"] = v
                out["basis"]["eps"] = "LTM (sum of last 4 quarters)"
            elif out["net_income"] is not None and out["shares"]:
                out["eps"] = out["net_income"] / out["shares"]
                out["basis"]["eps"] = "net income / current shares (approx)"

        if info.get("beta") is not None:
            try:
                out["beta"] = float(info["beta"])
            except (TypeError, ValueError):
                pass
        if info.get("bookValue") is not None:
            try:
                out["book_value_ps"] = float(info["bookValue"])
            except (TypeError, ValueError):
                pass

        tax = _ltm_sum(q_is, _IS_LABELS["tax"])
        pretax = _ltm_sum(q_is, _IS_LABELS["pretax"])
        if tax is None or pretax is None or pretax <= 0:
            tax = _row_value(a_is, _IS_LABELS["tax"])
            pretax = _row_value(a_is, _IS_LABELS["pretax"])
        if tax is not None and pretax is not None and pretax > 0:
            out["tax_rate"] = min(max(tax / pretax, 0.0), 0.50)

        # FCFF = OCF + after-tax interest - capex (unlevered firm cash flow)
        if out["fcf"] is not None:
            if out["interest"] is not None and out["tax_rate"] is not None:
                out["fcff"] = (out["ocf"]
                               + out["interest"] * (1.0 - out["tax_rate"])
                               - out["capex"])
                out["basis"]["fcff"] = "OCF + interest x (1 - tax) - capex"
            else:
                out["fcff"] = out["fcf"]
                out["basis"]["fcff"] = ("OCF - capex (interest add-back "
                                        "unavailable — FCFE approximation)")
            # Stock compensation is a real transfer of value to employees that
            # operating cash flow adds straight back. Carry an SBC-charged
            # variant so the user can see what the cash flow looks like once
            # the dilution is paid for.
            if out["sbc"] is not None and out["fcff"] is not None:
                out["fcff_sbc"] = out["fcff"] - out["sbc"]

        # --- invested capital and ROIC -------------------------------------
        op_ic = operating_invested_capital(out["total_assets"], out["cash"],
                                           out["current_liabilities"],
                                           out["current_debt"])
        equity_book = out["equity"]
        if equity_book is None and out["book_value_ps"] and out["shares"]:
            equity_book = out["book_value_ps"] * out["shares"]
        book_ic = None
        if (equity_book is not None and equity_book > 0 and debt is not None
                and cash is not None):
            book_ic = equity_book + debt - cash
            if book_ic <= 0:
                book_ic = None
        if op_ic is not None:
            out["invested_capital"] = op_ic
            out["invested_capital_basis"] = (
                "operating assets: (total assets - cash) - non-interest-"
                "bearing current liabilities")
        elif book_ic is not None:
            out["invested_capital"] = book_ic
            out["invested_capital_basis"] = ("book capital: equity + debt - "
                                             "cash")
        if (out["invested_capital"] and out["ebit"] is not None
                and out["tax_rate"] is not None and out["ebit"] > 0):
            out["roic"] = (out["ebit"] * (1 - out["tax_rate"])
                           / out["invested_capital"])

        if out["ebitda"] and out["ebitda"] > 0 and out["price"] \
                and out["shares"] and out["net_debt"] is not None:
            out["current_ev_ebitda"] = ((out["price"] * out["shares"]
                                         + out["net_debt"]) / out["ebitda"])

        for df in (q_is, q_cf, a_is):
            if df is not None and not getattr(df, "empty", True) \
                    and len(df.columns):
                try:
                    out["ltm_period"] = str(pd.Timestamp(df.columns[0]).date())
                    break
                except Exception:                           # noqa: BLE001
                    continue

        # --- history and growth profiles -----------------------------------
        h = _annual_history(a_is, a_cf, a_bs)
        out["hist"] = h
        tax_hist = out["tax_rate"] if out["tax_rate"] is not None else 0.21
        h["fcff"] = [f + i * (1.0 - tax_hist)
                     if math.isfinite(f) and math.isfinite(i) else f
                     for f, i in zip(h["fcf"], h["interest"])]

        # Append the LTM point so growth is measured to today rather than to a
        # fiscal year that may be up to twelve months stale — the difference
        # between benchmarking Starbucks against its restructuring trough and
        # against the business as it currently trades.
        ltm_map = {"revenue": out["revenue"], "ebitda": out["ebitda"],
                   "ebit": out["ebit"], "net_income": out["net_income"],
                   "eps": out["eps"], "fcf": out["fcf"], "fcff": out["fcff"],
                   "ocf": out["ocf"]}
        out["hist_ltm"] = {}
        for key, val in ltm_map.items():
            series = list(h.get(key) or [])
            if val is not None and math.isfinite(val):
                series = series + [val]
            out["hist_ltm"][key] = series

        from . import engine  # local import keeps engine free of data deps
        out["growth"] = {
            "revenue": engine.growth_profile(out["hist_ltm"]["revenue"],
                                             "revenue"),
            "fcff": engine.growth_profile(out["hist_ltm"]["fcff"], "FCFF"),
            "eps": engine.growth_profile(out["hist_ltm"]["eps"],
                                         "diluted EPS"),
            "ebitda": engine.growth_profile(out["hist_ltm"]["ebitda"],
                                            "EBITDA"),
        }

        out["consensus"] = _consensus(tk, info)
        px = _retry(lambda: tk.history(period="2y"), attempts=1)
        if px is not None and not getattr(px, "empty", True):
            out["price_history"] = px[["Close"]].copy()

        # A ticker is usable only if it can be priced AND sized. Price alone
        # is not enough — every downstream figure needs a share count.
        out["ok"] = out["price"] is not None and out["shares"] is not None
        if not out["ok"] and out["price"] is not None:
            out["fetch_log"].append("shares outstanding")
    except Exception as exc:                                # noqa: BLE001
        out["fetch_log"].append(f"unexpected fetch error: "
                                f"{type(exc).__name__}")
        out["ok"] = False
    return out


def fetch_risk_free() -> float | None:
    """US 10-year Treasury yield via ^TNX, as a decimal. None on failure."""
    try:
        tnx = yf.Ticker("^TNX")
        v = None
        try:
            v = tnx.fast_info.last_price
        except Exception:                                   # noqa: BLE001
            pass
        if not v:
            hist = tnx.history(period="5d")
            if hist is not None and not hist.empty:
                v = float(hist["Close"].iloc[-1])
        if v and 0.0 < float(v) < 25.0:
            return float(v) / 100.0
    except Exception:                                       # noqa: BLE001
        pass
    return None


def statement_age_days(ltm_period):
    if not ltm_period:
        return None
    try:
        return (datetime.date.today()
                - datetime.date.fromisoformat(ltm_period)).days
    except (ValueError, TypeError):
        return None
