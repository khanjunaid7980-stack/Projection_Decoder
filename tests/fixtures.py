"""Offline yfinance-shaped fixtures.

These reproduce the exact structures `yfinance` hands back (row-labelled
statement DataFrames with period-end columns ordered newest-first, plus the
`info` dict and `fast_info` object) so the real fetch/normalisation code path
is exercised without a network call.

The Starbucks fixture uses reported figures from the FY2022-FY2025 Form 10-Ks
and the FY2026 quarterly earnings releases (fiscal year ends late September).
Amounts are in whole dollars, matching yfinance.

Sign conventions match Yahoo's: capex, dividends, buybacks and debt repayments
are negative; interest expense is positive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

M = 1e6


def _frame(rows: dict, periods: list[str]) -> pd.DataFrame:
    """Statement DataFrame: labels x period-end columns, newest first."""
    cols = [pd.Timestamp(p) for p in periods]
    return pd.DataFrame(
        {c: [rows[label][i] for label in rows] for i, c in enumerate(cols)},
        index=list(rows),
    )


# ---------------------------------------------------------------------------
# Starbucks (SBUX)
# ---------------------------------------------------------------------------
# Annual periods, newest first: FY2025, FY2024, FY2023, FY2022
SBUX_ANNUAL_PERIODS = ["2025-09-28", "2024-09-29", "2023-10-01", "2022-10-02"]

SBUX_ANNUAL_IS = {
    "Total Revenue":        [37_200.0, 36_176.2, 35_975.6, 32_250.3],
    "Gross Profit":         [8_400.0, 10_300.0, 10_745.9, 8_653.3],
    "EBITDA":               [4_689.0, 7_022.8, 7_501.2, 6_146.7],
    "Operating Income":     [2_939.0, 5_412.8, 5_870.2, 4_617.7],
    "EBIT":                 [2_939.0, 5_412.8, 5_870.2, 4_617.7],
    "Net Income":           [1_860.0, 3_760.9, 4_124.5, 3_281.6],
    "Diluted EPS":          [1.63, 3.31, 3.58, 2.83],
    "Interest Expense":     [600.0, 562.5, 550.1, 482.9],
    "Pretax Income":        [2_400.0, 4_930.0, 5_411.2, 4_199.3],
    "Tax Provision":        [540.0, 1_169.1, 1_277.2, 948.5],
}

SBUX_ANNUAL_CF = {
    "Operating Cash Flow":            [4_700.0, 6_096.3, 6_008.7, 4_397.3],
    "Capital Expenditure":            [-2_300.0, -2_777.6, -2_333.6, -1_841.2],
    "Depreciation And Amortization":  [1_750.0, 1_610.0, 1_631.0, 1_529.0],
    "Stock Based Compensation":       [400.0, 324.5, 296.6, 269.5],
    "Cash Dividends Paid":            [-2_760.0, -2_578.7, -2_431.8, -2_263.3],
    "Repurchase Of Capital Stock":    [-50.0, -1_268.4, -984.4, -4_013.9],
    "Issuance Of Debt":               [2_000.0, 3_000.0, 1_497.7, 1_497.6],
    "Repayment Of Debt":              [-1_500.0, -1_250.0, -1_000.0, -1_250.0],
}

SBUX_ANNUAL_BS = {
    "Total Assets":              [31_000.0, 31_339.3, 29_445.5, 27_978.4],
    "Stockholders Equity":       [-8_096.6, -7_448.9, -7_995.1, -8_699.0],
    "Current Liabilities":       [10_210.4, 9_760.0, 9_340.0, 9_150.0],
    "Total Debt":                [16_074.8, 16_823.8, 15_366.2, 13_295.7],
    "Long Term Debt":            [14_575.9, 15_573.9, 13_547.6, 13_119.9],
    "Current Debt":              [1_498.9, 1_249.9, 1_818.6, 175.8],
    "Cash And Cash Equivalents": [3_219.8, 3_286.3, 3_551.5, 2_818.4],
    "Cash Cash Equivalents And Short Term Investments":
                                 [3_719.8, 3_711.3, 3_953.0, 3_182.9],
    "Accounts Receivable":       [1_250.0, 1_223.4, 1_184.1, 1_175.5],
    "Ordinary Shares Number":    [1_136.0, 1_135.0, 1_146.7, 1_147.3],
}

# Quarterly periods, newest first: Q3-FY26, Q2-FY26, Q1-FY26, Q4-FY25
SBUX_Q_PERIODS = ["2026-06-28", "2026-03-29", "2025-12-28", "2025-09-28"]

SBUX_Q_IS = {
    "Total Revenue":     [9_300.0, 8_900.0, 9_800.0, 9_600.0],
    "Gross Profit":      [2_800.0, 2_450.0, 2_700.0, 2_350.0],
    "EBITDA":            [1_789.0, 1_400.0, 1_500.0, 1_300.0],
    "Operating Income":  [1_339.0, 950.0, 1_050.0, 850.0],
    "EBIT":              [1_339.0, 950.0, 1_050.0, 850.0],
    "Net Income":        [1_040.0, 560.0, 620.0, 500.0],
    "Diluted EPS":       [0.91, 0.49, 0.55, 0.44],
    "Interest Expense":  [155.0, 155.0, 155.0, 155.0],
    "Pretax Income":     [1_365.0, 735.0, 814.0, 655.0],
    "Tax Provision":     [325.0, 175.0, 194.0, 155.0],
}

SBUX_Q_CF = {
    "Operating Cash Flow":           [1_500.0, 900.0, 1_600.0, 1_400.0],
    "Capital Expenditure":           [-600.0, -500.0, -550.0, -700.0],
    "Depreciation And Amortization": [450.0, 450.0, 450.0, 450.0],
    "Stock Based Compensation":      [105.0, 100.0, 100.0, 100.0],
    "Cash Dividends Paid":           [-705.0, -705.0, -705.0, -700.0],
    "Repurchase Of Capital Stock":   [0.0, 0.0, 0.0, -50.0],
}

SBUX_Q_BS = {
    "Total Assets":              [31_500.0, 31_200.0, 31_400.0, 31_000.0],
    "Stockholders Equity":       [-7_600.0, -7_900.0, -8_000.0, -8_096.6],
    "Current Liabilities":       [10_400.0, 10_300.0, 10_250.0, 10_210.4],
    "Total Debt":                [16_100.0, 16_200.0, 16_050.0, 16_074.8],
    "Long Term Debt":            [14_600.0, 14_700.0, 14_550.0, 14_575.9],
    "Current Debt":              [1_500.0, 1_500.0, 1_500.0, 1_498.9],
    "Cash And Cash Equivalents": [3_400.0, 3_100.0, 3_500.0, 3_219.8],
    "Cash Cash Equivalents And Short Term Investments":
                                 [3_900.0, 3_600.0, 4_000.0, 3_719.8],
    "Accounts Receivable":       [1_280.0, 1_260.0, 1_270.0, 1_250.0],
    "Ordinary Shares Number":    [1_136.0, 1_136.0, 1_136.0, 1_136.0],
}

SBUX_INFO = {
    "longName": "Starbucks Corporation",
    "shortName": "Starbucks Corp",
    "sector": "Consumer Cyclical",
    "industry": "Restaurants",
    "currency": "USD",
    "financialCurrency": "USD",
    "marketCap": 117_121_600_000.0,
    "currentPrice": 103.10,
    "regularMarketPrice": 103.10,
    "sharesOutstanding": 1_136_000_000.0,
    "totalDebt": 16_074_800_000.0,
    "totalCash": 3_719_800_000.0,
    "trailingEps": 2.39,
    "forwardEps": 2.60,
    "beta": 0.95,
    "bookValue": -7.13,
    "fiftyTwoWeekHigh": 112.40,
    "fiftyTwoWeekLow": 71.55,
    "targetMeanPrice": 107.65,
    "numberOfAnalystOpinions": 37,
    "dividendYield": 2.41,
    "trailingPE": 43.14,
    "forwardPE": 39.65,
}


class FakeFastInfo:
    def __init__(self, price, shares, mcap):
        self.last_price = price
        self.shares = shares
        self.market_cap = mcap


class FakeTicker:
    """Stands in for `yfinance.Ticker` with statement-shaped fixtures."""

    def __init__(self, spec: dict):
        self._spec = spec

    @property
    def info(self):
        return dict(self._spec["info"])

    @property
    def fast_info(self):
        info = self._spec["info"]
        return FakeFastInfo(info.get("currentPrice"),
                            info.get("sharesOutstanding"),
                            info.get("marketCap"))

    @property
    def analyst_price_targets(self):
        t = self._spec.get("targets")
        if t is None:
            raise AttributeError("analyst_price_targets")
        return t

    @property
    def growth_estimates(self):
        g = self._spec.get("growth_est")
        if g is None:
            raise AttributeError("growth_estimates")
        return g

    @property
    def earnings_estimate(self):
        e = self._spec.get("earnings_est")
        if e is None:
            raise AttributeError("earnings_estimate")
        return e

    @property
    def revenue_estimate(self):
        r = self._spec.get("revenue_est")
        if r is None:
            raise AttributeError("revenue_estimate")
        return r

    @property
    def income_stmt(self):
        return self._spec["annual_is"]

    @property
    def quarterly_income_stmt(self):
        return self._spec["q_is"]

    @property
    def cashflow(self):
        return self._spec["annual_cf"]

    @property
    def quarterly_cashflow(self):
        return self._spec["q_cf"]

    @property
    def balance_sheet(self):
        return self._spec["annual_bs"]

    @property
    def quarterly_balance_sheet(self):
        return self._spec["q_bs"]

    def history(self, period="1y", **kwargs):
        info = self._spec["info"]
        price = info.get("currentPrice")
        if price is None:
            return pd.DataFrame()
        n = {"5d": 5, "1mo": 22, "1y": 252, "2y": 504}.get(period, 252)
        idx = pd.date_range(end="2026-08-05", periods=n, freq="B")
        # A mean-reverting walk pinned to today's close and kept inside the
        # 52-week band, so the rendered chart is plausible rather than a
        # random drift that wanders far outside the quoted range.
        hi = info.get("fiftyTwoWeekHigh") or price * 1.15
        lo = info.get("fiftyTwoWeekLow") or price * 0.75
        rng = np.random.default_rng(7)
        walk = np.cumsum(rng.normal(0, 0.011, n))
        walk = walk - walk[-1]
        close = np.clip(price * np.exp(walk * 0.6), lo * 0.97, hi * 1.03)
        close[-1] = price
        return pd.DataFrame({"Open": close, "High": close * 1.01,
                             "Low": close * 0.99, "Close": close,
                             "Volume": np.full(n, 8_000_000)}, index=idx)


def _scaled(rows: dict, periods: list[str], scale: float = M) -> pd.DataFrame:
    scaled = {k: [v * scale for v in vals] for k, vals in rows.items()}
    return _frame(scaled, periods)


def sbux_spec() -> dict:
    """Statement set for Starbucks, in whole dollars (EPS left per-share)."""
    a_is = _scaled({k: v for k, v in SBUX_ANNUAL_IS.items()
                    if k != "Diluted EPS"}, SBUX_ANNUAL_PERIODS)
    a_is.loc["Diluted EPS"] = _frame(
        {"Diluted EPS": SBUX_ANNUAL_IS["Diluted EPS"]},
        SBUX_ANNUAL_PERIODS).loc["Diluted EPS"]

    q_is = _scaled({k: v for k, v in SBUX_Q_IS.items()
                    if k != "Diluted EPS"}, SBUX_Q_PERIODS)
    q_is.loc["Diluted EPS"] = _frame(
        {"Diluted EPS": SBUX_Q_IS["Diluted EPS"]},
        SBUX_Q_PERIODS).loc["Diluted EPS"]

    a_bs = _scaled({k: v for k, v in SBUX_ANNUAL_BS.items()
                    if k != "Ordinary Shares Number"}, SBUX_ANNUAL_PERIODS)
    a_bs.loc["Ordinary Shares Number"] = _frame(
        {"Ordinary Shares Number":
         [v * M for v in SBUX_ANNUAL_BS["Ordinary Shares Number"]]},
        SBUX_ANNUAL_PERIODS).loc["Ordinary Shares Number"]

    q_bs = _scaled({k: v for k, v in SBUX_Q_BS.items()
                    if k != "Ordinary Shares Number"}, SBUX_Q_PERIODS)
    q_bs.loc["Ordinary Shares Number"] = _frame(
        {"Ordinary Shares Number":
         [v * M for v in SBUX_Q_BS["Ordinary Shares Number"]]},
        SBUX_Q_PERIODS).loc["Ordinary Shares Number"]

    # Sell-side consensus, shaped the way yfinance returns it.
    targets = {"current": 103.10, "low": 87.0, "high": 122.0,
               "mean": 107.65, "median": 107.0}
    growth_est = pd.DataFrame(
        {"stockTrend": [0.088, 0.112, 0.095], "indexTrend": [0.09, 0.10, 0.10]},
        index=["0y", "+1y", "+5y"])
    earnings_est = pd.DataFrame(
        {"avg": [2.60, 2.85], "low": [2.21, 2.40], "high": [2.78, 3.20],
         "growth": [0.088, 0.096], "numberOfAnalysts": [32, 30]},
        index=["0y", "+1y"])
    revenue_est = pd.DataFrame(
        {"avg": [37.9e9, 39.6e9], "growth": [0.028, 0.045]},
        index=["0y", "+1y"])

    return {
        "info": SBUX_INFO,
        "targets": targets,
        "growth_est": growth_est,
        "earnings_est": earnings_est,
        "revenue_est": revenue_est,
        "annual_is": a_is,
        "q_is": q_is,
        "annual_cf": _scaled(SBUX_ANNUAL_CF, SBUX_ANNUAL_PERIODS),
        "q_cf": _scaled(SBUX_Q_CF, SBUX_Q_PERIODS),
        "annual_bs": a_bs,
        "q_bs": q_bs,
    }


# ---------------------------------------------------------------------------
# Adversarial fixtures — the shapes that break naive tooling
# ---------------------------------------------------------------------------
def empty_spec() -> dict:
    """Unknown ticker: yfinance returns empty frames and a bare info dict."""
    empty = pd.DataFrame()
    return {"info": {}, "annual_is": empty, "q_is": empty, "annual_cf": empty,
            "q_cf": empty, "annual_bs": empty, "q_bs": empty}


def loss_maker_spec() -> dict:
    """Negative FCF, negative EPS, negative equity, no EBITDA row."""
    periods = ["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"]
    a_is = _scaled({
        "Total Revenue":     [4_000.0, 3_200.0, 2_400.0, 1_500.0],
        "Gross Profit":      [800.0, 600.0, 400.0, 200.0],
        "Operating Income":  [-900.0, -1_100.0, -1_300.0, -1_000.0],
        "EBIT":              [-900.0, -1_100.0, -1_300.0, -1_000.0],
        "Net Income":        [-1_000.0, -1_200.0, -1_400.0, -1_050.0],
        "Interest Expense":  [120.0, 110.0, 95.0, 80.0],
        "Pretax Income":     [-1_010.0, -1_210.0, -1_410.0, -1_060.0],
        "Tax Provision":     [-10.0, -10.0, -10.0, -10.0],
    }, periods)
    a_is.loc["Diluted EPS"] = _frame(
        {"Diluted EPS": [-2.10, -2.60, -3.10, -2.40]}, periods
    ).loc["Diluted EPS"]
    a_bs = _scaled({
        "Total Assets":              [5_000.0, 5_200.0, 5_400.0, 5_000.0],
        "Stockholders Equity":       [-500.0, 200.0, 900.0, 1_800.0],
        "Current Liabilities":       [1_400.0, 1_200.0, 1_050.0, 900.0],
        "Total Debt":                [3_000.0, 2_600.0, 2_200.0, 1_500.0],
        "Cash And Cash Equivalents": [700.0, 1_100.0, 1_600.0, 2_100.0],
        "Cash Cash Equivalents And Short Term Investments":
                                     [700.0, 1_100.0, 1_600.0, 2_100.0],
        "Accounts Receivable":       [500.0, 380.0, 260.0, 150.0],
    }, periods)
    a_bs.loc["Ordinary Shares Number"] = _frame(
        {"Ordinary Shares Number": [v * M for v in [480.0, 470.0, 455.0, 440.0]]},
        periods).loc["Ordinary Shares Number"]
    return {
        "info": {"longName": "Cash Burner Inc", "sector": "Technology",
                 "currency": "USD", "financialCurrency": "USD",
                 "marketCap": 9_600_000_000.0, "currentPrice": 20.0,
                 "sharesOutstanding": 480_000_000.0,
                 "totalDebt": 3_000_000_000.0, "totalCash": 700_000_000.0,
                 "trailingEps": -2.10, "beta": 2.4, "bookValue": -1.04},
        "annual_is": a_is, "q_is": pd.DataFrame(),
        "annual_cf": _scaled({
            "Operating Cash Flow":  [-400.0, -650.0, -900.0, -700.0],
            "Capital Expenditure":  [-350.0, -400.0, -420.0, -300.0],
            "Stock Based Compensation": [500.0, 450.0, 400.0, 300.0],
        }, periods),
        "q_cf": pd.DataFrame(),
        "annual_bs": a_bs, "q_bs": pd.DataFrame(),
    }


def foreign_spec() -> dict:
    """London listing: price quoted in pence, statements in GBP."""
    periods = ["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"]
    a_is = _scaled({
        "Total Revenue":    [12_000.0, 11_200.0, 10_500.0, 9_800.0],
        "Gross Profit":     [4_800.0, 4_400.0, 4_100.0, 3_800.0],
        "EBITDA":           [2_400.0, 2_240.0, 2_100.0, 1_960.0],
        "Operating Income": [1_800.0, 1_680.0, 1_575.0, 1_470.0],
        "EBIT":             [1_800.0, 1_680.0, 1_575.0, 1_470.0],
        "Net Income":       [1_200.0, 1_120.0, 1_050.0, 980.0],
        "Interest Expense": [150.0, 140.0, 130.0, 120.0],
        "Pretax Income":    [1_600.0, 1_490.0, 1_400.0, 1_310.0],
        "Tax Provision":    [400.0, 370.0, 350.0, 330.0],
    }, periods)
    a_is.loc["Diluted EPS"] = _frame(
        {"Diluted EPS": [1.20, 1.12, 1.05, 0.98]}, periods).loc["Diluted EPS"]
    a_bs = _scaled({
        "Total Assets":              [20_000.0, 19_000.0, 18_000.0, 17_000.0],
        "Stockholders Equity":       [8_000.0, 7_500.0, 7_000.0, 6_500.0],
        "Current Liabilities":       [5_000.0, 4_800.0, 4_600.0, 4_400.0],
        "Total Debt":                [4_000.0, 3_900.0, 3_800.0, 3_700.0],
        "Cash And Cash Equivalents": [1_500.0, 1_400.0, 1_300.0, 1_200.0],
        "Cash Cash Equivalents And Short Term Investments":
                                     [1_500.0, 1_400.0, 1_300.0, 1_200.0],
    }, periods)
    a_bs.loc["Ordinary Shares Number"] = _frame(
        {"Ordinary Shares Number":
         [v * M for v in [1_000.0, 1_000.0, 1_000.0, 1_000.0]]},
        periods).loc["Ordinary Shares Number"]
    return {
        "info": {"longName": "Britannia Industries PLC", "sector": "Industrials",
                 "currency": "GBp", "financialCurrency": "GBP",
                 "marketCap": 18_000_000_000.0, "currentPrice": 1_800.0,
                 "sharesOutstanding": 1_000_000_000.0,
                 "totalDebt": 4_000_000_000.0, "totalCash": 1_500_000_000.0,
                 "trailingEps": 1.20, "beta": 1.1, "bookValue": 8.0},
        "annual_is": a_is, "q_is": pd.DataFrame(),
        "annual_cf": _scaled({
            "Operating Cash Flow": [2_000.0, 1_900.0, 1_800.0, 1_700.0],
            "Capital Expenditure": [-800.0, -760.0, -720.0, -680.0],
        }, periods),
        "q_cf": pd.DataFrame(), "annual_bs": a_bs, "q_bs": pd.DataFrame(),
    }


def bank_spec() -> dict:
    """A lender: healthy statements, but a sector where FCFF/EV is meaningless.

    Deposits and borrowings are the raw material of the business rather than
    financing, so "enterprise value" and "free cash flow to the firm" have no
    economic content. The app must say so rather than quietly producing a
    number.
    """
    periods = ["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"]
    a_is = _scaled({
        "Total Revenue":    [48_000.0, 45_000.0, 42_000.0, 39_000.0],
        "Operating Income": [18_000.0, 17_000.0, 15_500.0, 14_000.0],
        "EBIT":             [18_000.0, 17_000.0, 15_500.0, 14_000.0],
        "Net Income":       [13_500.0, 12_800.0, 11_600.0, 10_500.0],
        "Interest Expense": [22_000.0, 20_000.0, 16_000.0, 8_000.0],
        "Pretax Income":    [17_500.0, 16_600.0, 15_100.0, 13_600.0],
        "Tax Provision":    [4_000.0, 3_800.0, 3_500.0, 3_100.0],
    }, periods)
    a_is.loc["Diluted EPS"] = _frame(
        {"Diluted EPS": [5.40, 5.02, 4.45, 3.95]}, periods).loc["Diluted EPS"]
    a_bs = _scaled({
        "Total Assets":              [620_000.0, 590_000.0, 560_000.0, 540_000.0],
        "Stockholders Equity":       [58_000.0, 55_000.0, 52_000.0, 49_000.0],
        "Current Liabilities":       [180_000.0, 170_000.0, 160_000.0, 155_000.0],
        "Total Debt":                [190_000.0, 180_000.0, 172_000.0, 165_000.0],
        "Cash And Cash Equivalents": [95_000.0, 90_000.0, 86_000.0, 82_000.0],
        "Cash Cash Equivalents And Short Term Investments":
                                     [95_000.0, 90_000.0, 86_000.0, 82_000.0],
    }, periods)
    a_bs.loc["Ordinary Shares Number"] = _frame(
        {"Ordinary Shares Number":
         [v * M for v in [2_500.0, 2_550.0, 2_600.0, 2_650.0]]},
        periods).loc["Ordinary Shares Number"]
    return {
        "info": {"longName": "Meridian Financial Group",
                 "sector": "Financial Services", "industry": "Banks",
                 "currency": "USD", "financialCurrency": "USD",
                 "marketCap": 150_000_000_000.0, "currentPrice": 60.0,
                 "sharesOutstanding": 2_500_000_000.0,
                 "totalDebt": 190_000_000_000.0,
                 "totalCash": 95_000_000_000.0,
                 "trailingEps": 5.40, "beta": 1.15, "bookValue": 23.2},
        "annual_is": a_is, "q_is": pd.DataFrame(),
        "annual_cf": _scaled({
            "Operating Cash Flow": [20_000.0, 18_500.0, 17_000.0, 15_500.0],
            "Capital Expenditure": [-2_500.0, -2_400.0, -2_300.0, -2_200.0],
        }, periods),
        "q_cf": pd.DataFrame(), "annual_bs": a_bs, "q_bs": pd.DataFrame(),
    }


SPECS = {
    "SBUX": sbux_spec,
    "NODATA": empty_spec,
    "BURN": loss_maker_spec,
    "BRIT.L": foreign_spec,
    "BANK": bank_spec,
}


def install(monkeypatch_target):
    """Point a module's `yf.Ticker` at the fixtures."""
    def _ticker(symbol, *args, **kwargs):
        spec_fn = SPECS.get(str(symbol).upper())
        if spec_fn is None:
            return FakeTicker(empty_spec())
        return FakeTicker(spec_fn())
    monkeypatch_target.Ticker = _ticker
