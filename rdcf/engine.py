"""Valuation engine — pure math, no I/O.

Every function here is deterministic and free of Streamlit, yfinance and
network access, so the whole thing is unit-testable in milliseconds.

Reverse-DCF architecture. All three methods solve for the constant growth
rate that makes today's traded value exactly repay the investor their
required return, so the three answers are directly comparable:

  Method 1  FCFF (OCF + after-tax interest - capex) vs enterprise value,
            discounted at WACC, Gordon-growth terminal value.
  Method 2  Diluted EPS vs share price, discounted at the CAPM cost of
            equity, exiting at a fundamentally-derived terminal P/E.
  Method 3  FCFF stream plus an exit-multiple terminal value
            (multiple x year-N EBITDA) vs enterprise value, at WACC.
"""

from __future__ import annotations

import math

import numpy as np

# --- solver / model bounds -------------------------------------------------
G_LO, G_HI = -0.50, 1.50        # bisection search range for implied growth
BISECT_ITERS = 80               # 80 halvings of a 2.0-wide bracket is ~1e-24
MIN_SPREAD = 0.0025             # minimum (discount rate - TGR) for Gordon TV
TERMINAL_PE_CAP = 35.0
TERMINAL_PE_FLOOR = 5.0
COE_FLOOR, COE_CAP = 0.06, 0.20
WACC_FLOOR, WACC_CAP = 0.05, 0.18
ERP = 0.055                     # equity risk premium
TGR_SOFT_CAP = 0.035            # warn (don't block) above long-run nominal GDP

METHOD_NAMES = {"fcf": "FCFF-Based", "eps": "Earnings-Based",
                "ebitda": "EV/EBITDA Exit"}
METHOD_COLORS = {"fcf": "#2563eb", "eps": "#d97706", "ebitda": "#059669"}


# ---------------------------------------------------------------------------
# Present-value primitives
# ---------------------------------------------------------------------------
def pv_growing_stream(base, g, disc, years):
    """PV of base*(1+g)^t for t=1..N discounted at `disc` (closed form)."""
    x = (1.0 + g) / (1.0 + disc)
    near_one = np.abs(1.0 - x) < 1e-10
    denom = np.where(near_one, 1.0, 1.0 - x)
    series = np.where(near_one, float(years), x * (1.0 - x ** years) / denom)
    return base * series


def pv_fcf_total(fcf0, g, wacc, tgr, years):
    """PV of an N-year FCFF stream plus a Gordon-growth terminal value."""
    stream = pv_growing_stream(fcf0, g, wacc, years)
    tv = fcf0 * (1.0 + g) ** years * (1.0 + tgr) / (wacc - tgr)
    return stream + tv / (1.0 + wacc) ** years


def terminal_value_share(fcf0, g, wacc, tgr, years):
    """Fraction of total PV that sits in the terminal value.

    The single most important honesty check on any DCF: a valuation with 85%
    of its value beyond the forecast horizon is an assertion about the
    terminal assumptions, not about the forecast.
    """
    if fcf0 is None or fcf0 <= 0 or g is None or wacc - tgr < MIN_SPREAD:
        return None
    total = float(pv_fcf_total(fcf0, g, wacc, tgr, years))
    if not math.isfinite(total) or total <= 0:
        return None
    tv = (fcf0 * (1.0 + g) ** years * (1.0 + tgr) / (wacc - tgr)
          / (1.0 + wacc) ** years)
    return float(tv / total)


def implied_terminal_multiple(fcf0, ebitda0, g, wacc, tgr, years):
    """EV/EBITDA the Gordon terminal value implies at the end of the forecast.

    Methods 1 and 3 close the valuation in different currencies — one with a
    perpetuity growth rate, the other with an exit multiple — and can
    therefore disagree sharply without either being wrong. Translating the
    Gordon terminal into the multiple it corresponds to puts both assumptions
    on the same axis, which is usually where the disagreement turns out to
    live.
    """
    if (fcf0 is None or fcf0 <= 0 or ebitda0 is None or ebitda0 <= 0
            or g is None or wacc - tgr < MIN_SPREAD):
        return None
    fcf_n = fcf0 * (1.0 + g) ** years
    tv = fcf_n * (1.0 + tgr) / (wacc - tgr)
    ebitda_n = ebitda0 * (1.0 + g) ** years
    if ebitda_n <= 0 or not math.isfinite(tv):
        return None
    return float(tv / ebitda_n)


def sustainable_payout(tgr, roic):
    """Payout ratio implied by the reinvestment identity g = ROIC x (1-payout).

    A company growing at `tgr` forever while earning `roic` on new capital
    can only distribute what it does not need to reinvest. Falls back to 1.0
    (full distribution) when ROIC is unknown or non-binding.
    """
    if roic is None or not math.isfinite(roic) or roic <= 0:
        return 1.0
    if tgr <= 0:
        return 1.0
    return float(min(max(1.0 - tgr / roic, 0.0), 1.0))


def terminal_pe(coe, tgr, payout=1.0):
    """Fundamental exit P/E = payout / (CoE - TGR), bounded to a sane range."""
    spread = coe - tgr
    if spread <= 1e-9:
        return TERMINAL_PE_CAP
    raw = payout / spread
    return float(min(max(raw, TERMINAL_PE_FLOOR), TERMINAL_PE_CAP))


def pv_eps_with_pe(eps0, g, coe, pe, years):
    """PV per share of an N-year EPS stream exiting at an explicit P/E."""
    stream = pv_growing_stream(eps0, g, coe, years)
    tv = eps0 * (1.0 + g) ** years * pe
    return stream + tv / (1.0 + coe) ** years


def pv_eps_total(eps0, g, coe, tgr, years, payout=1.0):
    """PV per share of an N-year EPS stream plus a fundamental terminal P/E."""
    spread = coe - tgr
    raw = np.where(spread > 1e-9, payout / np.maximum(spread, 1e-9),
                   TERMINAL_PE_CAP)
    pe = np.clip(raw, TERMINAL_PE_FLOOR, TERMINAL_PE_CAP)
    return pv_eps_with_pe(eps0, g, coe, pe, years)


def pv_exit_total(fcf0, ebitda0, exit_multiple, g, wacc, years):
    """PV of an interim FCFF stream plus a discounted exit-multiple terminal
    value (exit_multiple x year-N EBITDA). Both grow at the same rate g, so
    the solved growth earns the investor WACC — return-consistent with the
    other methods. fcf0 may be None/0 (terminal-only variant)."""
    base = fcf0 if fcf0 is not None else 0.0
    stream = pv_growing_stream(base, g, wacc, years) if np.any(base) else 0.0
    tv = exit_multiple * ebitda0 * (1.0 + g) ** years
    return stream + tv / (1.0 + wacc) ** years


# ---------------------------------------------------------------------------
# Root finding
# ---------------------------------------------------------------------------
def bisect_growth(pv_func, target, lo=G_LO, hi=G_HI, iters=BISECT_ITERS):
    """Bisection on a monotonically increasing pv_func. None if unbracketed."""
    try:
        f_lo = pv_func(lo) - target
        f_hi = pv_func(hi) - target
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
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


def solve_implied_eps_growth(price, eps0, coe, tgr, years, payout=1.0):
    if price is None or eps0 is None or eps0 <= 0 or price <= 0:
        return None
    return bisect_growth(
        lambda g: float(pv_eps_total(eps0, g, coe, tgr, years, payout)), price)


def solve_implied_exit_growth(ev, ebitda0, exit_multiple, fcf0, wacc, years):
    """Method 3: growth of the business (FCFF and EBITDA together) such that
    interim FCFF plus the discounted exit proceeds repay today's EV at WACC."""
    if (ev is None or ev <= 0 or ebitda0 is None or ebitda0 <= 0
            or exit_multiple is None or exit_multiple <= 0
            or wacc is None or wacc <= 0):
        return None
    base = fcf0 if (fcf0 is not None and fcf0 > 0) else None
    return bisect_growth(
        lambda g: float(pv_exit_total(base, ebitda0, exit_multiple, g, wacc,
                                      years)), ev)


def breakeven_ebitda_cagr(ev, exit_multiple, ebitda0, years):
    """Diagnostic only: EBITDA CAGR at which the UNDISCOUNTED exit EV merely
    equals today's EV — i.e. the growth needed to earn a 0% return."""
    if (ev is None or ebitda0 is None or ebitda0 <= 0
            or exit_multiple is None or exit_multiple <= 0):
        return None
    ratio = (ev / exit_multiple) / ebitda0
    if ratio <= 0:
        return None
    return ratio ** (1.0 / years) - 1.0


def solve_growth_for_target_pe(target_pe, coe, terminal_pe_x, years):
    """EPS growth such that the PV of $1 of EPS exiting at terminal_pe = target_pe."""
    if (target_pe is None or target_pe <= 0
            or terminal_pe_x is None or terminal_pe_x <= 0):
        return None
    return bisect_growth(
        lambda g: float(pv_eps_with_pe(1.0, g, coe, terminal_pe_x, years)),
        target_pe)


def forward_dcf_price(fcf0, g, wacc, tgr, years, net_debt, shares):
    """Standard (forward) DCF share price from an assumed FCFF growth rate."""
    if (fcf0 is None or fcf0 <= 0 or wacc is None or wacc <= 0
            or wacc - tgr < MIN_SPREAD or shares is None or shares <= 0):
        return float("nan")
    ev = float(pv_fcf_total(fcf0, g, wacc, tgr, years))
    if not math.isfinite(ev):
        return float("nan")
    return max(ev - net_debt, 0.0) / shares


def implied_irr(fcf0, g, ev, tgr, years, lo=0.02, hi=0.60, iters=BISECT_ITERS):
    """Discount rate at which a given growth path exactly repays today's EV.

    This is the enterprise IRR an investor earns if the growth assumption is
    realised — the natural companion to the reverse-DCF growth answer.
    """
    if fcf0 is None or fcf0 <= 0 or ev is None or ev <= 0:
        return None

    def pv_at(r):
        if r - tgr < MIN_SPREAD:
            return float("inf")
        return float(pv_fcf_total(fcf0, g, r, tgr, years))

    # PV falls as the discount rate rises: bisect on the decreasing function.
    f_lo, f_hi = pv_at(lo) - ev, pv_at(hi) - ev
    if not math.isfinite(f_hi) or f_lo < 0 or f_hi > 0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if pv_at(mid) - ev > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
def _vector_bisect(f, n, valid):
    """Vectorized bisection: every Monte Carlo trial solved simultaneously."""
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
    g = np.where(valid, g, np.nan)
    return g


def draw_samples(fcf0, eps0, wacc, coe, tgr, exit_multiple, n, rng,
                 rate_sigma=0.010, fcf_sigma=0.10, eps_sigma=0.08,
                 mult_sigma=0.20):
    """Pre-generate every random parameter vector for the Monte Carlo.

    A single rate shock moves WACC and cost of equity together (they share
    the same underlying rate and beta uncertainty). Cash-flow bases are drawn
    lognormally so a base can never go negative through sampling alone, which
    would otherwise silently censor the left tail. The exit multiple is drawn
    lognormally around the chosen multiple — symmetric in ratio terms rather
    than the old triangular draw, which was skewed by construction and pushed
    the EV/EBITDA median off its own point estimate.
    """
    shock = rng.normal(0.0, rate_sigma, n)
    wacc_s = np.clip(wacc + shock, 0.02, 0.35)
    coe_s = np.clip(coe + shock, 0.02, 0.40)
    tgr_s = rng.uniform(max(0.0, tgr - 0.010), tgr + 0.010, n)

    def lognormal_about(base, sigma):
        if not base:
            return np.full(n, np.nan)
        s = math.sqrt(math.log(1.0 + sigma ** 2))
        return abs(base) * np.exp(rng.normal(-0.5 * s ** 2, s, n)) * np.sign(base)

    fcf_s = lognormal_about(fcf0, fcf_sigma)
    eps_s = lognormal_about(eps0, eps_sigma)
    mult_s = (lognormal_about(exit_multiple, mult_sigma)
              if exit_multiple else np.full(n, np.nan))
    return {"wacc": wacc_s, "coe": coe_s, "tgr": tgr_s, "fcf": fcf_s,
            "eps": eps_s, "mult": mult_s}


def solve_mc(s, ev, price, ebitda0, years, payout=1.0):
    """Reverse-solve all three methods for every trial, fully vectorized."""
    n = s["wacc"].size
    spread_ok = (s["wacc"] - s["tgr"]) >= MIN_SPREAD

    valid1 = spread_ok & np.isfinite(s["fcf"]) & (s["fcf"] > 0)
    g1 = _vector_bisect(
        lambda g: pv_fcf_total(s["fcf"], g, s["wacc"], s["tgr"], years) - ev,
        n, valid1)

    valid2 = np.isfinite(s["eps"]) & (s["eps"] > 0)
    g2 = _vector_bisect(
        lambda g: pv_eps_total(s["eps"], g, s["coe"], s["tgr"], years,
                               payout) - price, n, valid2)

    if ebitda0 is not None and ebitda0 > 0 and np.isfinite(s["mult"]).any():
        stream_base = np.where(np.isfinite(s["fcf"]) & (s["fcf"] > 0),
                               s["fcf"], 0.0)
        valid3 = np.isfinite(s["mult"]) & (s["mult"] > 0)
        g3 = _vector_bisect(
            lambda g: pv_exit_total(stream_base, ebitda0, s["mult"], g,
                                    s["wacc"], years) - ev, n, valid3)
    else:
        g3 = np.full(n, np.nan)

    return {"fcf": g1, "eps": g2, "ebitda": g3}


def mc_stats(arr):
    """Percentiles, mean/std, growth buckets and convergence for one method."""
    ok = arr[np.isfinite(arr)]
    if ok.size == 0:
        return None
    p = np.percentile(ok, [10, 25, 50, 75, 90])
    return {
        "p10": float(p[0]), "p25": float(p[1]), "p50": float(p[2]),
        "p75": float(p[3]), "p90": float(p[4]),
        "mean": float(ok.mean()), "std": float(ok.std()),
        "buckets": {
            "aggressive": float(np.mean(ok > 0.15)),
            "achievable": float(np.mean((ok > 0.08) & (ok <= 0.15))),
            "modest": float(np.mean((ok >= 0.0) & (ok <= 0.08))),
            "decline": float(np.mean(ok < 0.0)),
        },
        "converged": int(ok.size), "total": int(arr.size),
    }


# ---------------------------------------------------------------------------
# Growth-history statistics
# ---------------------------------------------------------------------------
def series_cagr(vals, k):
    """CAGR over the last k intervals of an oldest->newest series.

    Anchors on the most recent *finite* observation rather than the last slot,
    so one missing trailing year no longer blanks the whole row.
    """
    if vals is None:
        return None
    finite = [(i, v) for i, v in enumerate(vals)
              if v is not None and math.isfinite(v)]
    if len(finite) < 2:
        return None
    end_i, end_v = finite[-1]
    start_i = end_i - k
    if start_i < 0:
        return None
    start_v = next((v for i, v in finite if i == start_i), None)
    if start_v is None or start_v <= 0 or end_v <= 0:
        return None
    return (end_v / start_v) ** (1.0 / k) - 1.0


def endpoint_cagr(vals):
    """CAGR between the first and last finite points, plus the span in years."""
    if not vals:
        return None, None
    finite = [(i, v) for i, v in enumerate(vals)
              if v is not None and math.isfinite(v)]
    if len(finite) < 2:
        return None, None
    (i0, a), (i1, b) = finite[0], finite[-1]
    span = i1 - i0
    if span < 1 or a <= 0 or b <= 0:
        return None, (span if span >= 1 else None)
    return (b / a) ** (1.0 / span) - 1.0, span


def trend_growth(vals):
    """Log-linear regression growth rate across every finite observation.

    Used as a *stability diagnostic*, not as the headline baseline. Fitting
    log(value) against time uses every observation, so comparing it with the
    endpoint CAGR reveals whether a series grew smoothly or lurched. With the
    four or five fiscal years Yahoo provides free, a single trough year
    carries enough leverage to drag the regression well past the endpoint
    figure, so it is reported alongside rather than in place of it.
    Requires all-positive values (a log-linear trend is undefined otherwise).
    """
    if not vals:
        return None
    pts = [(i, v) for i, v in enumerate(vals)
           if v is not None and math.isfinite(v) and v > 0]
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.log(np.array([p[1] for p in pts], dtype=float))
    slope = np.polyfit(x, y, 1)[0]
    g = float(np.exp(slope) - 1.0)
    return g if math.isfinite(g) else None


def growth_profile(vals, label):
    """Everything we can honestly say about how a series has grown.

    The `baseline` — the number the app benchmarks implied growth against —
    is the compound rate between the first and last observations, where the
    last observation is the trailing-twelve-month figure rather than a fiscal
    year that may be nearly a year stale. That staleness was the real
    distortion: measuring Starbucks to its FY25 restructuring trough scores
    EPS at -16.8% a year, while measuring to the LTM it has already
    recovered to gives -4.1%.

    The regression trend rides along as a stability diagnostic. When the two
    disagree materially the series moved in a line rather than a curve, and
    the caller surfaces that instead of silently picking a winner.
    """
    ep, span = endpoint_cagr(vals)
    tr = trend_growth(vals)
    n = sum(1 for v in (vals or [])
            if v is not None and math.isfinite(v) and v > 0)
    divergence = (abs(tr - ep) if tr is not None and ep is not None else None)
    return {"label": label, "endpoint": ep, "trend": tr, "span": span,
            "n": n, "baseline": ep, "method": "CAGR to LTM",
            "divergence": divergence}


def classify_signal(implied, baseline, band=0.03):
    if implied is None:
        return None
    if baseline is None:
        return "NO BASELINE"
    diff = implied - baseline
    if diff > band:
        return "PRICED FOR OUTPERFORMANCE"
    if diff < -band:
        return "PRICED FOR DECLINE"
    return "FAIRLY ANCHORED"


VERDICT_MEANING = {
    "PRICED FOR OUTPERFORMANCE":
        "the market is paying for growth meaningfully above what the company "
        "has delivered — the burden of proof is on the bulls",
    "FAIRLY ANCHORED":
        "expectations embedded in the price are roughly in line with the "
        "company's demonstrated track record",
    "PRICED FOR DECLINE":
        "the market is pricing in growth well below the historical run-rate "
        "— the company only has to avoid deterioration for today's price to "
        "look cheap",
}
