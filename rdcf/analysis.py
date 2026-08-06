"""Analysis orchestration — cost of capital, base normalisation, the reverse
DCF itself, Monte Carlo, sensitivity grids and the signal layer.

Pure computation: takes a bundle plus scalar assumptions, returns numbers.
No Streamlit, no network.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import engine as E

MC_SEED = 20240613              # fixed seed -> reproducible and cache-friendly


# ---------------------------------------------------------------------------
# Cost of capital
# ---------------------------------------------------------------------------
def cost_of_capital(price, shares, bundle, rf, erp=E.ERP):
    """CAPM cost of equity and a genuine WACC = E/V*CoE + D/V*Kd*(1-tax)."""
    beta_raw = bundle.get("beta")
    beta = beta_raw if beta_raw is not None else 1.0
    coe = min(max(rf + beta * erp, E.COE_FLOOR), E.COE_CAP)

    mcap = (price or 0.0) * (shares or 0.0)
    debt = bundle.get("total_debt")
    if debt is None and bundle.get("net_debt") is not None:
        debt = max(bundle["net_debt"], 0.0)

    interest = bundle.get("interest")
    if interest and debt and debt > 0:
        kd = min(max(interest / debt, rf * 0.8), rf + 0.10)
        kd_basis = "interest expense / total debt"
    else:
        kd = rf + 0.015
        kd_basis = "estimated as risk-free + 1.5%"

    tax = bundle.get("tax_rate")
    tax_for_wacc = tax if tax is not None else 0.21

    if mcap > 0 and debt is not None and debt >= 0 and mcap + debt > 0:
        raw = (mcap * coe + debt * kd * (1 - tax_for_wacc)) / (mcap + debt)
        d_v = debt / (mcap + debt)
    else:
        raw, d_v = coe, 0.0
    wacc = min(max(raw, E.WACC_FLOOR), E.WACC_CAP)
    return {"coe": coe, "kd": kd, "kd_basis": kd_basis, "d_v": d_v,
            "wacc_raw": raw, "wacc": wacc, "beta": beta,
            "beta_assumed": beta_raw is None, "rf": rf,
            "tax_for_wacc": tax_for_wacc}


# ---------------------------------------------------------------------------
# Base-year normalisation
# ---------------------------------------------------------------------------
def normalise_base(bundle, metric="fcff"):
    """Margin-normalised base cash flow.

    A reverse DCF is only as good as its starting cash flow. Anchoring on one
    trailing year hands the whole answer to whatever happened to be going on
    that year — a restructuring, a strike, a tax settlement, a pull-forward.
    Rebasing on the median margin the business has actually earned, applied to
    current revenue, gives a base that reflects the franchise instead of the
    accident.
    """
    hist = bundle.get("hist_ltm") or {}
    revenue = bundle.get("revenue")
    series = hist.get(metric) or []
    rev_series = hist.get("revenue") or []
    ltm = bundle.get(metric)

    margins = [v / r for v, r in zip(series, rev_series)
               if v is not None and r is not None and math.isfinite(v)
               and math.isfinite(r) and r > 0]
    if len(margins) < 3 or not revenue or revenue <= 0:
        return {"available": False, "ltm": ltm, "normalised": None,
                "median_margin": None, "ltm_margin": None, "deviation": None,
                "n": len(margins)}

    med = float(np.median(margins))
    normalised = med * revenue
    ltm_margin = (ltm / revenue) if ltm is not None and revenue else None
    deviation = ((ltm_margin - med) / abs(med)
                 if ltm_margin is not None and med not in (0, None)
                 and abs(med) > 1e-9 else None)
    return {"available": True, "ltm": ltm, "normalised": normalised,
            "median_margin": med, "ltm_margin": ltm_margin,
            "deviation": deviation, "n": len(margins),
            "margins": margins}


# ---------------------------------------------------------------------------
# Consensus weighting
# ---------------------------------------------------------------------------
def consensus_weights(fcf_raw, ocf, net_income):
    """Method weights driven by FCF sign and cash-conversion quality."""
    ratio = (ocf / net_income) if (ocf is not None and net_income is not None
                                   and net_income > 0) else None
    if fcf_raw is not None and fcf_raw <= 0:
        return ({"fcf": 0.0, "eps": 0.5, "ebitda": 0.5},
                "LTM FCF is negative — FCFF method excluded from consensus",
                ratio)
    if ratio is not None and ratio > 0.9:
        return ({"fcf": 0.5, "eps": 0.3, "ebitda": 0.2},
                "high cash conversion (OCF/NI > 0.9) — FCFF method weighted up",
                ratio)
    if ratio is not None and ratio < 0.8:
        return ({"fcf": 0.25, "eps": 0.5, "ebitda": 0.25},
                "weak cash conversion (OCF/NI < 0.8) — FCFF method weighted "
                "down", ratio)
    return ({"fcf": 0.4, "eps": 0.35, "ebitda": 0.25},
            "moderate / unknown cash conversion — balanced weights", ratio)


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------
def run_analysis(price, shares, net_debt, fcf0, eps0, ebitda0, revenue,
                 ocf, net_income, fcf_raw, wacc, coe, tgr, years,
                 exit_multiple, n_sims, hist_g, payout=1.0, roic=None):
    """Solve all three methods, simulate them, and build every derived grid."""
    ev = price * shares + net_debt

    point = {
        "fcf": E.solve_implied_fcf_growth(ev, fcf0, wacc, tgr, years),
        "eps": E.solve_implied_eps_growth(price, eps0, coe, tgr, years, payout),
        "ebitda": E.solve_implied_exit_growth(ev, ebitda0, exit_multiple,
                                              fcf0, wacc, years),
    }
    breakeven = E.breakeven_ebitda_cagr(ev, exit_multiple, ebitda0, years)

    rng = np.random.default_rng(MC_SEED)
    samples = E.draw_samples(fcf0, eps0, wacc, coe, tgr, exit_multiple,
                             n_sims, rng)
    mc = E.solve_mc(samples, ev, price, ebitda0, years, payout)
    stats = {k: E.mc_stats(v) for k, v in mc.items()}

    weights, weight_reason, ocf_ni = consensus_weights(fcf_raw, ocf, net_income)
    avail = {k: stats[k]["p50"] for k in stats if stats[k] is not None}
    wsum = sum(weights[k] for k in avail)
    consensus_fallback = False
    if avail and wsum > 0:
        consensus = sum(weights[k] * avail[k] for k in avail) / wsum
    elif avail:
        consensus = float(np.median(list(avail.values())))
        consensus_fallback = True
    else:
        consensus = None
    simple_median = float(np.median(list(avail.values()))) if avail else None

    # How much of the DCF answer lives beyond the forecast horizon.
    tv_share = E.terminal_value_share(fcf0, point["fcf"], wacc, tgr, years) \
        if point["fcf"] is not None else None

    # The exit multiple the FCFF method's Gordon terminal is equivalent to.
    # Where this differs sharply from the chosen exit multiple, Methods 1 and
    # 3 will disagree — and this is why.
    implied_exit_mult = E.implied_terminal_multiple(
        fcf0, ebitda0, point["fcf"], wacc, tgr, years)

    # Probability today's price is justified if history simply repeats.
    prob_justified = None
    if hist_g is not None and fcf0 and fcf0 > 0 and shares:
        with np.errstate(all="ignore"):
            ok = (samples["wacc"] - samples["tgr"]) >= E.MIN_SPREAD
            ok &= np.isfinite(samples["fcf"]) & (samples["fcf"] > 0)
            ev_i = E.pv_fcf_total(samples["fcf"], hist_g, samples["wacc"],
                                  samples["tgr"], years)
            price_i = (ev_i - net_debt) / shares
            if ok.any():
                prob_justified = float(np.mean(price_i[ok] >= price))

    # Enterprise IRR at the historical growth rate: what you actually earn
    # buying here if the company just keeps doing what it has been doing.
    irr_at_hist = (E.implied_irr(fcf0, hist_g, ev, tgr, years)
                   if hist_g is not None else None)

    # Sensitivity 1: implied FCFF growth across WACC (rows) x TGR (cols)
    wacc_rows = [wacc - 0.02 + 0.005 * i for i in range(9)]
    tgr_cols = [0.015 + 0.005 * i for i in range(5)]
    t1 = pd.DataFrame(
        [[(lambda g: g * 100 if g is not None else np.nan)(
            E.solve_implied_fcf_growth(ev, fcf0, w, t, years) if w > 0 else None)
          for t in tgr_cols] for w in wacc_rows],
        index=[f"{w * 100:.1f}%" for w in wacc_rows],
        columns=[f"{t * 100:.1f}%" for t in tgr_cols], dtype=float)

    # Sensitivity 2: DCF share price across FCFF growth (rows) x WACC (cols)
    g_rows = [0.03 + 0.01 * i for i in range(18)]
    wacc_cols = [wacc - 0.02 + 0.01 * i for i in range(5)]
    t2 = pd.DataFrame(
        [[E.forward_dcf_price(fcf0, g, w, tgr, years, net_debt, shares)
          for w in wacc_cols] for g in g_rows],
        index=[f"{g * 100:.0f}%" for g in g_rows],
        columns=[f"{w * 100:.1f}%" for w in wacc_cols], dtype=float)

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
            "prob_justified": prob_justified, "tv_share": tv_share,
            "implied_exit_mult": implied_exit_mult,
            "irr_at_hist": irr_at_hist, "payout": payout,
            "t1": t1, "t2": t2, "proj": proj}


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def compute_signals(bundle, stats, point):
    """Per-method signal against the correct per-metric baseline.

    Each method is benchmarked against its own metric's growth profile (FCFF
    against FCFF, EPS against EPS), falling back to revenue only when the
    metric's own history is unusable — and saying so when it does.
    """
    g = bundle.get("growth") or {}
    rev = g.get("revenue")

    def pick(key):
        prof = g.get(key)
        if prof and prof.get("baseline") is not None:
            return prof, False
        if rev and rev.get("baseline") is not None:
            return rev, True
        return None, False

    per_method = {}
    for key, metric in (("fcf", "fcff"), ("eps", "eps"), ("ebitda", "ebitda")):
        prof, proxied = pick(metric)
        s = stats.get(key)
        implied = s["p50"] if s else point.get(key)
        baseline = prof["baseline"] if prof else None
        if prof:
            span = prof.get("span")
            label = (f"{prof['label']} {prof['method']}"
                     + (f" over {span}y" if span else ""))
            if proxied:
                label += " (revenue used as proxy)"
        else:
            label = "no usable history"
        per_method[key] = {
            "implied": implied, "hist": baseline, "hist_label": label,
            "profile": prof, "proxied": proxied,
            "signal": E.classify_signal(implied, baseline)}

    real = [m["signal"] for m in per_method.values()
            if m["signal"] in ("PRICED FOR OUTPERFORMANCE", "FAIRLY ANCHORED",
                               "PRICED FOR DECLINE")]
    verdict, agree = None, 0
    if real:
        counts = {sig: real.count(sig) for sig in set(real)}
        verdict = max(counts, key=counts.get)
        agree = counts[verdict]
    return {"per_method": per_method, "verdict": verdict, "agree": agree,
            "usable": len(real)}


def consensus_cross_check(bundle, res, price, eps):
    """Reverse-DCF output against what sell-side analysts actually forecast.

    The model says what the price requires; the street says what people paid
    to research the company expect. Where those two disagree is where the
    trade is, so the comparison is stated explicitly rather than left to the
    reader.
    """
    c = bundle.get("consensus") or {}
    out = {"available": False, "rows": [], "verdict": None,
           "target_upside": None}
    implied = res.get("consensus")

    street_1y = c.get("eps_growth_1y")
    street_lt = c.get("eps_growth_lt")
    fwd_eps = c.get("forward_eps")
    if fwd_eps and eps and eps > 0:
        derived = fwd_eps / eps - 1.0
        if street_1y is None:
            street_1y = derived
        out["rows"].append(("Forward EPS vs LTM EPS",
                            f"${fwd_eps:,.2f} vs ${eps:,.2f}",
                            f"{derived * 100:+.1f}%"))
    if street_1y is not None:
        out["rows"].append(("Street EPS growth, next fiscal year", "consensus",
                            f"{street_1y * 100:+.1f}%"))
    if street_lt is not None:
        out["rows"].append(("Street long-term EPS growth", "consensus",
                            f"{street_lt * 100:+.1f}%"))
    if c.get("rev_growth_1y") is not None:
        out["rows"].append(("Street revenue growth, next fiscal year",
                            "consensus",
                            f"{c['rev_growth_1y'] * 100:+.1f}%"))

    tgt = c.get("target_mean")
    if tgt and price:
        out["target_upside"] = tgt / price - 1.0
        n = c.get("n_analysts")
        out["rows"].append(("Mean price target",
                            f"${tgt:,.2f}" + (f" ({n} analysts)" if n else ""),
                            f"{out['target_upside'] * 100:+.1f}%"))

    # The headline comparison: a decade of required growth against the
    # street's best long-run estimate.
    ref = street_lt if street_lt is not None else street_1y
    if implied is not None and ref is not None:
        gap = implied - ref
        out["gap"] = gap
        out["reference"] = ref
        out["reference_label"] = ("street long-term EPS growth"
                                  if street_lt is not None
                                  else "street next-year EPS growth")
        if gap > 0.03:
            out["verdict"] = ("The price requires more growth than the street "
                              "forecasts")
        elif gap < -0.03:
            out["verdict"] = ("The price requires less growth than the street "
                              "forecasts")
        else:
            out["verdict"] = ("The price is broadly consistent with street "
                              "forecasts")
    out["available"] = bool(out["rows"])
    return out
