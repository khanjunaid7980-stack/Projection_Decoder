"""Data-integrity checks and the downloadable analyst memo.

The checks exist to answer one question before the user trusts any number on
the screen: is the data underneath it actually coherent? Each check returns a
level — 'pass', 'note' or 'warn' — and the count of warnings drives the
confidence badge in the header.
"""

from __future__ import annotations

import datetime
import math

from . import data as D
from . import engine as E


def _money_b(x):
    return "N/A" if x is None or not math.isfinite(x) else f"${x / 1e9:,.1f}B"


def _pct(x, dec=1):
    return ("N/A" if x is None or (isinstance(x, float) and not math.isfinite(x))
            else f"{x * 100:.{dec}f}%")


def integrity_checks(bundle, price, shares, eps, ebitda, net_debt,
                     res=None, exit_multiple=None, norm=None):
    """Cross-checks that catch bad or inconsistent inputs BEFORE they are
    trusted. Returns (checks, confidence)."""
    checks = []

    def add(level, label, detail):
        checks.append((level, label, detail))

    # --- the framework itself has to be applicable ------------------------
    sector = bundle.get("sector")
    if sector in D.FCFF_INVALID_SECTORS:
        add("warn", "Sector mismatch — reverse DCF not applicable",
            f"{bundle.get('name')} is classified as {sector}. For banks, "
            "insurers and other balance-sheet lenders, debt is raw material "
            "rather than financing: enterprise value and free cash flow to "
            "the firm have no economic meaning. Use a dividend-discount or "
            "residual-income model instead. Every FCFF and EV/EBITDA number "
            "on this page should be disregarded.")

    # --- currency ---------------------------------------------------------
    tc, fc = bundle.get("trade_ccy"), bundle.get("fin_ccy")
    if bundle.get("fx_rate"):
        add("note", "Currency converted",
            f"Price is quoted in {tc} but statements are reported in {fc}; "
            f"the price has been converted at {bundle['fx_rate']:.4f} so "
            "market cap and enterprise value stay in one currency.")
    elif tc and fc and tc != fc:
        add("warn", "Currency mismatch",
            f"Price is quoted in {tc} but financial statements are in {fc}, "
            "and no exchange rate could be fetched. Enterprise value mixes "
            "the two — override the price manually before trusting any "
            "output.")
    elif tc and tc != "USD":
        add("note", "Non-USD listing",
            f"All figures are in {tc}; the $ symbols are placeholders for "
            "the local currency.")
    else:
        add("pass", "Currency", "Trade and financial currencies consistent.")
    if bundle["basis"].get("price"):
        add("note", "Price unit", bundle["basis"]["price"] + ".")

    # --- share count and market cap --------------------------------------
    ni = bundle.get("net_income")
    if eps is not None and shares and ni is not None and ni > 0 and eps > 0:
        implied_ni = eps * shares
        dev = abs(implied_ni - ni) / ni
        if dev > 0.35:
            add("warn", "EPS / share-count cross-check",
                f"EPS x shares = {_money_b(implied_ni)} but LTM net income is "
                f"{_money_b(ni)} ({dev * 100:.0f}% apart). EPS may be on a "
                "different share basis (ADR ratio, share classes, basic vs "
                "diluted) — the earnings method may be unreliable.")
        else:
            add("pass", "EPS / share-count cross-check",
                f"EPS x shares within {dev * 100:.0f}% of LTM net income.")

    mc_yf = bundle.get("market_cap_yf")
    if mc_yf and price and shares:
        dev = abs(price * shares - mc_yf) / mc_yf
        if dev > 0.15:
            add("warn", "Market cap cross-check",
                f"price x shares = {_money_b(price * shares)} vs Yahoo market "
                f"cap {_money_b(mc_yf)} ({dev * 100:.0f}% apart) — possible "
                "share-class or share-count issue; check the shares override.")
        else:
            add("pass", "Market cap cross-check",
                f"price x shares within {dev * 100:.0f}% of Yahoo market cap.")

    # --- debt definition --------------------------------------------------
    if bundle["basis"].get("debt_gap"):
        add("warn", "Debt definition", bundle["basis"]["debt_gap"]
            + " Enterprise value moves one-for-one with this choice; if the "
              "figure looks lease-inflated, override net debt in the sidebar.")

    # --- statement freshness ---------------------------------------------
    age = D.statement_age_days(bundle.get("ltm_period"))
    if age is not None:
        if age > D.STALE_DAYS:
            add("warn", "Stale statements",
                f"Latest statement period is {age} days old — LTM figures "
                "may materially lag reality.")
        else:
            add("pass", "Statement freshness",
                f"Latest statement period is {age} days old.")

    # --- accounting sanity ------------------------------------------------
    if ebitda is not None and bundle.get("ebit") is not None \
            and ebitda < bundle["ebit"]:
        add("warn", "EBITDA below EBIT",
            "Reported EBITDA is below EBIT, which is impossible with "
            "non-negative D&A — one of the two lines is misreported.")
    if bundle.get("beta") is not None and not 0.0 <= bundle["beta"] <= 3.0:
        add("note", "Unusual beta",
            f"Beta of {bundle['beta']:.2f} is outside the typical 0-3 range; "
            "the CAPM cost of equity may be unreliable.")

    # --- capital base -----------------------------------------------------
    equity = bundle.get("equity")
    if equity is not None and equity < 0:
        add("note", "Negative book equity",
            f"Book equity is {_money_b(equity)} — normal for a company that "
            "has bought back more stock than it has retained earnings. "
            "Invested capital is therefore measured from operating assets "
            "rather than from book capital, which would otherwise produce a "
            "meaningless ROIC.")
    if bundle.get("invested_capital_basis"):
        add("pass", "Invested capital basis",
            bundle["invested_capital_basis"].capitalize() + ".")

    # --- base-year quality ------------------------------------------------
    if norm and norm.get("available") and norm.get("deviation") is not None:
        dev = norm["deviation"]
        if abs(dev) > 0.25:
            add("warn", "Trailing base is off-trend",
                f"LTM FCFF margin is {_pct(norm['ltm_margin'])} against a "
                f"{norm['n']}-period median of {_pct(norm['median_margin'])} "
                f"({dev * 100:+.0f}%). A reverse DCF compounds its starting "
                "cash flow for a decade, so an off-trend base year distorts "
                "the whole answer — use the normalised base in the sidebar "
                "to see the difference.")
        else:
            add("pass", "Base-year quality",
                f"LTM FCFF margin {_pct(norm['ltm_margin'])} is within "
                f"{abs(dev) * 100:.0f}% of the {norm['n']}-period median "
                f"{_pct(norm['median_margin'])}.")

    # --- growth-history stability ----------------------------------------
    for key, prof in (bundle.get("growth") or {}).items():
        if not prof or prof.get("divergence") is None:
            continue
        if prof["divergence"] > 0.06:
            add("note", f"Volatile {prof['label']} history",
                f"The baseline CAGR to LTM is {_pct(prof['endpoint'])} while "
                f"the log-linear trend through every year is "
                f"{_pct(prof['trend'])} — a {prof['divergence'] * 100:.0f}pp "
                "gap, meaning the series lurched rather than compounded. The "
                "CAGR remains the baseline because it measures start to "
                "today, but treat this metric's signal with less confidence.")

    # --- valuation-structure diagnostics ----------------------------------
    if res and res.get("tv_share") is not None:
        tv = res["tv_share"]
        if tv > 0.80:
            add("warn", "Terminal value dominates",
                f"{tv * 100:.0f}% of the DCF value sits beyond the forecast "
                "horizon. At that level the valuation is an assertion about "
                "the terminal growth rate and discount rate, not about the "
                "forecast — treat the implied growth as a sensitivity, not "
                "a point estimate.")
        else:
            add("pass", "Terminal value share",
                f"{tv * 100:.0f}% of value sits in the terminal value.")

    cur_mult = bundle.get("current_ev_ebitda")
    if cur_mult and exit_multiple and cur_mult > 0:
        drift = exit_multiple / cur_mult - 1.0
        if abs(drift) > 0.25:
            add("note", "Exit multiple differs from today's",
                f"The exit multiple is set to {exit_multiple:.1f}x against a "
                f"current EV/EBITDA of {cur_mult:.1f}x ({drift * 100:+.0f}%). "
                "Method 3 is therefore solving for the growth needed to "
                "overcome a "
                + ("de-rating" if drift < 0 else "re-rating")
                + " you have assumed — intended or not.")

    # --- disclosure -------------------------------------------------------
    annual_based = [f for f, b in bundle["basis"].items()
                    if isinstance(b, str) and b.startswith("latest ANNUAL")]
    if annual_based:
        add("note", "Annual fallback",
            "No quarterly data for: " + ", ".join(annual_based)
            + " — these 'LTM' figures are the latest fiscal-year values.")
    if "FCFE approximation" in (bundle["basis"].get("fcff") or ""):
        add("note", "FCFF approximation",
            "Interest expense was unavailable, so FCFF falls back to "
            "OCF - capex (a levered, FCFE-like figure) — implied growth for "
            "the FCFF method will be slightly overstated for levered firms.")
    if bundle.get("sbc") and bundle.get("fcff"):
        share = bundle["sbc"] / abs(bundle["fcff"]) if bundle["fcff"] else None
        if share and share > 0.20:
            add("note", "Stock compensation is material",
                f"Stock-based compensation of {_money_b(bundle['sbc'])} "
                f"equals {share * 100:.0f}% of FCFF and is added back inside "
                "operating cash flow. The SBC-charged base in the sidebar "
                "removes it.")
    if bundle.get("fetch_log"):
        add("note", "Fetch log",
            "Could not fetch: " + ", ".join(bundle["fetch_log"]) + ".")

    warns = sum(1 for lv, _, _ in checks if lv == "warn")
    confidence = "HIGH" if warns == 0 else "MEDIUM" if warns <= 2 else "LOW"
    return checks, confidence


# ---------------------------------------------------------------------------
# Memo
# ---------------------------------------------------------------------------
def build_memo(ticker, bundle, res, sig, cross, price, shares, net_debt, fcf0,
               eps, ebitda, wacc, coe, tgr, years, exit_multiple, n_sims,
               scenarios, checks, confidence, base_label):
    """Plain-markdown one-pager, built in memory."""
    ev = res["ev"]
    mcap = price * shares
    lines = [
        f"# Reverse DCF quick check — {bundle['name']} ({ticker})",
        f"*Generated {datetime.date.today().isoformat()} · data through "
        f"{bundle.get('ltm_period') or 'n/a'} · data confidence: "
        f"{confidence}*", "",
        f"**Price** ${price:,.2f} · **Market cap** {_money_b(mcap)} · "
        f"**EV** {_money_b(ev)} · **Sector** {bundle.get('sector') or 'n/a'}",
        "",
        "## Assumptions",
        f"- Horizon {years}y · terminal growth {_pct(tgr)} · exit multiple "
        f"{exit_multiple:.1f}x · Monte Carlo {n_sims:,} trials",
        f"- WACC {_pct(wacc, 2)} · cost of equity {_pct(coe, 2)} · terminal "
        f"payout {_pct(res.get('payout', 1.0), 0)}",
        f"- FCFF base: {base_label}",
        "",
        "## Market-implied growth (what today's price requires)",
    ]
    for key, label in E.METHOD_NAMES.items():
        m = sig["per_method"][key]
        lines.append(f"- **{label}**: {_pct(m['implied'])} implied vs "
                     f"{m['hist_label']} {_pct(m['hist'])} -> "
                     f"{m['signal'] or 'N/A'}")
    lines += [
        f"- **Weighted consensus**: {_pct(res['consensus'])} "
        f"(weights {res['weights']['fcf']:.0%}/{res['weights']['eps']:.0%}/"
        f"{res['weights']['ebitda']:.0%}; simple median "
        f"{_pct(res['simple_median'])})",
    ]
    if res.get("tv_share") is not None:
        lines.append(f"- Terminal value is {res['tv_share'] * 100:.0f}% of "
                     "the DCF value")
    if res.get("irr_at_hist") is not None:
        lines.append(f"- Enterprise IRR if historical growth simply repeats: "
                     f"{_pct(res['irr_at_hist'])}")

    if cross and cross.get("available"):
        lines += ["", "## Cross-check vs sell-side consensus"]
        for label, value, delta in cross["rows"]:
            lines.append(f"- {label}: {value} ({delta})")
        if cross.get("verdict"):
            lines.append(f"- **{cross['verdict']}** — implied "
                         f"{_pct(res['consensus'])} vs "
                         f"{cross.get('reference_label', 'consensus')} "
                         f"{_pct(cross.get('reference'))}")

    lines += ["", "## Monte Carlo"]
    for key, label in E.METHOD_NAMES.items():
        s = res["stats"][key]
        if s:
            lines.append(f"- {label}: P10 {_pct(s['p10'])} · P50 "
                         f"{_pct(s['p50'])} · P90 {_pct(s['p90'])} "
                         f"(convergence {_pct(s['converged'] / s['total'], 0)})")
    if res["prob_justified"] is not None:
        lines.append(f"- Probability today's price is justified if the "
                     f"historical FCFF trend simply repeats: "
                     f"{_pct(res['prob_justified'], 0)}")

    lines += ["", "## Scenarios"]
    for name, g_s, w_s in scenarios:
        v = E.forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt, shares)
        if math.isfinite(v) and v > 0:
            lines.append(f"- {name}: g {_pct(g_s)} @ WACC {_pct(w_s, 2)} -> "
                         f"${v:,.2f} ({(v / price - 1) * 100:+.1f}% vs price)")
        else:
            lines.append(f"- {name}: not computable at g {_pct(g_s)} / "
                         f"WACC {_pct(w_s, 2)}")

    if sig["verdict"]:
        lines += ["", "## Verdict",
                  f"**{sig['verdict']}** ({sig['agree']} of {sig['usable']} "
                  f"usable methods) — {E.VERDICT_MEANING[sig['verdict']]}."]
    warn_lines = [f"- {label}: {detail}" for lv, label, detail in checks
                  if lv != "pass"]
    if warn_lines:
        lines += ["", "## Data caveats"] + warn_lines
    lines += ["", "---",
              "*Source: Yahoo Finance via yfinance. Analytical tool for "
              "framing market expectations — not investment advice.*"]
    return "\n".join(lines)
