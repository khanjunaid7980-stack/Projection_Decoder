"""Streamlit rendering: formatting helpers, chart builders and tab renderers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from . import engine as E

def _esc(body):
    r"""Escape `$` so Streamlit's markdown does not read it as LaTeX.

    Streamlit treats `$...$` as inline math, so a caption reading
    "FCFF fell from $3,523M to $3,118M" silently renders as an equation with
    the text between the dollar signs in italic serif. Every markdown-bearing
    emitter in this module goes through these wrappers; only the raw-HTML
    header bypasses them, because HTML is not scanned for math.
    """
    return body.replace("$", r"\$") if isinstance(body, str) else body


def md(body, **kw):
    st.markdown(_esc(body), **kw)


def caption(body, **kw):
    st.caption(_esc(body), **kw)


def info(body, **kw):
    st.info(_esc(body), **kw)


def warning(body, **kw):
    st.warning(_esc(body), **kw)


def error(body, **kw):
    st.error(_esc(body), **kw)


def success(body, **kw):
    st.success(_esc(body), **kw)


ALERT = {"info": info, "warning": warning, "error": error, "success": success}

VERDICT_SHORT = {"PRICED FOR OUTPERFORMANCE": "Priced rich",
                 "FAIRLY ANCHORED": "Anchored",
                 "PRICED FOR DECLINE": "Priced cheap"}

BOUNDS_TOOLTIP = ("The solver searched growth rates from -50% to +150% a year "
                  "and found none that reproduces today's valuation. Either "
                  "the market is pricing growth beyond those bounds, or the "
                  "base value makes this method unsolvable.")

SIGNAL_STYLE = {
    "PRICED FOR OUTPERFORMANCE": ("error", "the market demands more than the "
                                  "track record supports"),
    "FAIRLY ANCHORED": ("warning", "expectations sit within 3pp of the "
                        "historical run-rate"),
    "PRICED FOR DECLINE": ("success", "the bar is set below what the company "
                           "has already delivered"),
}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def pct(x, dec=1):
    return ("N/A" if x is None or (isinstance(x, float) and not
                                   math.isfinite(x)) else f"{x * 100:.{dec}f}%")


def pct_floor(x, dec=0):
    """Percentage that never rounds a small positive share down to a flat 0%.

    A Monte Carlo that puts 0.3% of trials above the price is telling a very
    different story from one that puts none there, and "0%" reads as
    impossible rather than merely unlikely.
    """
    if x is None or not math.isfinite(x):
        return "N/A"
    step = 10.0 ** -dec            # one unit of the last displayed digit, in %
    if 0 < x * 100 < step:
        return f"<{step:.{dec}f}%"
    if 0 < (1 - x) * 100 < step:
        return f">{100 - step:.{dec}f}%"
    return f"{x * 100:.{dec}f}%"


def money_b(x, ccy="$"):
    return ("N/A" if x is None or not math.isfinite(x)
            else f"{ccy}{x / 1e9:,.1f}B")


def money_m(x, ccy="$"):
    return ("N/A" if x is None or not math.isfinite(x)
            else f"{ccy}{x / 1e6:,.0f}M")


def ratio_or_na(num, den, suffix="x"):
    if num is None or den is None or den <= 0:
        return "N/A"
    return f"{num / den:,.1f}{suffix}"


def bounded(v, lo, hi):
    """Clamp a derived widget default into the widget's own bounds."""
    return float(min(max(v, lo), hi))


def override_input(label, fetched, scale, key, fmt="%.2f", help=None):
    """Sidebar number input pre-filled from the fetch; red label when missing."""
    if fetched is None:
        return _none_or_scaled(
            st.number_input(f":red[{label} — not found, enter manually]",
                            value=None, format=fmt, key=key, help=help), scale)
    return _none_or_scaled(
        st.number_input(label, value=float(fetched) / scale, format=fmt,
                        key=key, help=help), scale)


def _none_or_scaled(v, scale):
    return None if v is None else float(v) * scale


def base_fig(height=380):
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=height,
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def heatmap_fig(df, center, value_suffix, hover_x, hover_y, low_favorable,
                height=420):
    """Diverging red/green heatmap centred on the base case."""
    texttmpl = "%{z:.1f}%" if value_suffix == "%" else "$%{z:,.0f}"
    fig = go.Figure(go.Heatmap(
        z=df.values.astype(float), x=list(df.columns), y=list(df.index),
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
    """Annual history as a float DataFrame indexed by year, or None."""
    h = bundle["hist"]
    if not h.get("years"):
        return None
    df = pd.DataFrame({k: h.get(k, [math.nan] * len(h["years"]))
                       for k in keys}, index=h["years"], dtype=float)
    return df if not df.isna().all().all() else None


def _has_data(*series):
    for s in series:
        arr = np.asarray(s, dtype=float)
        if arr.size and np.isfinite(arr).any():
            return True
    return False


# ---------------------------------------------------------------------------
# Header and executive summary
# ---------------------------------------------------------------------------
def render_header(ticker, bundle, price, mcap, ev, confidence, ccy):
    sector = f" · {bundle['sector']}" if bundle.get("sector") else ""
    ltm_label = bundle.get("ltm_period") or "n/a"
    conf_color = {"HIGH": "#15803d", "MEDIUM": "#b45309",
                  "LOW": "#b91c1c"}[confidence]
    hi, lo = bundle.get("week52_high"), bundle.get("week52_low")
    if hi and lo and hi > lo:
        posn = (price - lo) / (hi - lo)
        range_txt = (f"52w {lo:,.2f}–{hi:,.2f} · {posn * 100:.0f}% of range")
    else:
        range_txt = "52w range n/a"
    # Raw HTML, deliberately not routed through the escaping wrapper: the
    # markdown math scanner does not run inside an HTML block.
    st.markdown(
        f"""<div style="background:linear-gradient(90deg,#0b1220,#1e293b);
        color:#fff;padding:18px 26px;border-radius:12px;display:flex;
        flex-wrap:wrap;gap:14px 40px;align-items:baseline;margin-bottom:6px;">
        <div><span style="font-size:1.45rem;font-weight:700;">{bundle['name']}
        </span>&nbsp;<span style="opacity:.65;font-size:1.05rem;">({ticker}
        {sector})</span></div>
        <div style="opacity:.85;">Price&nbsp;<b style="font-size:1.15rem;">
        {ccy}{price:,.2f}</b></div>
        <div style="opacity:.7;font-size:.9rem;">{range_txt}</div>
        <div style="opacity:.85;">Market cap&nbsp;<b style="font-size:1.15rem;">
        {money_b(mcap, ccy)}</b></div>
        <div style="opacity:.85;">Enterprise value&nbsp;
        <b style="font-size:1.15rem;">{money_b(ev, ccy)}</b></div>
        <div style="opacity:.85;">LTM through&nbsp;<b>{ltm_label}</b></div>
        <div><span style="background:{conf_color};padding:3px 12px;
        border-radius:12px;font-size:.85rem;font-weight:600;">DATA
        CONFIDENCE: {confidence}</span></div>
        </div>""", unsafe_allow_html=True)


def render_executive_summary(bundle, res, sig, cross, wacc, years):
    cols = st.columns(5)
    cols[0].metric("Market-implied growth", pct(res["consensus"]),
                   help=f"Weighted consensus of the three methods' Monte "
                        f"Carlo medians — the annual growth today's price "
                        f"requires for {years} years.")
    fcff_prof = (bundle.get("growth") or {}).get("fcff") or {}
    cols[1].metric("Historical FCFF CAGR", pct(fcff_prof.get("baseline")),
                   help=f"Compound growth from the earliest available fiscal "
                        f"year to the trailing twelve months "
                        f"({fcff_prof.get('span') or '~4'} years).")
    cols[2].metric("Verdict", VERDICT_SHORT.get(sig["verdict"], "N/A"),
                   help=f"Majority signal across the three methods against "
                        f"their own historical baselines: "
                        f"{sig['verdict'] or 'no verdict'}.")
    cols[3].metric("P(price justified by history)",
                   pct_floor(res["prob_justified"]),
                   help="Share of Monte Carlo trials in which repeating the "
                        "historical FCFF CAGR supports today's price.")
    cols[4].metric("ROIC − WACC spread",
                   f"{(bundle['roic'] - wacc) * 100:+.1f}pp"
                   if bundle.get("roic") is not None else "N/A",
                   help="Positive means the business earns above its cost of "
                        "capital, so growth creates value.")

    if sig["verdict"]:
        md(f"**Bottom line:** {sig['agree']} of {sig['usable']} "
                    f"methods say **{sig['verdict']}** — "
                    f"{E.VERDICT_MEANING[sig['verdict']]}.")
    if cross and cross.get("verdict"):
        md(f"**Against the street:** {cross['verdict']} — the price "
                    f"implies **{pct(res['consensus'])}** a year while "
                    f"{cross.get('reference_label', 'consensus')} is "
                    f"**{pct(cross.get('reference'))}**.")


# ---------------------------------------------------------------------------
# Tab 1 — snapshot
# ---------------------------------------------------------------------------
def render_snapshot(ticker, bundle, price, shares, eps, ebitda, net_debt, ev,
                    ccy):
    mcap = price * shares
    rev = bundle["revenue"]
    fwd_eps = (bundle.get("consensus") or {}).get("forward_eps")

    cards = [
        ("P/E (LTM)", f"{price / eps:,.1f}x" if eps and eps > 0 else "N/A"),
        ("P/E (forward)",
         f"{price / fwd_eps:,.1f}x" if fwd_eps and fwd_eps > 0 else "N/A"),
        ("EV/EBITDA", ratio_or_na(ev, ebitda)),
        ("EV/Sales", ratio_or_na(ev, rev)),
        ("P/FCF", ratio_or_na(mcap, bundle["fcf"])),
        ("EV/EBIT", ratio_or_na(ev, bundle["ebit"])),
        ("ROIC", pct(bundle.get("roic"))),
    ]
    for col, (label, value) in zip(st.columns(len(cards)), cards):
        col.metric(label, value)

    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Price and analyst target")
        px = bundle.get("price_history")
        if px is not None and not px.empty:
            fig = base_fig(340)
            fig.add_trace(go.Scatter(x=px.index, y=px["Close"], name="Close",
                                     line=dict(color="#2563eb", width=2)))
            tgt = (bundle.get("consensus") or {}).get("target_mean")
            if tgt:
                fig.add_hline(y=tgt, line_dash="dash", line_color="#059669",
                              annotation_text=f"Mean target {ccy}{tgt:,.2f}")
            for key, dash, color in (("week52_high", "dot", "#94a3b8"),
                                     ("week52_low", "dot", "#94a3b8")):
                if bundle.get(key):
                    fig.add_hline(y=bundle[key], line_dash=dash,
                                  line_color=color)
            fig.update_layout(yaxis_title=f"Price ({ccy})", xaxis_title=None)
            st.plotly_chart(fig, width="stretch")
        else:
            info("Price history unavailable from the data source.")

    with right:
        st.subheader("FCF quality")
        ocf, ni = bundle["ocf"], bundle["net_income"]
        if ocf is not None and ni is not None and ni > 0:
            q = ocf / ni
            st.metric("OCF / Net income", f"{q:.2f}",
                      help="Operating cash flow divided by net income. Above "
                           "1.0 means every dollar of reported profit is "
                           "backed by more than a dollar of cash. "
                           "Persistently low ratios can signal aggressive "
                           "revenue recognition.")
            if q > 1.1:
                success("**High quality** — earnings are strongly "
                           "cash-backed.")
            elif q >= 0.8:
                warning("**Adequate** — cash conversion is acceptable but "
                           "unremarkable.")
            else:
                error("**Accrual risk** — reported earnings run well "
                         "ahead of cash generation.")
        else:
            info("Not computable — operating cash flow or positive net "
                    "income unavailable.")
        if bundle.get("sbc") and bundle.get("fcff"):
            caption(f"Stock compensation {money_m(bundle['sbc'], ccy)} is "
                       f"added back inside OCF. Charging it against FCFF "
                       f"takes the base from {money_m(bundle['fcff'], ccy)} "
                       f"to {money_m(bundle['fcff_sbc'], ccy)}.")

    st.divider()
    left, right = st.columns([2, 3])

    with left:
        st.subheader("Capital allocation — last 3 fiscal years")
        h = bundle["hist"]

        def last3(key):
            vals = [v for v in h.get(key, []) if math.isfinite(v)]
            return sum(vals[-3:]) if vals else None

        ocf3 = last3("ocf")
        if ocf3 and ocf3 > 0:
            capex3 = last3("capex") or 0.0
            div3 = last3("dividends") or 0.0
            bb3 = last3("buybacks") or 0.0
            repaid3 = max((last3("debt_repaid") or 0.0)
                          - (last3("debt_issued") or 0.0), 0.0)
            retained = max(ocf3 - (capex3 + div3 + bb3 + repaid3), 0.0)
            pairs = [(lab, v) for lab, v in
                     [("Capex", capex3), ("Dividends", div3),
                      ("Buybacks", bb3), ("Net debt paydown", repaid3),
                      ("Retained / other", retained)] if v > 0]
            if pairs:
                fig = go.Figure(go.Pie(labels=[p[0] for p in pairs],
                                       values=[p[1] for p in pairs], hole=0.5,
                                       textinfo="label+percent"))
                fig.update_layout(template="plotly_white", height=340,
                                  showlegend=False,
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")
                caption(f"Deployment of {money_b(ocf3, ccy)} of operating "
                           "cash flow over three fiscal years. Where uses "
                           "exceeded OCF the excess came from debt or cash.")
        else:
            info("Cash flow statement detail unavailable.")

    with right:
        st.subheader("Buyback contribution to EPS growth")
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
                fig = base_fig(340)
                fig.add_trace(go.Bar(x=yrs, y=earn, name="From earnings",
                                     marker_color="#2563eb"))
                fig.add_trace(go.Bar(x=yrs, y=buyb, name="From buybacks",
                                     marker_color="#d97706"))
                fig.update_layout(barmode="relative",
                                  yaxis_title="EPS growth (%)")
                st.plotly_chart(fig, width="stretch")
                eps_series = list((d["net_income"] / d["shares"]).values)
                tot_eps = E.series_cagr(eps_series, len(d) - 1)
                tot_ni = E.series_cagr(list(d["net_income"].values), len(d) - 1)
                if tot_eps is not None and tot_ni is not None:
                    caption(f"EPS compounded at {pct(tot_eps)} against net "
                               f"income at {pct(tot_ni)} — roughly "
                               f"{pct(tot_eps - tot_ni)} a year of EPS growth "
                               "came from share-count reduction.")
            else:
                info("Insufficient overlapping share-count and earnings "
                        "history.")
        else:
            info("Share-count history unavailable.")


# ---------------------------------------------------------------------------
# Tab 2 — history
# ---------------------------------------------------------------------------
def render_history(bundle, ccy):
    h = bundle["hist"]
    if not h.get("years") or len(h["years"]) < 2:
        info("The data source returned insufficient annual history for "
                "this ticker. This tab needs at least two fiscal years.")
        return
    years_str = [str(y) for y in h["years"]]

    st.subheader("A · Multi-period CAGRs")
    metrics = [("Revenue", "revenue"), ("EBITDA", "ebitda"), ("EBIT", "ebit"),
               ("Net income", "net_income"), ("EPS", "eps"), ("FCF", "fcf"),
               ("FCFF", "fcff"), ("Operating CF", "ocf")]
    horizons = [("1Y", 1), ("3Y", 3), ("5Y", 5), ("10Y", 10)]
    series_for = bundle.get("hist_ltm") or {}
    rows = {label: [E.series_cagr(series_for.get(key, h.get(key, [])), k)
                    for _, k in horizons] for label, key in metrics}
    # Built column-wise as float so an all-missing row cannot turn the frame
    # into object dtype and break the arithmetic underneath the styler.
    cagr_df = pd.DataFrame(
        {hl: [rows[label][i] for label, _ in metrics]
         for i, (hl, _) in enumerate(horizons)},
        index=[label for label, _ in metrics], dtype=float) * 100

    # Streamlit's grid prints a float NaN as the literal "None", and a
    # Styler's na_rep does not reach it. Formatting to strings here keeps the
    # numeric frame for the colour logic and puts "N/A" on screen.
    css = pd.DataFrame("", index=cagr_df.index, columns=cagr_df.columns)
    for ridx in cagr_df.index:
        for j, col in enumerate(cagr_df.columns):
            v = cagr_df.loc[ridx, col]
            if pd.isna(v):
                css.loc[ridx, col] = "color:#9ca3af;"
                continue
            longer = next((cagr_df.loc[ridx, c] for c in cagr_df.columns[j + 1:]
                           if not pd.isna(cagr_df.loc[ridx, c])), None)
            if v < 0 or (longer is not None and v < longer):
                css.loc[ridx, col] = "background-color:#fdecea;color:#9c2a23;"
            elif longer is not None and v > longer:
                css.loc[ridx, col] = "background-color:#e7f4e8;color:#1b5e20;"

    disp = cagr_df.map(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%")
    st.dataframe(disp.style.apply(lambda _: css, axis=None), width="stretch")
    caption("Measured to the trailing twelve months, not to the last "
               "fiscal year — a stale year-end is what makes a company in "
               "recovery look like one in decline. Green = positive and "
               "accelerating against the longer horizon; red = negative or "
               "decelerating. Free Yahoo statements cover about four to five "
               "fiscal years, so 5Y and 10Y are often N/A.")

    with st.expander("Growth-baseline detail — endpoint CAGR vs fitted trend"):
        prof_rows = []
        for key, prof in (bundle.get("growth") or {}).items():
            if not prof:
                continue
            prof_rows.append([
                prof["label"], pct(prof["endpoint"]), pct(prof["trend"]),
                f"{prof['span']}y" if prof["span"] else "N/A",
                prof["n"],
                pct(prof["divergence"]) if prof["divergence"] is not None
                else "N/A"])
        if prof_rows:
            st.dataframe(pd.DataFrame(prof_rows, columns=[
                "Series", "CAGR to LTM (baseline)", "Log-linear trend",
                "Span", "Observations", "Divergence"]).set_index("Series"),
                width="stretch")
            caption("The CAGR to LTM is the baseline each method is scored "
                    "against: it measures the earliest available year to "
                    "today, so a stale fiscal year-end cannot distort it. The "
                    "fitted trend uses every observation instead; where the "
                    "two diverge widely the series lurched rather than "
                    "compounded, and that metric's signal deserves less "
                    "weight.")

    st.subheader("B · Margin trends")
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
        info("Margin inputs unavailable.")

    st.subheader("C · DuPont decomposition (ROE drivers)")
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
                                     line=dict(color="#2563eb", dash="dot")),
                          secondary_y=False)
            fig.add_trace(go.Scatter(x=x, y=at, name="Asset turnover (x)",
                                     line=dict(color="#d97706", dash="dot")),
                          secondary_y=True)
            fig.add_trace(go.Scatter(x=x, y=em, name="Equity multiplier (x)",
                                     line=dict(color="#059669", dash="dot")),
                          secondary_y=True)
            fig.update_layout(template="plotly_white", height=400,
                              legend=dict(orientation="h", y=1.12),
                              margin=dict(l=10, r=10, t=30, b=10))
            fig.update_yaxes(title_text="ROE / margin (%)", secondary_y=False)
            fig.update_yaxes(title_text="Turnover / leverage (x)",
                             secondary_y=True)
            st.plotly_chart(fig, width="stretch")
            note = ("ROE = net profit margin x asset turnover x equity "
                    "multiplier. The dotted factor lines show whether ROE is "
                    "driven by profitability, asset efficiency or leverage.")
            if neg_equity_years:
                note += (f" {neg_equity_years} year(s) of non-positive book "
                         "equity were excluded — DuPont is undefined there.")
            caption(note)
        else:
            info("DuPont is undefined for this company: book equity is "
                    "non-positive in the years available, which happens "
                    "whenever cumulative buybacks exceed retained earnings. "
                    "Use ROIC on the Reverse DCF tab instead — it measures "
                    "returns on operating capital and is unaffected.")
    else:
        info("Balance-sheet history unavailable for DuPont.")

    st.subheader("D · FCF conversion and quality")
    if _has_data(h["net_income"], h["ocf"], h["fcf"]):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for key, label, color in (("net_income", "Net income", "#7c3aed"),
                                  ("ocf", "Operating CF", "#2563eb"),
                                  ("fcf", "FCF", "#059669")):
            fig.add_trace(go.Bar(x=years_str,
                                 y=np.array(h[key], dtype=float) / 1e6,
                                 name=f"{label} ({ccy}M)", marker_color=color),
                          secondary_y=False)
        with np.errstate(all="ignore"):
            ratio = (np.array(h["ocf"], dtype=float)
                     / np.array(h["net_income"], dtype=float))
        fig.add_trace(go.Scatter(x=years_str, y=ratio,
                                 name="OCF / net income (x)",
                                 line=dict(color="#dc2626", width=3)),
                      secondary_y=True)
        fig.update_layout(template="plotly_white", height=400, barmode="group",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text=f"{ccy} millions", secondary_y=False)
        fig.update_yaxes(title_text="OCF / NI (x)", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    else:
        info("Cash-flow history unavailable.")

    st.subheader("E · Revenue and earnings trend")
    if _has_data(h["revenue"], h["ebitda"], h["net_income"], h["eps"]):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=years_str, y=np.array(h["revenue"], dtype=float) / 1e6,
                             name=f"Revenue ({ccy}M)", marker_color="#bfdbfe"),
                      secondary_y=False)
        fig.add_trace(go.Bar(x=years_str, y=np.array(h["ebitda"], dtype=float) / 1e6,
                             name=f"EBITDA ({ccy}M)", marker_color="#2563eb"),
                      secondary_y=False)
        fig.add_trace(go.Scatter(x=years_str,
                                 y=np.array(h["net_income"], dtype=float) / 1e6,
                                 name=f"Net income ({ccy}M)",
                                 line=dict(color="#dc2626", width=3)),
                      secondary_y=False)
        fig.add_trace(go.Scatter(x=years_str, y=np.array(h["eps"], dtype=float),
                                 name=f"Diluted EPS ({ccy})",
                                 line=dict(color="#059669", dash="dot", width=3)),
                      secondary_y=True)
        fig.update_layout(template="plotly_white", height=400, barmode="group",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text=f"{ccy} millions", secondary_y=False)
        fig.update_yaxes(title_text=f"EPS ({ccy})", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    else:
        info("Income-statement history unavailable.")

    st.subheader("F · Balance sheet health")
    if _has_data(h["net_debt"], h["total_debt"], h["cash"]):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for key, label, color in (("total_debt", "Total debt", "#dc2626"),
                                  ("cash", "Cash", "#059669"),
                                  ("net_debt", "Net debt", "#2563eb")):
            fig.add_trace(go.Scatter(x=years_str,
                                     y=np.array(h[key], dtype=float) / 1e6,
                                     name=f"{label} ({ccy}M)",
                                     mode="lines+markers",
                                     line=dict(color=color)),
                          secondary_y=False)
        with np.errstate(all="ignore"):
            nd_ebitda = (np.array(h["net_debt"], dtype=float)
                         / np.array(h["ebitda"], dtype=float))
        fig.add_trace(go.Scatter(x=years_str, y=nd_ebitda,
                                 name="Net debt / EBITDA (x)",
                                 line=dict(color="#7c3aed", dash="dash",
                                           width=3)),
                      secondary_y=True)
        fig.update_layout(template="plotly_white", height=400,
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=30, b=10))
        fig.update_yaxes(title_text=f"{ccy} millions", secondary_y=False)
        fig.update_yaxes(title_text="Net debt / EBITDA (x)", secondary_y=True)
        st.plotly_chart(fig, width="stretch")
    else:
        info("Balance-sheet history unavailable.")


# ---------------------------------------------------------------------------
# Tab 3 — reverse DCF
# ---------------------------------------------------------------------------
def render_reverse_dcf(bundle, res, sig, cross, price, shares, net_debt,
                       fcf0, eps, ebitda, wacc, coe, tgr, years,
                       exit_multiple, base_label, scenarios, ccy):
    ev = res["ev"]
    point, weights = res["point"], res["weights"]
    pe_exit = E.terminal_pe(coe, tgr, res.get("payout", 1.0))

    bullets = {
        "fcf": [f"Base: {base_label}",
                f"Discount rate: WACC {pct(wacc, 2)}",
                f"Terminal: Gordon growth at {pct(tgr)} against "
                f"{money_b(ev, ccy)} EV"],
        "eps": [f"Base: LTM diluted EPS {ccy}{eps:,.2f}" if eps is not None
                else "Base: EPS unavailable",
                f"Discount rate: cost of equity {pct(coe, 2)} (CAPM)",
                f"Terminal: P/E = payout {pct(res.get('payout', 1.0), 0)} / "
                f"(CoE − TGR) = {pe_exit:.1f}x"],
        "ebitda": [f"Base: LTM EBITDA {money_m(ebitda, ccy)}"
                   if ebitda is not None else "Base: EBITDA unavailable",
                   f"Discount rate: WACC {pct(wacc, 2)}",
                   f"Terminal: exit at {exit_multiple:.1f}x year-{years} "
                   "EBITDA"
                   + (f" · break-even (0% return) EBITDA CAGR "
                      f"{pct(res['breakeven'])}"
                      if res["breakeven"] is not None else "")],
    }
    for col, key in zip(st.columns(3), E.METHOD_NAMES):
        with col:
            st.subheader(E.METHOD_NAMES[key])
            g = point[key]
            if g is None:
                st.metric("Implied annual growth", "Model bounds exceeded",
                          help=BOUNDS_TOOLTIP)
            else:
                st.metric("Implied annual growth", pct(g),
                          help=f"The growth rate sustained for {years} years "
                               "that exactly reproduces today's valuation "
                               "while earning the investor the discount rate.")
            caption(f"Consensus weight: {weights[key] * 100:.0f}%")
            md("\n".join(f"- {b}" for b in bullets[key]))

    reason = res["weight_reason"]
    if res["consensus_fallback"]:
        reason += (" — CAUTION: the excluded method(s) were the only ones to "
                   "produce a distribution, so the consensus falls back to "
                   "them")
    info(f"**Weighted consensus implied growth: {pct(res['consensus'])}** "
            f"— weights {weights['fcf']:.0%} FCFF / {weights['eps']:.0%} "
            f"earnings / {weights['ebitda']:.0%} EBITDA ({reason}; OCF/NI = "
            + (f"{res['ocf_ni']:.2f}" if res["ocf_ni"] is not None else "N/A")
            + f"). Simple median of method medians: "
            f"{pct(res['simple_median'])}.")

    avail = {k: v for k, v in point.items() if v is not None}
    if avail:
        fig = go.Figure(go.Bar(
            y=[E.METHOD_NAMES[k] for k in avail],
            x=[v * 100 for v in avail.values()], orientation="h",
            marker_color=[E.METHOD_COLORS[k] for k in avail],
            text=[pct(v) for v in avail.values()], textposition="outside"))
        refs = []
        fcff_prof = (bundle.get("growth") or {}).get("fcff")
        if fcff_prof and fcff_prof.get("baseline") is not None:
            refs.append(("Historical FCFF CAGR", fcff_prof["baseline"], "dash"))
        if cross and cross.get("reference") is not None:
            refs.append((cross.get("reference_label", "Street"),
                         cross["reference"], "dot"))
        for label, v, dash in refs:
            fig.add_vline(x=v * 100, line_dash=dash, line_color="#475569",
                          annotation_text=label, annotation_position="top")
        fig.update_layout(template="plotly_white", height=340,
                          xaxis_title="Implied growth rate (% a year)",
                          margin=dict(l=10, r=40, t=60, b=10))
        st.plotly_chart(fig, width="stretch")

    # --- reconcile the two terminal assumptions ---------------------------
    imp_mult = res.get("implied_exit_mult")
    if imp_mult and exit_multiple:
        gap = exit_multiple / imp_mult - 1.0
        body = (f"**Reconciling the two terminal assumptions.** The FCFF "
                f"method closes with Gordon growth at {pct(tgr)}, which is "
                f"equivalent to exiting year {years} at **{imp_mult:.1f}x "
                f"EBITDA**. The EV/EBITDA method exits at "
                f"**{exit_multiple:.1f}x**")
        if abs(gap) > 0.20:
            warning(body + f" — {abs(gap) * 100:.0f}% "
                    + ("richer" if gap > 0 else "cheaper") + ". That single "
                    "difference, not a disagreement about the business, is "
                    "what separates the two implied growth rates above. The "
                    "exit multiple assumes the market still pays today's "
                    "rating in "
                    f"{years} years; the Gordon terminal does not.")
        else:
            caption(body + ", so the two methods are closing the valuation on "
                    "broadly the same terms.")

    # --- how much of this is terminal value -------------------------------
    if res.get("tv_share") is not None:
        tv = res["tv_share"]
        msg = (f"**{tv * 100:.0f}% of the DCF value sits in the terminal "
               f"value**, beyond the {years}-year forecast. ")
        if tv > 0.80:
            warning(msg + "Above 80%, the valuation is really a statement "
                       "about the terminal growth rate and discount rate — "
                       "read the implied growth as a sensitivity, not a "
                       "point estimate.")
        else:
            caption(msg + "The lower this is, the more the answer rests on "
                       "the explicit forecast rather than on assumptions "
                       "about eternity.")

    st.divider()
    st.subheader("Cross-check against sell-side consensus")
    if cross and cross.get("available"):
        st.dataframe(pd.DataFrame(
            cross["rows"], columns=["Measure", "Value", "vs today / growth"]
        ).set_index("Measure"), width="stretch")
        if cross.get("verdict"):
            gap = cross.get("gap")
            body = (f"**{cross['verdict']}.** This model implies "
                    f"{pct(res['consensus'])} a year for {years} years; "
                    f"{cross.get('reference_label')} is "
                    f"{pct(cross.get('reference'))}"
                    + (f" — a gap of {gap * 100:+.1f}pp." if gap is not None
                       else "."))
            (error if (gap or 0) > 0.03 else
             success if (gap or 0) < -0.03 else warning)(body)
        caption("The reverse DCF says what the price requires; consensus "
                   "says what analysts actually forecast. The gap between "
                   "them is the position.")
    else:
        info("No sell-side estimates available for this ticker.")

    st.divider()
    st.subheader("Implied ROIC check")
    ic, roic = bundle.get("invested_capital"), bundle.get("roic")
    if ic and roic and res["consensus"] is not None:
        spread = roic - wacc
        gauge_max = max(roic, wacc) * 100 * 1.6
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta", value=roic * 100,
            number=dict(suffix="%", valueformat=".1f"),
            delta=dict(reference=wacc * 100, suffix="pp vs WACC",
                       valueformat=".1f"),
            gauge=dict(
                axis=dict(range=[0, gauge_max], ticksuffix="%"),
                bar=dict(color="#2563eb"),
                steps=[dict(range=[0, wacc * 100], color="#fee2e2"),
                       dict(range=[wacc * 100, gauge_max], color="#dcfce7")],
                threshold=dict(line=dict(color="#dc2626", width=3),
                               value=wacc * 100)),
            title=dict(text="ROIC (NOPAT / invested capital)")))
        fig.update_layout(template="plotly_white", height=320,
                          margin=dict(l=30, r=30, t=60, b=10))
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig, width="stretch")
        with c2:
            g = res["consensus"]
            rr = g / roic if roic > 0 else None
            verdict = ("**value creation** — returns clear the cost of capital"
                       if spread > 0 else
                       "**value destruction** — growth at returns below the "
                       "cost of capital destroys value")
            md(
                f"- ROIC **{pct(roic)}** against WACC **{pct(wacc, 2)}** → "
                f"spread **{spread * 100:+.1f}pp** ({verdict}).\n"
                f"- Invested capital **{money_b(ic, ccy)}**, measured as "
                f"{bundle.get('invested_capital_basis')}.\n"
                f"- Sustaining the implied **{pct(g)}** requires reinvesting "
                f"**{rr * 100:.0f}% of NOPAT** each year (growth ÷ ROIC). "
                + ("Above 100% means the implied growth cannot fund itself "
                   "at current returns — it needs external capital or a "
                   "step-change in ROIC." if rr and rr > 1.0 else
                   "Below 100%, so the implied growth is self-funding at "
                   "current returns."))
    else:
        info("ROIC check unavailable — it needs EBIT, an effective tax "
                "rate, a positive invested-capital base and a usable "
                "consensus growth rate.")

    st.divider()
    st.subheader("Bear / base / bull scenarios")
    for col, (name, g_s, w_s) in zip(st.columns(3), scenarios):
        with col:
            value = E.forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt,
                                        shares)
            if not math.isfinite(value) or value <= 0:
                info(f"**{name}** — not computable (WACC {pct(w_s, 2)} "
                        f"must exceed TGR {pct(tgr)} with a positive FCFF "
                        "base).")
                continue
            upside = value / price - 1
            body = (f"**{name}**\n\nFCFF growth {pct(g_s)} · WACC "
                    f"{pct(w_s, 2)}\n\nIntrinsic value **{ccy}{value:,.2f}** "
                    f"vs price {ccy}{price:,.2f}\n\n"
                    f"{'Upside' if upside >= 0 else 'Downside'}: "
                    f"**{upside * 100:+.1f}%**")
            if price > value * 1.2:
                error(body + "\n\nPrice is a >20% premium to this "
                                "scenario's value.")
            elif price < value:
                success(body + "\n\nPrice is at a discount to this "
                                  "scenario's value.")
            else:
                warning(body)

    st.divider()
    st.subheader("Signal against history")
    for col, key in zip(st.columns(3), E.METHOD_NAMES):
        m = sig["per_method"][key]
        with col:
            md(f"**{E.METHOD_NAMES[key]}**")
            body = (f"Implied {pct(m['implied'])} vs {m['hist_label']} "
                    f"{pct(m['hist'])}")
            s = m["signal"]
            if s in SIGNAL_STYLE:
                kind, tail = SIGNAL_STYLE[s]
                ALERT[kind](f"**{s}**\n\n{body} — {tail}.")
            elif s == "NO BASELINE":
                info(f"**NO BASELINE**\n\nImplied {pct(m['implied'])}, but "
                        "no historical growth rate could be computed to "
                        "compare against.")
            else:
                info("**NO SIGNAL**\n\nThis method did not produce an "
                        "implied growth rate.")

    if sig["verdict"]:
        info(f"**Overall: {sig['agree']} of {sig['usable']} usable "
                f"method(s) say {sig['verdict']}** — "
                f"{E.VERDICT_MEANING[sig['verdict']]}.")
    else:
        info("**Overall:** insufficient data to render a verdict.")


# ---------------------------------------------------------------------------
# Tab 4 — Monte Carlo
# ---------------------------------------------------------------------------
def render_monte_carlo(bundle, res, n_sims, tgr, base_label):
    stats = res["stats"]
    caption(f"{n_sims:,} trials per method, solved simultaneously with a "
               "vectorised bisection. Sampled per trial: a shared rate shock "
               "~ N(0, 1.0%) applied to WACC and cost of equity together · "
               f"TGR ~ U({pct(max(0.0, tgr - 0.01))}, {pct(tgr + 0.01)}) · "
               "FCFF and EPS lognormal around their bases (10% and 8%) · "
               "exit multiple lognormal (20%). Lognormal draws keep a base "
               "from crossing zero through sampling alone, which would "
               "silently censor the left tail.")

    left, right = st.columns([1, 2])
    with left:
        if res["prob_justified"] is not None:
            st.metric("Probability current price is justified",
                      pct_floor(res["prob_justified"]),
                      help="Share of trials in which a DCF grown at the "
                           "company's historical FCFF CAGR — applied to "
                           f"{base_label} under that trial's sampled WACC, "
                           "terminal growth and base cash flow — produces an "
                           "intrinsic value at or above today's price.")
        else:
            st.metric("Probability current price is justified", "N/A",
                      help="Needs a computable historical FCFF CAGR and a "
                           "positive FCFF base.")
    with right:
        if res.get("irr_at_hist") is not None:
            st.metric("Enterprise IRR if history repeats",
                      pct(res["irr_at_hist"]),
                      help="The annual return the enterprise earns at today's "
                           "EV if FCFF simply grows at its historical rate. "
                           "Compare it with the WACC: above means buying "
                           "here beats the cost of capital, below means it "
                           "does not.")
            caption("This is the same question as the probability metric, "
                       "answered as a return rather than as odds.")

    hist_cagr = ((bundle.get("growth") or {}).get("fcff") or {}).get("baseline")
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for key in E.METHOD_NAMES:
            arr = res["mc"][key]
            arr = arr[np.isfinite(arr)] * 100
            if arr.size:
                fig.add_trace(go.Histogram(
                    x=arr, name=E.METHOD_NAMES[key], opacity=0.55,
                    marker_color=E.METHOD_COLORS[key], nbinsx=60))
        if hist_cagr is not None:
            fig.add_vline(x=hist_cagr * 100, line_dash="dash",
                          line_color="#334155",
                          annotation_text="Historical FCFF CAGR")
        if res["consensus"] is not None:
            fig.add_vline(x=res["consensus"] * 100, line_dash="dot",
                          line_color="#dc2626",
                          annotation_text="Weighted consensus")
        fig.update_layout(template="plotly_white", barmode="overlay",
                          height=380, xaxis_title="Implied growth rate (%)",
                          yaxis_title="Frequency",
                          legend=dict(orientation="h", y=1.12),
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        for key in E.METHOD_NAMES:
            s = stats[key]
            if s is None:
                continue
            fig.add_trace(go.Box(
                x=[E.METHOD_NAMES[key]], name=E.METHOD_NAMES[key],
                q1=[s["p25"] * 100], median=[s["p50"] * 100],
                q3=[s["p75"] * 100], lowerfence=[s["p10"] * 100],
                upperfence=[s["p90"] * 100],
                marker_color=E.METHOD_COLORS[key]))
        fig.update_layout(template="plotly_white", height=380,
                          yaxis_title="Implied growth rate (%)",
                          showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10))
        fig.add_annotation(text="Whiskers = P10 / P90", xref="paper",
                           yref="paper", x=1, y=1.08, showarrow=False,
                           font=dict(size=11, color="#666"))
        st.plotly_chart(fig, width="stretch")

    rows = []
    for key in E.METHOD_NAMES:
        s = stats[key]
        if s is None:
            rows.append([E.METHOD_NAMES[key]] + ["N/A"] * 12)
            continue
        b = s["buckets"]
        rows.append([E.METHOD_NAMES[key], pct(s["p10"]), pct(s["p25"]),
                     pct(s["p50"]), pct(s["p75"]), pct(s["p90"]),
                     pct(s["mean"]), pct(s["std"]),
                     pct(s["converged"] / s["total"], 0),
                     pct(b["aggressive"]), pct(b["achievable"]),
                     pct(b["modest"]), pct(b["decline"])])
    st.dataframe(pd.DataFrame(rows, columns=[
        "Method", "P10", "P25", "P50 (median)", "P75", "P90", "Mean",
        "Std dev", "Convergence", "> 15% (aggressive)", "8–15% (achievable)",
        "0–8% (modest)", "< 0% (decline)"]).set_index("Method"),
        width="stretch")
    nonconv = [f"{E.METHOD_NAMES[k]}: {s['total'] - s['converged']:,} trials"
               for k, s in stats.items()
               if s is not None and s["converged"] < s["total"]]
    if nonconv:
        caption("Censored tails — trials needing growth outside "
                   "[-50%, +150%] are excluded from the statistics ("
                   + " · ".join(nonconv) + "). Percentiles and bucket shares "
                   "understate the censored side accordingly.")


# ---------------------------------------------------------------------------
# Tab 5 — sensitivity
# ---------------------------------------------------------------------------
def render_sensitivity(res, price, fcf0, wacc, tgr, years, net_debt, shares,
                       scenarios, base_label, ccy):
    st.subheader("Sensitivity heatmaps")
    t1, t2 = st.tabs(["Implied FCFF growth vs WACC / TGR",
                      "Implied share price vs growth / WACC"])
    with t1:
        caption("Implied FCFF CAGR (Method 1) that reprices today's "
                   "enterprise value. Green = the market needs less growth "
                   "(favourable); red = more. Centred on the base case.")
        center = res["point"]["fcf"] * 100 if res["point"]["fcf"] is not None \
            else None
        st.plotly_chart(heatmap_fig(res["t1"], center, "%",
                                    "Terminal growth rate", "WACC",
                                    low_favorable=True), width="stretch")
    with t2:
        caption("Standard-DCF share price for each growth/WACC pair (TGR "
                   f"fixed at {pct(tgr)}). Green = above today's "
                   f"{ccy}{price:,.2f}; red = below.")
        st.plotly_chart(heatmap_fig(res["t2"], float(price), "$", "WACC",
                                    "FCFF growth", low_favorable=False,
                                    height=560), width="stretch")

    st.divider()
    st.subheader("Scenario return table")
    rows = []
    for name, g_s, w_s in scenarios:
        value = E.forward_dcf_price(fcf0, g_s, w_s, tgr, years, net_debt,
                                    shares)
        if math.isfinite(value) and value > 0:
            upside = value / price - 1
            label = ("Overvalued" if price > value * 1.15 else
                     "Undervalued" if price < value * 0.85 else "Fairly valued")
            rows.append([name, pct(g_s), pct(w_s, 2), f"{ccy}{value:,.2f}",
                         f"{upside * 100:+.1f}%", label])
        else:
            rows.append([name, pct(g_s), pct(w_s, 2), "N/A", "N/A",
                         "Not computable"])
    st.dataframe(pd.DataFrame(rows, columns=[
        "Scenario", "FCFF growth", "WACC", "Intrinsic value",
        "Upside / downside", "Verdict (±15% band)"]).set_index("Scenario"),
        width="stretch")

    st.divider()
    st.subheader("Forward FCFF paths")
    if fcf0 and fcf0 > 0:
        yrs = list(range(1, years + 1))
        paths = {name: [fcf0 * (1 + g_s) ** t / 1e6 for t in yrs]
                 for name, g_s, _ in scenarios}
        names = [s[0] for s in scenarios]
        fig = base_fig(400)
        fig.add_trace(go.Scatter(x=yrs, y=paths[names[0]], name=names[0],
                                 line=dict(color="#dc2626")))
        fig.add_trace(go.Scatter(x=yrs, y=paths[names[-1]], name=names[-1],
                                 fill="tonexty",
                                 fillcolor="rgba(37,99,235,0.12)",
                                 line=dict(color="#059669")))
        if len(names) > 2:
            fig.add_trace(go.Scatter(x=yrs, y=paths[names[1]], name=names[1],
                                     line=dict(color="#2563eb", width=3)))
        fig.add_hline(y=fcf0 / 1e6, line_dash="dot", line_color="#666",
                      annotation_text="Base FCFF")
        fig.update_layout(xaxis_title="Year",
                          yaxis_title=f"Projected FCFF ({ccy}M)")
        st.plotly_chart(fig, width="stretch")
    else:
        info("FCFF paths unavailable — no positive FCFF base.")

    st.divider()
    st.subheader("Forward projection at the consensus growth rate")
    if res["proj"] is None:
        info("No forward projection — no usable consensus growth rate or "
                "FCFF base.")
        return
    md(f"Consensus implied growth **{pct(res['consensus'])}** · FCFF "
                f"discounted at WACC **{pct(wacc, 2)}** · base is "
                f"{base_label}")
    proj = res["proj"]
    disp = pd.DataFrame({
        "Year": proj["Year"],
        "Projected FCFF": proj["fcf"].map(lambda v: f"{ccy}{v / 1e6:,.0f}M"),
        "Projected EPS": proj["eps"].map(
            lambda v: f"{ccy}{v:,.2f}" if math.isfinite(v) else "N/A"),
        "PV of FCFF": proj["pv"].map(lambda v: f"{ccy}{v / 1e6:,.0f}M"),
        "Cumulative PV": proj["cum_pv"].map(lambda v: f"{ccy}{v / 1e6:,.0f}M"),
        "Implied revenue": proj["revenue"].map(
            lambda v: f"{ccy}{v / 1e6:,.0f}M" if math.isfinite(v) else "N/A"),
    }).set_index("Year")
    st.dataframe(disp, width="stretch")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=proj["Year"], y=proj["fcf"] / 1e6,
                             name=f"Projected FCFF ({ccy}M)",
                             mode="lines+markers",
                             line=dict(color="#2563eb")), secondary_y=False)
    fig.add_trace(go.Scatter(x=proj["Year"], y=proj["cum_pv"] / 1e6,
                             name=f"Cumulative PV ({ccy}M)",
                             mode="lines+markers",
                             line=dict(color="#7c3aed")), secondary_y=False)
    if np.isfinite(proj["revenue"]).any():
        fig.add_trace(go.Scatter(x=proj["Year"], y=proj["revenue"] / 1e6,
                                 name=f"Implied revenue ({ccy}M)",
                                 mode="lines+markers",
                                 line=dict(color="#059669", dash="dot")),
                      secondary_y=True)
    fig.update_layout(template="plotly_white", height=380, xaxis_title="Year",
                      legend=dict(orientation="h", y=1.12),
                      margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(title_text=f"FCFF / cumulative PV ({ccy}M)",
                     secondary_y=False)
    fig.update_yaxes(title_text=f"Revenue ({ccy}M)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Tab 6 — toolkit
# ---------------------------------------------------------------------------
def render_toolkit(ticker, bundle, res, price, shares, net_debt, fcf0, eps,
                   wacc, coe, tgr, years, ccy):
    ev = res["ev"]

    st.subheader("Reverse P/E calculator")
    c1, c2, c3 = st.columns(3)
    current_pe = price / eps if eps and eps > 0 else None
    target_pe = c1.number_input(
        "Target P/E (x)", min_value=1.0, max_value=500.0,
        value=bounded(round(current_pe, 1), 1.0, 500.0) if current_pe else 20.0,
        step=0.5, key=f"{ticker}_target_pe")
    term_pe = c2.number_input(
        "Terminal P/E at exit (x)", min_value=1.0, max_value=60.0,
        value=bounded(round(E.terminal_pe(coe, tgr, res.get("payout", 1.0)), 1),
                      1.0, 60.0),
        step=0.5, key=f"{ticker}_term_pe",
        help="Defaults to the fundamental exit multiple payout / (CoE − TGR).")
    g_pe = E.solve_growth_for_target_pe(target_pe, coe, term_pe, years)
    with c3:
        if g_pe is None:
            st.metric("Required EPS growth", "Model bounds exceeded",
                      help=BOUNDS_TOOLTIP)
        else:
            st.metric("Required EPS growth", pct(g_pe),
                      help=f"EPS growth sustained for {years} years that "
                           f"makes {target_pe:.1f}x fair value at a "
                           f"{pct(coe, 2)} cost of equity, exiting at "
                           f"{term_pe:.1f}x.")
    hist_eps = ((bundle.get("growth") or {}).get("eps") or {}).get("baseline")
    if g_pe is not None and hist_eps is not None:
        caption(f"Justifying {target_pe:.1f}x needs {pct(g_pe)} EPS growth "
                   f"against a historical diluted-EPS CAGR of "
                   f"{pct(hist_eps)} — "
                   + ("an acceleration." if g_pe > hist_eps else
                      "below what the company has already delivered."))

    st.divider()
    st.subheader("What-if price target")
    c1, c2 = st.columns(2)
    g_wi = c1.number_input("Your FCFF growth assumption (%)", min_value=-30.0,
                           max_value=60.0,
                           value=bounded(round((res["consensus"] or 0.08) * 100,
                                               1), -30.0, 60.0),
                           step=0.5, key=f"{ticker}_wi_g") / 100.0
    w_wi = c2.number_input("Your WACC (%)", min_value=1.0, max_value=50.0,
                           value=bounded(round(wacc * 100, 2), 1.0, 50.0),
                           step=0.25, key=f"{ticker}_wi_w") / 100.0
    value = E.forward_dcf_price(fcf0, g_wi, w_wi, tgr, years, net_debt, shares)
    entry_15 = E.forward_dcf_price(fcf0, g_wi, 0.15, tgr, years, net_debt,
                                   shares)
    m1, m2, m3 = st.columns(3)
    if math.isfinite(value) and value > 0:
        m1.metric("Intrinsic value / share", f"{ccy}{value:,.2f}")
        m2.metric("Upside vs current price",
                  f"{(value / price - 1) * 100:+.1f}%")
    else:
        m1.metric("Intrinsic value / share", "N/A",
                  help="Needs positive FCFF and a WACC above the terminal "
                       "growth rate.")
    if math.isfinite(entry_15) and entry_15 > 0:
        m3.metric("Entry price for a 15% enterprise IRR", f"{ccy}{entry_15:,.2f}",
                  help="The DCF value with FCFF discounted at 15% — buying at "
                       "or below this earns about 15% a year at the "
                       "ENTERPRISE level if your growth assumption plays out. "
                       "The realised equity IRR differs with leverage.")

    st.divider()
    st.subheader("IRR calculator (enterprise level)")
    irr = st.number_input("Target IRR (%)", min_value=2.0, max_value=40.0,
                          value=15.0, step=0.5, key=f"{ticker}_irr") / 100.0
    g_irr = (E.solve_implied_fcf_growth(ev, fcf0, irr, tgr, years)
             if irr - tgr >= E.MIN_SPREAD else None)
    c1, c2, c3 = st.columns(3)
    if g_irr is None:
        c1.metric("Required FCFF growth", "Model bounds exceeded",
                  help=BOUNDS_TOOLTIP + " The target IRR must also exceed the "
                       "terminal growth rate.")
    else:
        c1.metric("Required FCFF growth", pct(g_irr),
                  help=f"FCFF growth at which the enterprise earns "
                       f"{pct(irr, 0)} a year over {years} years at today's "
                       "EV. Equity IRR is amplified above this when the "
                       "enterprise return exceeds the cost of debt, and "
                       "dampened below it otherwise.")
    hist_fcff = ((bundle.get("growth") or {}).get("fcff") or {}).get("baseline")
    c2.metric("Historical FCFF CAGR", pct(hist_fcff))
    c3.metric("Market-implied growth (at WACC)", pct(res["point"]["fcf"]))
    if g_irr is not None and hist_fcff is not None:
        caption("Where the required growth sits far above the historical "
                   "CAGR, today's price makes that IRR unlikely without a "
                   "fundamental acceleration.")

    st.divider()
    st.subheader("Earnings quality flags")
    st.dataframe(pd.DataFrame(
        earnings_quality_flags(bundle),
        columns=["Flag", "Current value", "Threshold", "Status",
                 "Why it matters"]).set_index("Flag"), width="stretch")


def earnings_quality_flags(bundle):
    """Automated accounting red flags. Pure logic so it can be unit-tested."""
    h = bundle["hist"]
    flags = []

    def add(name, value_str, threshold, ok, explanation):
        flags.append([name, value_str, threshold,
                      "Pass" if ok else "FLAG" if ok is not None
                      else "No data", explanation])

    ocf, ni, fcf_raw = bundle["ocf"], bundle["net_income"], bundle["fcf"]
    if ocf is not None and ni is not None and ni > 0:
        r = ocf / ni
        add("OCF / net income", f"{r:.2f}", ">= 0.80", r >= 0.8,
            "Earnings should be backed by operating cash, not accruals.")
    else:
        add("OCF / net income", "N/A", ">= 0.80", None,
            "Earnings should be backed by operating cash, not accruals.")

    if fcf_raw is not None and ni is not None and ni > 0:
        r = fcf_raw / ni
        add("FCF / net income", f"{r:.2f}", ">= 0.60", r >= 0.6,
            "Profit that never converts to free cash cannot fund returns to "
            "shareholders.")
    else:
        add("FCF / net income", "N/A", ">= 0.60", None,
            "Profit that never converts to free cash cannot fund returns to "
            "shareholders.")

    if bundle.get("sbc") and bundle.get("ocf") and bundle["ocf"] > 0:
        r = bundle["sbc"] / bundle["ocf"]
        add("Stock comp / operating cash flow", f"{r * 100:.1f}%", "<= 15%",
            r <= 0.15,
            "Stock compensation is a real cost added straight back into "
            "operating cash flow; a large share inflates reported FCF.")
    else:
        add("Stock comp / operating cash flow", "N/A", "<= 15%", None,
            "Stock compensation is a real cost added straight back into "
            "operating cash flow; a large share inflates reported FCF.")

    rec_g = E.series_cagr(h.get("receivables", []), 1)
    rev_g = E.series_cagr(h.get("revenue", []), 1)
    if rec_g is not None and rev_g is not None:
        add("Receivables vs revenue growth",
            f"{rec_g * 100:.1f}% vs {rev_g * 100:.1f}%",
            "receivables <= revenue + 2pp", rec_g <= rev_g + 0.02,
            "Receivables growing faster than sales can signal pulled-forward "
            "or low-quality revenue.")
    else:
        add("Receivables vs revenue growth", "N/A",
            "receivables <= revenue + 2pp", None,
            "Receivables growing faster than sales can signal pulled-forward "
            "or low-quality revenue.")

    capex_l, rev_l = h.get("capex", []), h.get("revenue", [])
    intensities = [c / r for c, r in zip(capex_l, rev_l)
                   if math.isfinite(c) and math.isfinite(r) and r > 0]
    if len(intensities) >= 3:
        latest, avg_prior = intensities[-1], float(np.mean(intensities[:-1]))
        add("Capex intensity (capex / revenue)",
            f"{latest * 100:.1f}% vs {avg_prior * 100:.1f}% avg",
            "<= 1.2x prior average", latest <= avg_prior * 1.2,
            "A sustained rise in capital intensity pressures future free cash "
            "flow margins.")
    else:
        add("Capex intensity (capex / revenue)", "N/A", "<= 1.2x prior average",
            None, "A sustained rise in capital intensity pressures future "
            "free cash flow margins.")

    nd, eb = h.get("net_debt", []), h.get("ebitda", [])
    lev = [n / e for n, e in zip(nd, eb)
           if math.isfinite(n) and math.isfinite(e) and e > 0]
    if len(lev) >= 4:
        rising3 = all(lev[i] > lev[i - 1]
                      for i in range(len(lev) - 3, len(lev)))
        add("Net debt / EBITDA trend",
            " -> ".join(f"{v:.1f}x" for v in lev[-4:]),
            "not rising 3+ consecutive years", not rising3,
            "Leverage compounding upward for years narrows the margin for "
            "error.")
    else:
        add("Net debt / EBITDA trend",
            " -> ".join(f"{v:.1f}x" for v in lev[-4:]) if lev else "N/A",
            "not rising 3+ consecutive years", None,
            "Leverage compounding upward for years narrows the margin for "
            "error.")
    return flags
