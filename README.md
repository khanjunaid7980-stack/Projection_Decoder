# Reverse DCF Terminal

An interactive, terminal-only reverse discounted-cash-flow tool. Instead of
asking *"what is this stock worth?"*, it asks the more answerable question:
**"what growth rate is the market already pricing in at today's price?"** —
then tells you whether that expectation is aggressive, anchored, or
pessimistic relative to the company's own history.

Completely free to run: all data comes from Yahoo Finance via the
[`yfinance`](https://pypi.org/project/yfinance/) library. No API keys, no
logins, no paid subscriptions, no cloud services. All computation is local,
and nothing is written to disk.

## Install

```bash
pip install -r requirements.txt        # yfinance, numpy, scipy, tabulate
```

## Run

```bash
python3 reverse_dcf.py            # prompts for a ticker
python3 reverse_dcf.py NKE        # or pass it directly
```

## What it does

1. **Fetches everything automatically** for the ticker: price, shares,
   debt/cash (→ net debt → enterprise value), LTM revenue / EBITDA / EBIT /
   net income / operating cash flow / capex (→ FCF) / diluted EPS, beta,
   effective tax rate, and historical revenue & FCF CAGRs from annual
   statements. Anything that can't be fetched is flagged and requested from
   you — never silently zeroed. You can also override any fetched figure
   before the analysis runs.

2. **Asks for model parameters** with sensible defaults (just press Enter):
   forecast period [10y], risk-free rate [live US 10-year yield via `^TNX`],
   equity risk premium [5.5%], optional WACC override (otherwise CAPM,
   floored at 6% / capped at 18%), terminal growth [2.5%], terminal
   EV/EBITDA exit multiple [12x], Monte Carlo trials [2000].

3. **Back-solves implied growth three ways** (bisection over −50%…+150%,
   300 iterations):
   - **Method 1 — FCF vs enterprise value** with a Gordon Growth terminal value
   - **Method 2 — EPS vs share price** with a terminal P/E of
     1/(cost of equity − TGR), capped at 35x
   - **Method 3 — EV/EBITDA exit multiple** (direct formula: the EBITDA CAGR
     needed for year-N EBITDA to equal EV ÷ exit multiple)

4. **Monte Carlo simulation** across all three methods at once, sampling
   WACC ~ N(base, 1.0%), TGR ~ U(1.5%, 3.5%), base FCF ~ N(base, 10%),
   base EPS ~ N(base, 8%), and the exit multiple ~ Triangular(m−3, m, m+4).
   Reports P10/P25/P50/P75/P90, mean, standard deviation, and the share of
   trials implying aggressive (>15%), achievable (8–15%), modest (0–8%), or
   declining (<0%) growth.

5. **Forward projection** at the consensus implied rate (median of the three
   method medians): year-by-year FCF, EPS, PV, cumulative PV — plus the
   revenue the company would need in years 5 and 10 at a constant FCF margin.

6. **Sensitivity tables**: implied FCF growth across WACC × TGR, and implied
   stock price across assumed growth × WACC.

7. **Signal**: each method's implied growth is compared with the company's
   historical CAGR and labelled **PRICED FOR OUTPERFORMANCE** (more than
   3 pp above history), **FAIRLY ANCHORED** (within ±3 pp), or **PRICED FOR
   DECLINE** (more than 3 pp below), with one overall verdict.

## Edge handling

- Negative LTM FCF → substitutes the NOPAT proxy EBIT × (1 − tax rate) and
  flags the substitution loudly.
- Negative EPS / EBITDA, WACC ≤ terminal growth, division by zero, and
  unbracketed solutions all produce explicit messages (e.g. *"No
  convergence: market may be pricing in growth beyond model bounds"*)
  instead of crashes or silent zeros.
- Total runtime is printed at the end.

## Notes

- Yahoo's free annual statements usually cover ~4–5 fiscal years, so the
  "5-year" historical CAGRs use the longest span available (the actual span
  is shown in the output).
- This is an analytical toy for framing market expectations, not investment
  advice.
