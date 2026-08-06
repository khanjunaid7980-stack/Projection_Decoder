# Reverse DCF

A free Streamlit equity-research terminal that answers one question: **what
growth rate is already priced into this stock?**

A normal DCF asks you to forecast a decade of cash flows and then tells you
what the company is worth. That forecast is the weakest link in the chain.
This tool inverts the problem — it takes the market price as given and solves
for the growth rate that price requires. The output is a testable claim
("this needs 13% a year for ten years") rather than a guess, and it can be
scored against what the company has actually delivered and what analysts
actually forecast.

Enter a ticker; everything is fetched from Yahoo Finance via `yfinance`. No
API keys, no logins, no paid data.

---

## What it does

**Three return-consistent reverse-DCF methods.** Each solves for the constant
growth that makes today's traded value exactly repay the investor their
required return, so the three answers are directly comparable:

| Method | Solves | Against | Discounted at | Terminal |
|---|---|---|---|---|
| FCFF-based | FCFF growth | enterprise value | WACC | Gordon growth |
| Earnings-based | diluted EPS growth | share price | CAPM cost of equity | fundamental exit P/E = payout / (CoE − TGR) |
| EV/EBITDA exit | business growth | enterprise value | WACC | exit multiple × year-N EBITDA |

The three are blended into a quality-weighted consensus, with weights driven
by FCF sign and cash conversion.

**Scored against two independent yardsticks.** Implied growth is compared with
the company's own historical CAGR *measured to the trailing twelve months*,
and separately with sell-side consensus (forward EPS, next-year and long-term
growth estimates, mean price target). Where those two disagree is usually
where the argument is.

**Stress-tested.** A vectorised Monte Carlo re-solves all three methods across
thousands of trials, sampling a shared rate shock across WACC and cost of
equity, terminal growth, and lognormal cash-flow bases and exit multiples.

**Told when not to trust it.** Before any number is presented, the app checks
currency consistency, EPS-to-share-count coherence, market-cap agreement,
statement staleness, EBITDA/EBIT sanity, debt definition (Yahoo's summary
total debt often folds in operating leases), base-year quality, growth-series
stability, and terminal-value dominance. Warnings drive a confidence badge in
the header.

Six tabs: company snapshot, historical deep dive, reverse-DCF results, Monte
Carlo, sensitivity and scenarios, and an analyst toolkit (reverse P/E,
what-if price target, enterprise IRR, earnings-quality flags). A one-page
Markdown memo is downloadable from any run.

## Things it gets right that are easy to get wrong

- **Invested capital is measured from operating assets**, not book equity.
  Starbucks carries roughly −$8bn of book equity after decades of buybacks;
  the `equity + debt − cash` route gives it a ~$4.8bn capital base and a 67%
  ROIC, which is an artefact, not a return. Working from
  `(total assets − cash) − non-interest-bearing current liabilities` gives a
  defensible ~17%.
- **Growth baselines are anchored on the LTM**, not the last fiscal year.
  Measured to its FY25 restructuring trough, Starbucks' EPS "history" is
  −16.8% a year; measured to the LTM it has already recovered to, it is −4.1%.
  The first number would benchmark a recovering company against its worst
  moment.
- **The exit multiple defaults to the company's own current EV/EBITDA**, so
  Method 3 solves for growth rather than silently pricing in a de-rating the
  user never chose.
- **The two terminal assumptions are reconciled.** The Gordon terminal is
  restated as the EV/EBITDA multiple it corresponds to, which is usually the
  entire explanation for any gap between Methods 1 and 3.
- **Banks and insurers are refused, loudly.** For a lender, debt is raw
  material rather than financing, so enterprise value and FCFF have no
  economic meaning.
- **Terminal-value share is always shown.** A DCF with 85% of its value beyond
  the forecast horizon is an assertion about eternity, and says so.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy a free copy: fork this repo, go to <https://share.streamlit.io>,
connect GitHub, pick the repo with `app.py` as the main file, and click
Deploy.

## Layout

```
app.py              Streamlit shell — widgets, caching, page assembly
rdcf/engine.py      valuation math: PV, solvers, Monte Carlo, growth stats
rdcf/data.py        yfinance fetch and normalisation into a flat bundle
rdcf/analysis.py    cost of capital, base normalisation, the reverse DCF
rdcf/quality.py     data-integrity checks and the analyst memo
rdcf/ui.py          formatting, charts, tab renderers
tests/              pytest suite (80 tests) + offline fixtures
```

`engine.py` is free of Streamlit, yfinance and network access, so the maths
is unit-testable in milliseconds.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

Three layers:

- **`test_engine.py`** — the maths. Solvers are checked by round-trip (solve
  for growth, re-value, recover the original enterprise value), PV formulas
  against explicit summation, Monte Carlo for reproducibility and for a
  median that tracks its own point estimate.
- **`test_pipeline.py`** — fixtures through fetch, cost of capital, ROIC,
  signals and memo, including regression tests pinning the negative-equity
  ROIC fix and the LTM-anchored growth baseline.
- **`test_app_render.py`** — the whole Streamlit script executed headlessly
  via `AppTest` for each fixture ticker, asserting no exception escapes any
  tab.

Fixtures in `tests/fixtures.py` reproduce exactly what `yfinance` returns
(row-labelled statement frames, newest-first columns, Yahoo's sign
conventions) so the real parsing code is exercised without a network call.
They cover a healthy company (Starbucks, from its FY22–FY25 10-Ks and FY26
quarterlies), a cash burner with no EBITDA row and negative equity, a
pence-quoted London listing, a bank, and a symbol with no data at all.

To click through the app with no market-data access:

```bash
streamlit run tests/offline_app.py
```

This patches only the two network seams and hands control to the unmodified
`app.main()`, so what renders is the production UI.

## Limitations

- Yahoo's free statements cover roughly four to five fiscal years, so 5Y and
  10Y CAGRs are frequently unavailable and growth baselines rest on a short
  window.
- Yahoo data quality varies by ticker, especially outside large-cap US names.
  The integrity panel is there because of this, not in spite of it.
- The earnings method treats EPS as distributable, which overstates value for
  companies that must reinvest heavily; the fundamental exit P/E derived from
  the sustainable payout ratio partly offsets this.
- Operating leases are inconsistently included in Yahoo's debt figures. The
  app flags a large discrepancy but cannot resolve it for you — override net
  debt when it matters.

Not investment advice. This is a tool for framing market expectations.
