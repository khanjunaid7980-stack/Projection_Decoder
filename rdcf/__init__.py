"""Reverse DCF — equity research terminal.

Package layout:
  engine.py    pure valuation math (no I/O, fully unit-tested)
  data.py      yfinance fetch and normalisation
  analysis.py  cost of capital, base normalisation, the reverse DCF itself
  quality.py   data-integrity checks and the analyst memo
  ui.py        Streamlit rendering
"""

__version__ = "2.0.0"
