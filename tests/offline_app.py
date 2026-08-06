"""Run the real Streamlit app against fixtures instead of the network.

`streamlit run tests/offline_app.py`

Used to exercise every tab end-to-end where live market data is unavailable
(a sandbox with no egress, CI, or an offline demo). It patches only the two
seams that touch the network — `yfinance.Ticker` and the Treasury lookup —
and then hands control to the unmodified `app.main()`, so what renders is the
production UI, not a mock of it.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from rdcf import data as D                                       # noqa: E402
from tests import fixtures as fx                                 # noqa: E402

fx.install(D.yf)
D.fetch_risk_free = lambda: 0.042        # ^TNX, pinned to a plausible 10y

import app                                                       # noqa: E402

app.main()
