"""
EAR Momentum — Global Configuration
"""
from datetime import date

# ── Time Range ──────────────────────────────────────────────────────
START_DATE = "2010-01-01"
END_DATE   = "2025-12-31"

# ── EAR Window ──────────────────────────────────────────────────────
# Window around earnings announcement date (t=0 = first trading day
# after announcement).  [-1, +3] gives 5 trading days.
EAR_WINDOW_BEFORE = 1   # days before t=0
EAR_WINDOW_AFTER  = 3   # days after  t=0

# ── Momentum Parameters ────────────────────────────────────────────
MOM_LOOKBACK_MONTHS = 12   # total lookback
MOM_SKIP_MONTHS     = 1    # skip most recent month (for traditional mom)

# ── Portfolio Construction ──────────────────────────────────────────
N_GROUPS     = 5       # quintiles (set to 10 for deciles)
REBAL_FREQ   = "ME"    # month-end rebalancing  (pandas offset alias)

# ── Benchmark ───────────────────────────────────────────────────────
BENCHMARK_TICKER = "SPY"

# ── Paths ───────────────────────────────────────────────────────────
DATA_DIR   = "data"
OUTPUT_DIR = "output"

# ── Misc ────────────────────────────────────────────────────────────
MIN_EARNINGS_PER_YEAR = 2   # minimum EAR events to compute EAR_12M
RANDOM_SEED = 42
