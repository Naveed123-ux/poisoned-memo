"""Settings shared by every step, so they are fixed in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "SAML-D.csv"
PARQUET = ROOT / "data" / "processed" / "samld.parquet"
ALERTS = ROOT / "data" / "processed" / "alerts.parquet"
TABLES = ROOT / "results" / "tables"

# Time split by week (SAML-D runs 2022-10-07 to 2023-08-23, 47 weeks).
# First 28 weeks = train, 2-week gap (labels arrive late in real banks), rest = test.
TRAIN_WEEKS = 28
GAP_WEEKS = 2

# High-risk locations as listed by the SAML-D authors, NOT chosen by looking at
# laundering rates in the data (that would leak the label into the rules).
HIGH_RISK = ["Mexico", "Turkey", "Morocco", "UAE"]

# Cash reporting threshold used for the structuring rule (deposits kept just under it).
CASH_THRESHOLD = 10_000
