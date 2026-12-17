"""Problem A of APPROACH.md: where are the tables, figures and formulas?"""
from runtime import OUT, ROOT, WORK

PAGES = ROOT / "data" / "layout"  # made by layout.data
DATA = WORK / "layout"  # models and predictions
RESULTS = OUT / "layout"
SEED = 0
REGIONS = ["text", "table", "figure", "formula"]
