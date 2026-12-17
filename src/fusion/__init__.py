"""Problems A and B put together: a page in, labelled regions out (APPROACH.md, section 6)."""
from runtime import OUT, ROOT
from writing import CLASSES

RESULTS = OUT / "fusion"
REAL = ROOT / "data" / "real"  # our own course pages
LABELS = CLASSES + ["table", "figure", "formula"]  # code in the label maps = position + 1; 0 = nothing
UNKNOWN = len(LABELS) + 1
