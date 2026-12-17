"""Problem B of APPROACH.md: what kind of writing is this (printed / handwritten, Latin / Arabic)?"""
from runtime import OUT, ROOT, WORK

BANK = ROOT / "data" / "writing" / "bank"  # the text lines
DATA = WORK / "writing"
RESULTS = OUT / "writing"
SEED = 0

CLASSES = ["printed_latin", "printed_arabic", "handwritten_latin", "handwritten_arabic"]
# Independent sources per class. Cross-source test: learn on group 1, test on group 2, then the reverse.
SOURCES = {
    "g1": {"printed_latin": "rvl_print", "printed_arabic": "openiti",
           "handwritten_latin": "rimes", "handwritten_arabic": "khatt"},
    "g2": {"printed_latin": "doclaynet", "printed_arabic": "freococo",
           "handwritten_latin": "iam", "handwritten_arabic": "ifnenit"},
    "extra": {"printed_latin": "rendered_fr", "printed_arabic": "rendered_ar",
              "handwritten_latin": "rvl_hand"},
}
CLASS_OF = {src: cls for group in SOURCES.values() for cls, src in group.items()}
