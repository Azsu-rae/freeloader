"""Colors of the labels, apart from theme.py so that scripts can use them without loading manim."""
# One color per label, the same in every slide. The four writing colors are told apart by color-blind people too
# (checked); the layout ones always carry their name.
COLORS = {
    "printed_latin": "#2A78D6", "printed_arabic": "#4A3AA7",
    "handwritten_latin": "#EDA100", "handwritten_arabic": "#1BAF7A",
    "text": "#5F6B7A", "table": "#B3261E", "figure": "#C2408A", "formula": "#0E7C86",
}
