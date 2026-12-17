"""Look of the slides, and the few building blocks that every scene uses."""
from __future__ import annotations

import json
import os
from pathlib import Path

from manim import *
from manim_slides import Slide

from palette import COLORS

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data" / "slides" / "assets"
INCOMING = ROOT / "data" / "slides" / "incoming"  # real outputs: NAME.png fills the slot NAME (see README.md)
EXAMPLES = ROOT / "data" / "slides" / "examples"  # temporary pictures, replaced by the ones above
USE_EXAMPLES = os.environ.get("SLIDES_EXAMPLES", "1") == "1"  # 0: honest holes instead of examples

PAPER, INK, SOFT, LINE, CARD = "#FBFAF7", "#1C2430", "#5F6B7A", "#D5D3CB", "#FFFFFF"
ACCENT, WARN = "#2A78D6", "#F2C230"
NAMES = {k: k.replace("_", " ") for k in COLORS}
FONT = "Noto Sans"

config.background_color = PAPER
config.media_dir = str(ROOT / "data" / "slides" / "media")
Text.set_default(font=FONT, color=INK)


def results(path: str) -> dict:
    """A results file of the project: the numbers on the slides are read, never typed."""
    return json.loads((ROOT / "results" / path).read_text())


def outcome(path: str) -> tuple[dict, bool]:
    """(content, is it real?): the results file once it exists; until then the invented values of examples.json."""
    if (ROOT / "results" / path).exists():
        return results(path), True
    return (json.loads((Path(__file__).parent / "examples.json").read_text())[path] if USE_EXAMPLES else {}), False


def badge(size: float = 17) -> VGroup:
    """Goes on everything that was not produced by running the code."""
    t = txt("EXAMPLE, NOT A RESULT  ·  invented values", size, INK, BOLD)
    return VGroup(BackgroundRectangle(t, color=WARN, fill_opacity=1, buff=0.1), t)


FACTS = json.loads((ASSETS / "facts.json").read_text()) if (ASSETS / "facts.json").exists() else {}


def pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"  # same rounding as in the report


def txt(s: str, size: float = 24, color: str = INK, weight: str = NORMAL, width: float | None = None) -> Text:
    """Text laid out large and then reduced: Pango spaces letters badly at small sizes, but wraps long lines at large ones."""
    big = 96 if max(map(len, s.split("\n"))) < 32 else 32
    t = Text(s, font_size=big, color=color, weight=weight, line_spacing=0.7).scale(size / big)
    if width and t.width > width:
        t.scale_to_fit_width(width)
    return t


def bullets(*items: str, size: float = 24, gap: float = 0.2) -> VGroup:
    rows = VGroup()
    for s in items:
        t = txt("|   " + s.replace("\n", "\n     "), size)
        t[0].set_opacity(0)  # the bar gives every row the same height; the dot takes its place
        rows.add(VGroup(Dot(t[0].get_center(), radius=0.05, color=ACCENT), t))
    return rows.arrange(DOWN, aligned_edge=LEFT, buff=gap)


def picture(name: str, height: float | None = None, width: float | None = None, frame: bool = True,
            pixels: bool = False) -> Group:
    """An image of data/slides/assets/ with a thin border: Group(image, border)."""
    path = ASSETS / f"{name}.png"
    if not path.exists():
        return pending(name, "run prepare.py again", width or 1.5 * (height or 2), height or 0.5)
    im = ImageMobject(str(path))
    if pixels:
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    if height:
        im.scale_to_fit_height(height)
    if width and (not height or im.width > width):
        im.scale_to_fit_width(width)
    return Group(im, SurroundingRectangle(im, buff=0, color=LINE, stroke_width=1.5 if frame else 0))


def pending(title: str, what: str, width: float = 5, height: float = 3.5) -> Group:
    """An honest hole: this result does not exist yet."""
    box = DashedVMobject(Rectangle(width=width, height=height, color=SOFT, stroke_width=2), num_dashes=60)
    label = VGroup(txt("NOT RUN YET", 15, SOFT, BOLD), txt(title, 22, INK, BOLD), txt(what, 17, SOFT))
    label.arrange(DOWN, buff=0.15)
    if label.width > width - 0.3:
        label.scale_to_fit_width(width - 0.3)
    if label.height > height - 0.1:
        label.scale_to_fit_height(height - 0.1)
    return Group(box, label.move_to(box))


def slot(name: str, title: str, what: str, width: float = 5, height: float = 3.5) -> Group:
    """The output of an approach: incoming/NAME.png once it exists; until then an example (the mark is part of the
    picture: see examples.py), or a hole when examples are off."""
    path = INCOMING / f"{name}.png"
    if not path.exists() and USE_EXAMPLES:
        path = EXAMPLES / f"{name}.png"
    if not path.exists():
        return pending(title, what, width, height)
    im = ImageMobject(str(path)).scale_to_fit_height(height)
    if im.width > width:
        im.scale_to_fit_width(width)
    return Group(im, SurroundingRectangle(im, buff=0, color=LINE, stroke_width=1.5))


def region(page: Mobject, box: list[float], label: str, named: bool = False) -> VGroup:
    """A colored box on a page image; box = x, y, w, h as shares of the page."""
    x, y, w, h = box
    r = Rectangle(width=w * page.width, height=h * page.height, color=COLORS[label], stroke_width=2.5,
                  fill_color=COLORS[label], fill_opacity=0.18)
    r.move_to(page.get_corner(UL) + RIGHT * (x + w / 2) * page.width + DOWN * (y + h / 2) * page.height)
    out = VGroup(r)
    if named:
        out.add(tag(label, 12).next_to(r, UP, buff=0, aligned_edge=LEFT))
    return out


def tag(label: str, size: float = 16) -> VGroup:
    t = txt(NAMES[label], size, WHITE if label != "handwritten_latin" else INK, BOLD)
    return VGroup(BackgroundRectangle(t, color=COLORS[label], fill_opacity=1, buff=0.06), t)


def legend(labels: list[str], size: float = 18, names: dict | None = None, colors: dict | None = None) -> VGroup:
    return VGroup(*[
        VGroup(Square(0.18, color=(colors or COLORS)[k], fill_opacity=1, stroke_width=0),
               txt((names or NAMES)[k], size)).arrange(RIGHT, buff=0.12)
        for k in labels]).arrange(RIGHT, buff=0.4)


def bars(rows: list[tuple[str, float]], width: float = 6, thick: float = 0.36, gap: float = 0.26, top: float = 1,
         highlight: set[int] = frozenset(), size: float = 20, show=pct) -> VGroup:
    """Horizontal bars from zero, with the name on the left and the value at the end: VGroup(row, ...)."""
    out = VGroup()
    for i, (name, value) in enumerate(rows):
        bar = Rectangle(width=max(width * value / top, 0.02), height=thick, stroke_width=0, fill_opacity=1,
                        fill_color=ACCENT if i in highlight or not highlight else "#A9B4C2")
        bar.move_to(DOWN * i * (thick + gap), aligned_edge=LEFT)
        label = txt(name, size).next_to(bar, LEFT, buff=0.2)
        out.add(VGroup(label, bar, txt(show(value), size, weight=BOLD).next_to(bar, RIGHT, buff=0.15)))
    return out


class Page(Slide):
    """One section of the talk. `head` clears the screen and writes a new title."""
    skip_reversing = True  # no reversed videos: half the rendering time

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, output_folder=ROOT / "data" / "slides" / "deck", **kwargs)

    def head(self, title: str, source: str = "", notes: str = "") -> None:
        old = [m for m in self.mobjects]
        if old:
            self.next_slide(notes=notes)
            self.play(*[FadeOut(m) for m in old], run_time=0.4)
        elif notes:
            self.next_slide(notes=notes)
        t = txt(title, 36, weight=BOLD, width=13.2).to_corner(UL, buff=0.45)
        self.title = t
        self.play(FadeIn(t, shift=RIGHT * 0.2), run_time=0.5)
        if source:
            self.add(txt(source, 13, SOFT, width=13.2).to_corner(DL, buff=0.22))

    def step(self, *animations, notes: str = "", **kw) -> None:
        """Wait for the speaker, then play."""
        self.next_slide(notes=notes)
        self.play(*animations, **kw)
