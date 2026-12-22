"""The slides. One class per section, so that sections can be moved, dropped or rendered alone.

The order of the talk is TALK, then BACKUP (for questions). Speaker notes are in `notes=` and shown by the presenter view.
Every number comes from results/ or the manifests, or is named in README.md. Nothing is shown for what has not been trained.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from theme import *  # noqa: E402,F403  (manim's own convention)

TALK = ["Opening", "Platform", "Problem", "Evolution", "Datasets", "Licences", "Patches", "LocalPatterns", "Gradients",
        "Handcrafted", "Shortcut", "OutOfBag", "OutOfFold", "Ensembles", "Autoencoder", "Scoreboard", "LookAtImages",
        "Corrections", "TwoQuestions", "CrossSource", "FrozenFeatures", "Closing"]
BACKUP = ["Backup", "IdeasSetAside", "ComposedPages", "LayoutBaseline", "Distillation", "Fusion", "Cost", "Targets"]
DECK = TALK + BACKUP
WRITING = ["printed_latin", "printed_arabic", "handwritten_latin", "handwritten_arabic"]
LAYOUT = ["text", "table", "figure", "formula"]


def paired(rows: list[tuple[str, float, float]], keys: tuple[str, str], width: float = 6) -> VGroup:
    """Two thin bars per row: the main score in color, the other in gray."""
    out = VGroup()
    for i, (name, main, other) in enumerate(rows):
        a, b = (Rectangle(width=max(width * v, 0.02), height=0.24, stroke_width=0, fill_opacity=1, fill_color=c)
                for v, c in ((main, ACCENT), (other, MUTED)))
        a.move_to(DOWN * i * 0.78, aligned_edge=LEFT)
        b.next_to(a, DOWN, buff=0.04, aligned_edge=LEFT)
        out.add(VGroup(txt(name, 20).next_to(VGroup(a, b), LEFT, buff=0.2).set_y((a.get_y() + b.get_y()) / 2), a, b,
                       txt(pct(main, 0), 18, weight=BOLD).next_to(a, RIGHT, buff=0.12),
                       txt(pct(other, 0), 16, SOFT).next_to(b, RIGHT, buff=0.12)))
    key = legend(["main", "other"], 18, {"main": keys[0], "other": keys[1]}, {"main": ACCENT, "other": MUTED})
    return VGroup(out, key.next_to(out, DOWN, buff=0.35))


def table(rows: list[tuple], xs: list[float], top: float = 2.3, step: float = 0.72, size: float = 19, right: float = 6.7) -> VGroup:
    """Rows of text under a small gray header, first column in bold: VGroup(header, row, ...). xs: left edge of each column."""
    out = VGroup()
    for i, cells in enumerate(rows):
        y, row = top - i * step, VGroup()
        for j, (x, c) in enumerate(zip(xs, cells)):
            if c:
                room = (xs[j + 1] if j + 1 < len(xs) else right) - x - 0.2
                row.add(txt(c, size if i else 17, INK if i else SOFT, BOLD if i and not j else NORMAL, room).move_to([x, y, 0], aligned_edge=LEFT))
        row.add(Line([xs[0], y - step / 2, 0], [right, y - step / 2, 0], color=LINE, stroke_width=1.5))
        out.add(row)
    return out


def box(title: str, sub: str = "", color: str = LINE, width: float = 3.7, height: float = 1.2) -> VGroup:
    t = VGroup(txt(title, 21, weight=BOLD, width=width - 0.3))
    if sub:
        t.add(txt(sub, 16, SOFT, width=width - 0.3))
    frame = RoundedRectangle(width=width, height=height, corner_radius=0.1, color=color, fill_color=CARD, fill_opacity=1)
    return VGroup(frame, t.arrange(DOWN, buff=0.1))


def about(name: str, rows: list[tuple[str, str]], size: float = 18) -> VGroup:
    """What to know about a dataset: name, then label and text."""
    out = VGroup(txt(name, 25, ACCENT, BOLD))
    for k, v in rows:
        out.add(VGroup(txt(k, 14, SOFT), txt(v, size)).arrange(DOWN, buff=0.06, aligned_edge=LEFT))
    return out.arrange(DOWN, buff=0.19, aligned_edge=LEFT)


def stack(*names: str, width: float, gap: float = 0.14) -> Group:
    """Text lines one under the other, at the same width or smaller."""
    return Group(*[picture(n, height=0.5, width=width) for n in names]).arrange(DOWN, buff=gap, aligned_edge=LEFT)


class Opening(Page):
    def construct(self):
        title = txt("What is on this page, and who should read it?", 44, weight=BOLD, width=12.5)
        sub = txt("Labelling the regions of scanned and photographed course documents", 25, SOFT)
        who = txt("Pattern Recognition project  ·  M2 I2A  ·  UMBB", 20, SOFT)
        VGroup(title, sub, who).arrange(DOWN, buff=0.4).shift(UP * 1.2)
        strip = Group(*[picture(f"patch_{c}_{i}", width=2.6, pixels=True) for i, c in enumerate(WRITING)])
        strip.arrange(RIGHT, buff=0.3).shift(DOWN * 1.9)
        self.play(FadeIn(title, shift=UP * 0.2), run_time=0.8)
        self.play(FadeIn(sub), FadeIn(who), LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in strip], lag_ratio=0.2))


class Platform(Page):
    def construct(self):
        self.head("The goal: a platform where students share their courses",
                  notes="The platform is the long-term goal. Our project is the second box.")
        names = [("Photos and scans", "notes, slides, exercises, exams"), ("What is where?", "our project"),
                 ("The right reader", "text, table, formula..."), ("Study tools", "search, summaries, questions")]
        chain = VGroup(*[box(a, b, ACCENT if i == 1 else LINE, 2.85, 1.3) for i, (a, b) in enumerate(names)]).arrange(RIGHT, buff=0.55)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.06, color=SOFT, stroke_width=3, max_tip_length_to_length_ratio=0.3)
                          for a, b in zip(chain, chain[1:])])
        VGroup(chain, arrows).shift(UP * 1.1)
        self.play(FadeIn(chain[0]))
        for i in range(3):
            self.step(GrowArrow(arrows[i]), FadeIn(chain[i + 1], shift=RIGHT * 0.2), run_time=0.7)
        self.step(FadeIn(txt("A picture of a page cannot be searched, summarized or questioned.\n"
                             "Each page must first become text, with its tables, figures and formulas in place.", 24).shift(DOWN * 1.5)))

        self.head("The problem is scale", "Our own measures, on one 12-thread processor: 5.5 s and 20 ms per page. "
                  "100,000 pages is an example (1,000 students, 100 pages each), not a forecast",
                  notes="We have not measured a large vision-language model ourselves: the comparison is planned. The bars are two networks "
                        "that we did measure. A vision-language model has billions of parameters, so it is far above both.")
        left = VGroup(txt("The direct way: one large vision-language\nmodel reads every page", 23, weight=BOLD),
                      bullets("slow, and paid again for every page", "least reliable on what we will receive:\nArabic handwriting, phone photos,\nArabic and French mixed", size=21))
        left.arrange(DOWN, buff=0.35, aligned_edge=LEFT).to_edge(LEFT, buff=0.6).shift(UP * 0.9)
        self.play(FadeIn(left))
        pages, day = 100_000, 86_400
        chart = bars([("DINOv2-small\n22 M parameters", pages * 5.5 / day), ("YOLO11n\n2.6 M parameters", pages * 0.020 / day)], width=2.6,
                     top=pages * 5.5 / day, thick=0.6, gap=0.45, size=19, highlight={0},
                     show=lambda d: f"{d:.1f} days" if d > 1 else f"{d * 1440:.0f} minutes")
        right = VGroup(txt("Reading 100,000 pages once, even with small networks", 20, weight=BOLD, width=5.6), chart).arrange(DOWN, buff=0.4)
        self.step(FadeIn(right.to_edge(RIGHT, buff=0.5).shift(UP * 0.9)))
        self.step(FadeIn(txt("So: something very light on every page,\nand the heavy readers only where they are needed.", 24, weight=BOLD)
                         .to_edge(DOWN, buff=1.1)))


class Problem(Page):
    def construct(self):
        self.head("One page, several kinds of content",
                  "Page: DocLayNet, with its true boxes (human annotation, not a model output)",
                  notes="These boxes are the truth from the dataset. The goal is to find them automatically.")
        page = picture("layout_page", height=6.1).to_edge(LEFT, buff=0.7).shift(DOWN * 0.2)
        self.play(FadeIn(page))
        why = {"text": "a text reader, but which one?", "table": "a table reader", "figure": "kept as an image",
               "formula": "a formula-to-LaTeX reader"}
        rows = VGroup(*[VGroup(tag(k, 20), Arrow(LEFT * 0.4, RIGHT * 0.4, buff=0, color=SOFT, stroke_width=3),
                               txt(v, 23)).arrange(RIGHT, buff=0.25) for k, v in why.items()])
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).next_to(page, RIGHT, buff=0.9).shift(UP * 1.2)
        for row, k in zip(rows, LAYOUT):
            found = [region(page[0], b["box"], k) for b in FACTS["layout_boxes"] if b["region"] == k]
            self.step(*[Create(r) for r in found], FadeIn(row, shift=RIGHT * 0.2), run_time=0.9)
        self.head("The label decides who reads the region", "Text readers: Tesseract and TrOCR, existing models used as they are",
                  notes="French and English are one class: they share their letters, the language is found after reading.")
        rows = [("region", "goes to", ""), ("printed Latin", "Tesseract, French or English", "same letters: one class"),
                ("printed Arabic", "Tesseract, Arabic", ""), ("handwritten Latin", "TrOCR", ""),
                ("handwritten Arabic", "no good ready-made reader known", "an open problem"),
                ("formula", "a formula-to-LaTeX model", "frequent in science courses"), ("table", "a table-structure model", ""),
                ("figure", "kept as an image, with a caption", "charts, diagrams and photos together")]
        self.play(FadeIn(table(rows, [-6.5, -2.9, 2.1], 2.3, 0.68, 20)))


class Evolution(Page):
    def construct(self):
        self.head("Our first idea: classify course documents", notes="The last row became the main scientific thread of the project.")
        self.play(FadeIn(txt("Exercise sheet, exam, solution, slides or notes? And in which language?", 23).move_to([-6.5, 2.35, 0], aligned_edge=LEFT)))
        rows = [("problem", "why it matters"), ("No data", "no public dataset has the classes \"exam\" or \"solution\""),
                ("Not visible", "one word in the title separates them: a question of text, not of image"),
                ("Two questions in one", "French and English share their script: that is language, not writing"),
                ("Class tied to dataset", "Arabic always handwritten, Latin nearly always printed:\na model can score high by recognizing the dataset")]
        t = table(rows, [-6.5, -2.9], 1.6, 0.95, 21)
        self.play(FadeIn(t[0]))
        for r in t[1:]:
            self.step(FadeIn(r, shift=RIGHT * 0.2), run_time=0.5)

        self.head("How the question changed", notes="Step 3 is the group's idea: it joined the separate pieces.")
        steps = [("1. Repair the classes", "script on small patches of text"),
                 ("2. Drop image search", "nobody saw its use; find tables, figures and formulas instead"),
                 ("3. Cut the page into regions", "a fast first stage names each region and sends it to its reader"),
                 ("4. Fix the classes", "four kinds of writing, table, figure, formula")]
        rows = VGroup()
        for i, (a, b) in enumerate(steps):
            card = RoundedRectangle(width=12.4, height=0.95, corner_radius=0.1, color=ACCENT if i == 2 else LINE, fill_color=CARD, fill_opacity=1)
            card.move_to(UP * (2.05 - i * 1.15))
            rows.add(VGroup(card, txt(a, 23, weight=BOLD).move_to(card.get_left() + RIGHT * 0.3, aligned_edge=LEFT),
                            txt(b, 20, width=7.2).move_to(card.get_left() + RIGHT * 4.9, aligned_edge=LEFT)))
        self.play(FadeIn(rows[0]))
        for r in rows[1:]:
            self.step(FadeIn(r, shift=DOWN * 0.2), run_time=0.6)
        self.step(FadeIn(txt("From \"what is this document?\" to \"what is each region, and who should read it?\"", 24, weight=BOLD).to_edge(DOWN, buff=0.8)))


class Datasets(Page):
    def construct(self):
        self.head("The data: no dataset has our labels, so we combine several", "Sizes after removing copies: 248 pages of RVL-CDIP and 450 of DocLayNet",
                  notes="The experiments of this talk use the first four rows. The others were added afterwards, so that each class has two independent sources.")
        rows = [("dataset", "what it holds", "size", "gives us"),
                ("RVL-CDIP", "scanned American company papers", "399,752 pages", "printed and handwritten Latin"),
                ("KHATT", "Arabic paragraphs, about 1,000 writers", "11,427 lines", "handwritten Arabic"),
                ("IFN/ENIT", "names of Tunisian towns, 411 writers", "32,480 words", "handwritten Arabic"),
                ("Rendered by us", "software translations, 23 fonts", "24,000 lines", "printed Arabic and French"),
                ("DocLayNet", "PDF pages with boxes drawn by hand", "80,413 pages", "tables, figures, formulas, print"),
                ("OpenITI", "scans of Arabic books, 8 typefaces", "933 pages", "printed Arabic"),
                ("freococo", "pages of 11 Arabic religious works", "3,032 pages", "printed Arabic"),
                ("RIMES", "letters written by volunteers, French", "12,104 lines", "handwritten Latin"),
                ("IAM", "copied texts, English", "10,373 lines", "handwritten Latin")]
        t = table(rows, [-6.5, -4.3, 0.75, 3.0], 2.45, 0.56, 18)
        self.play(FadeIn(t[:5]), FadeIn(txt("used in these\nexperiments", 13, ACCENT, BOLD).rotate(PI / 2).move_to([-6.8, 1.0, 0])))
        self.step(FadeIn(t[5:]), FadeIn(txt("for the next stage", 13, SOFT, BOLD).rotate(PI / 2).move_to([-6.8, -1.5, 0])))

        self.head("RVL-CDIP: print and handwriting, from old office papers", "Pages: RVL-CDIP, test set")
        pages = Group(*[picture(f"b1_{n}_page", height=5.3) for n in ("printed", "handwritten")]).arrange(RIGHT, buff=0.25)
        pages.to_edge(LEFT, buff=0.6).shift(DOWN * 0.15)
        info = about("RVL-CDIP", [("content", "tobacco company papers, 16 classes"), ("we use", "dense printed pages,\nand the class \"handwritten\""),
                                  ("split", "the official one: 80 / 10 / 10"), ("watch out", "small: text is 10 to 15 pixels high.\nThe label is for the whole page:\n"
                                  "\"handwritten\" pages also hold print")])
        self.play(FadeIn(pages))
        self.step(FadeIn(info.next_to(pages, RIGHT, buff=0.5)))

        self.head("Handwritten Arabic: KHATT and IFN/ENIT", "Test images, as received", notes="Two sources with different writers, forms and scanners, so that the class is not one dataset.")
        khatt = stack(*[f"raw_khatt_{i}" for i in range(3)], width=5.9)
        words = Group(*[picture(f"raw_ifnenit_{i}", height=0.5, width=1.85) for i in range(6)]).arrange_in_grid(2, 3, buff=0.15)
        a = about("KHATT", [("content", "paragraphs copied on forms, cut into lines"), ("split", "by writer: 8,040 / 1,482 / 1,905 lines"),
                            ("watch out", "our copy has no test set: we use its validation set")], 17)
        b = about("IFN/ENIT", [("content", "isolated words, black and white only"), ("split", "sets a to c, d, e"),
                               ("watch out", "no gray levels at all: easy to recognize by mistake")], 17)
        khatt.move_to([-3.5, 1.55, 0]); words.move_to([3.4, 1.55, 0])
        self.play(FadeIn(khatt), FadeIn(a.next_to(khatt, DOWN, buff=0.45).align_to([-6.45, 0, 0], LEFT)))
        self.step(FadeIn(words), FadeIn(b.next_to(khatt, DOWN, buff=0.45).align_to([0.45, 0, 0], LEFT)))

        self.head("Printed Arabic: we had none, so we made some, then found books", "OpenITI: Algerian lithographed typeface, then Bulaq. Right: freococo (Sharh al-Sunnah)",
                  notes="French is rendered in exactly the same way, so that 'looks rendered' never means 'is Arabic'.")
        made = stack("raw_rendered_arabic_0", "raw_rendered_arabic_1", "raw_rendered_latin_0", "raw_rendered_latin_1", width=4.6)
        left = Group(txt("Rendered by us", 25, ACCENT, BOLD), made, bullets("French made in the same way, so that\n\"computer-made\" never means \"Arabic\"",
                     "split by software: no sentence\nin two sets", size=17)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        left.to_edge(LEFT, buff=0.6).shift(DOWN * 0.1)
        self.play(FadeIn(left))
        books = Group(*[picture(n, height=4.4) for n in ("openiti_algerian", "openiti_bulaq", "freococo_page")]).arrange(RIGHT, buff=0.18)
        if books.width > 7.9:
            books.scale_to_fit_width(7.9)
        caps = VGroup(txt("OpenITI: real scans", 18, SOFT).next_to(books[:2], DOWN, buff=0.12), txt("freococo", 18, SOFT).next_to(books[2], DOWN, buff=0.12))
        self.step(FadeIn(Group(books, caps).to_edge(RIGHT, buff=0.35).shift(UP * 0.05)))

        self.head("Handwritten Latin: RIMES and IAM", "Test lines, as received", notes="Added because the handwritten pages of RVL-CDIP are a weak source. Neither copy says who wrote a line.")
        for x, (n, title, rows) in zip((-6.45, 0.45), [
                ("rimes", "RIMES", [("content", "fictitious letters to companies, in French"), ("split", "the published one: 10,188 / 1,138 / 778 lines"),
                                    ("why", "the accents and words of French courses")]),
                ("iam", "IAM", [("content", "English texts copied by hand"), ("split", "the published one: 6,482 / 976 / 2,915 lines"),
                                ("why", "a second source, with other writers and scanners")])]):
            im = stack(*[f"raw_{n}_{i}" for i in range(3)], width=5.9).move_to([0, 1.55, 0]).align_to([x, 0, 0], LEFT)
            (self.play if x < 0 else self.step)(FadeIn(im), FadeIn(about(title, rows, 17).next_to(im, DOWN, buff=0.45).align_to([x, 0, 0], LEFT)))

        self.head("DocLayNet: where the tables, figures and formulas are", "Pages: DocLayNet. Boxes on the first page: human annotation",
                  notes="Not used in the experiments shown today. It is the training set of the layout detector.")
        first = picture("layout_page", height=4.3)
        pages = Group(first, *[picture(n, height=4.3) for n in ("doclaynet_finance", "doclaynet_tender", "doclaynet_patent")]).arrange(RIGHT, buff=0.18)
        if pages.width > 13:
            pages.scale_to_fit_width(13)
        pages.shift(UP * 0.55)
        caps = VGroup(*[txt(t, 17, SOFT).next_to(p, DOWN, buff=0.1) for t, p in zip(["regulations", "finance", "tender", "patent"], pages)])
        found = VGroup(*[region(first[0], b["box"], b["region"]) for b in FACTS["layout_boxes"]])
        self.play(FadeIn(pages), FadeIn(caps), FadeIn(found))
        say = bullets("11 classes reduced to 4: text, table, figure, formula. Official split by document",
                      "watch out: very clean pages, in English; formulas cover only 0.8% of the pixels", size=20)
        self.step(FadeIn(say.to_edge(DOWN, buff=0.6)), FadeIn(legend(LAYOUT, 15).move_to(DOWN * 2.3)))

        self.head("The trap in this data", "The sources we had at the start, before rendering Arabic and adding new datasets",
                  notes="This is the reason for half of our choices: rendering, common treatment, source check, cross-source test.")
        cells = {(0, 0): "RVL-CDIP", (0, 1): "nothing", (1, 0): "RVL-CDIP\n(one class)", (1, 1): "KHATT\nIFN/ENIT"}
        grid = VGroup()
        for (r, c), t in cells.items():
            sq = Rectangle(width=2.7, height=1.5, color=LINE, fill_color=CARD, fill_opacity=1, stroke_width=1.5).move_to([-3.6 + 2.8 * c, 1.0 - 1.6 * r, 0])
            grid.add(VGroup(sq, txt(t, 22, "#B3261E" if t == "nothing" else INK, BOLD).move_to(sq)))
        heads = VGroup(*[txt(t, 20, SOFT).move_to([-3.6 + 2.8 * i, 2.05, 0]) for i, t in enumerate(("Latin", "Arabic"))],
                       *[txt(t, 20, SOFT).move_to([-5.1, 1.0 - 1.6 * i, 0], aligned_edge=RIGHT) for i, t in enumerate(("printed", "hand-\nwritten"))])
        self.play(FadeIn(grid), FadeIn(heads))
        say = VGroup(txt("All Arabic is handwritten.\nA model can learn the dataset\ninstead of the writing.", 22, weight=BOLD),
                     bullets("render Arabic and French alike", "same height, same patch size,\nsame noise for every source", "measure the trap, do not\nhope that it is gone", size=20))
        self.step(FadeIn(say.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([4.2, 0.3, 0])))


class Licences(Page):
    def construct(self):
        self.head("May we use them?", "Checked on the official pages in December 2026, except KHATT: from its paper. Our copies of KHATT and IFN/ENIT are mirrors",
                  notes="The Hugging Face copies of RIMES and IAM say MIT, but the official pages say non-commercial: we follow the official ones.")
        rows = [("dataset", "licence", "for this project", "for a commercial platform"),
                ("DocLayNet", "CDLA-Permissive 1.0", "yes", "yes"),
                ("RIMES", "CC BY-NC 4.0", "yes, cite it", "no"),
                ("IAM", "non-commercial research, register and cite", "yes", "no"),
                ("IFN/ENIT", "non-commercial research", "yes, registration to do", "no"),
                ("KHATT", "free for researchers", "yes, registration to do", "to be asked"),
                ("freococo", "CC BY-NC-ND 4.0", "yes, share no modified page", "no"),
                ("RVL-CDIP", "none of its own: refers to the tobacco library", "usual in research, cite it", "to be asked"),
                ("OpenITI", "none found", "to be asked", "to be asked")]
        self.play(FadeIn(table(rows, [-6.5, -4.4, 0.75, 3.95], 2.4, 0.55, 18)))
        self.step(FadeIn(txt("We redistribute none of these images. Enough for a university project, not for the platform:\n"
                             "a real service needs its own pages, given by their authors.", 21, weight=BOLD).to_edge(DOWN, buff=0.65)))


class Patches(Page):
    def construct(self):
        w = FACTS["windows"]
        self.head("From any source to the same small image", "Line: KHATT, test set. Windows as cut by our code, every 48 pixels",
                  notes="A page, a line and a word cannot be compared. Windows of text at the same height can.")
        line = picture("cut_line", width=12.4).shift(UP * 1.1)
        steps = VGroup(*[txt(t, 21) for t in ("1. cut into lines", "2. crop, then scale to 48 pixels high", "3. cut windows of 48 × 96")]).arrange(RIGHT, buff=0.9).shift(UP * 2.45)
        self.play(FadeIn(line), FadeIn(steps[:2]))
        unit = line[0].width / w["width"]
        rects = VGroup(*[Rectangle(width=96 * unit, height=48 * unit, color=ACCENT if i % 2 == 0 else "#B4531A", stroke_width=3)
                         .move_to(line[0].get_left() + RIGHT * (s + 48) * unit) for i, s in enumerate(w["start"][:7])])
        for i, r in enumerate(rects):
            r.scale(1.04 if i % 2 else 1)
        self.step(FadeIn(steps[2]), Create(rects, lag_ratio=0.3), run_time=1.5)
        self.step(FadeIn(bullets("kept only if 6 to 50% of the window is ink, with one real stroke", "6,000 patches per class to learn, 1,500 to choose settings, 1,500 to test",
                                 "split by page, writer or software before cutting: no leak", "a second version, degraded: low resolution and noise on half of the lines of every source",
                                 size=21).shift(DOWN * 1.6)))

        self.head("Four kinds of writing", "48 × 96 test patches, degraded version. Examples that the baseline gets right")
        grid = Group()
        for c in WRITING:
            grid.add(Group(tag(c, 19), Group(*[picture(f"patch_{c}_{i}", width=1.85, pixels=True) for i in range(5)]).arrange(RIGHT, buff=0.12)))
        for i, (name, row) in enumerate(grid):
            row.move_to(RIGHT * 1.6 + UP * (2 - i * 1.25))
            name.next_to(row, LEFT, buff=0.35)
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in grid], lag_ratio=0.25), run_time=1.8)
        self.step(FadeIn(txt("A patch shows 2 to 4 letters: some cannot be labelled, even by a person.", 22).to_edge(DOWN, buff=0.65)))


class LocalPatterns(Page):
    """LBP, as a lesson. The numbers are those of one pixel of the patch shown."""

    def construct(self):
        f = FACTS["lbp"]
        ring = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
        self.head("Tutorial  ·  LBP: describe the texture around each pixel", "Local Binary Patterns (Ojala et al., 2002). Patch: KHATT, test set. Numbers: amount of ink, 0 to 255",
                  notes="One pixel, eight questions: do you hold at least as much ink as the center? Read the answers around the circle.")
        patch = picture("b0_patch", width=3.9, pixels=True).move_to([-4.5, 1.1, 0])
        u = patch[0].width / 96
        spot = Square(3 * u, color="#B3261E", stroke_width=4).move_to(patch[0].get_corner(UL) + RIGHT * (f["x"] + 0.5) * u + DOWN * (f["y"] + 0.5) * u)
        self.play(FadeIn(patch), FadeIn(txt("1. take a pixel", 20).next_to(patch, UP, buff=0.2)))

        def grid(x, text, color):
            out = VGroup()
            for r in range(3):
                for c in range(3):
                    sq = Square(0.85, color=LINE, stroke_width=1.5, fill_opacity=1, fill_color=color(r, c)).move_to([x + (c - 1) * 0.85, 1.1 - (r - 1) * 0.85, 0])
                    s = text(r, c)
                    out.add(VGroup(sq, txt(s, 21, WHITE if s == "1" else INK, BOLD).move_to(sq)) if s else VGroup(sq))
            return out
        gray = lambda r, c: interpolate_color(WHITE, ManimColor("#9AA5B1"), f["values"][r][c] / 255)
        values = grid(-0.3, lambda r, c: str(f["values"][r][c]), gray)
        values[4][0].set_stroke("#B3261E", 4)
        bit = {p: b for p, b in zip(ring, f["bits"])}
        bits = grid(4.2, lambda r, c: str(bit[r, c]) if (r, c) in bit else "", lambda r, c: ACCENT if bit.get((r, c)) else CARD)
        self.step(Create(spot), FadeIn(values), FadeIn(txt("2. look at its 8 neighbors", 20).next_to(values, UP, buff=0.2)))
        self.step(FadeIn(bits), FadeIn(txt(f"3. 1 if at least {f['values'][1][1]}, else 0", 20).next_to(bits, UP, buff=0.2)))
        turn = Arc(radius=0.3, start_angle=PI * 0.85, angle=-PI * 1.6, color=SOFT, stroke_width=3).add_tip(tip_length=0.14, tip_width=0.14).move_to(bits[4])
        read = VGroup(txt("4. read around the circle:", 23), txt("  ".join(map(str, f["bits"])), 30, ACCENT, BOLD),
                      txt(f"{f['code']} ones in a row: code {f['code']}", 23, weight=BOLD)).arrange(RIGHT, buff=0.45).move_to(DOWN * 1.35)
        self.step(Create(turn), FadeIn(read))
        self.step(FadeIn(txt("Only the order counts: make the whole image lighter or darker, and the code stays the same.", 22).to_edge(DOWN, buff=0.95)))

        self.head("LBP  ·  From codes to 224 numbers", "Codes and histograms of this patch, computed in black and white as in our experiments. Code 8 (flat) is left out of the drawing: it would dwarf the others",
                  notes="Black and white first: IFN/ENIT has no gray levels, they would give it away. Code 8 is everywhere in the paper, so it is left out of the drawing.")
        shapes = [(0, "isolated\ndot"), (2, "tip of\na stroke"), (4, "edge of\na stroke"), (6, "inner\ncorner"), (8, "flat: paper\nor full ink")]
        row = VGroup()
        for n, name in shapes:
            ringd = VGroup(*[Dot(0.36 * np.array([np.cos(a), np.sin(a), 0]), radius=0.085, color=INK if i < n else WHITE, stroke_color=INK, stroke_width=1.5)
                             for i, a in enumerate(np.arange(8) * PI / 4 + PI / 8)], Dot(radius=0.05, color="#B3261E"))
            row.add(VGroup(ringd, txt(f"code {n}", 18, weight=BOLD), txt(name, 16, SOFT)).arrange(DOWN, buff=0.12))
        row.arrange(RIGHT, buff=0.75, aligned_edge=UP).move_to([-2.1, 1.75, 0])
        self.play(FadeIn(row))
        self.step(FadeIn(txt("More than two changes\naround the circle: code 9,\n\"something else\".\n10 codes in all.", 20).move_to([4.6, 1.8, 0])))
        patch = picture("b0_binary", width=4.9, pixels=True).move_to([-3.7, -1.1, 0])
        im = patch[0]
        cuts = VGroup(*[Line(im.get_corner(UL) + RIGHT * im.width * i / 4, im.get_corner(DL) + RIGHT * im.width * i / 4) for i in range(5)],
                      *[Line(im.get_corner(UL) + DOWN * im.height * i / 2, im.get_corner(UR) + DOWN * im.height * i / 2) for i in range(3)]).set_stroke(ACCENT, 2.5)
        self.step(FadeIn(patch), Create(cuts))
        top = max(max(c[:8] + c[9:]) for c in f["cells"])
        hists = VGroup()
        for k, cell in enumerate(f["cells"]):
            base = np.array([0.35 + (k % 4) * 1.55, -1.0 if k < 4 else -2.3, 0])
            hists.add(VGroup(Line(base, base + RIGHT * 1.3, color=SOFT, stroke_width=1.5),
                             *[Rectangle(width=0.11, height=max(0.95 * cell[c] / top, 0.004), stroke_width=0, fill_opacity=1, fill_color=ACCENT)
                               .move_to(base + RIGHT * (0.08 + 0.14 * j), aligned_edge=DL) for j, c in enumerate([0, 1, 2, 3, 4, 5, 6, 7, 9])]))
        self.step(LaggedStart(*[FadeIn(h) for h in hists], lag_ratio=0.1))
        self.step(FadeIn(txt("Count the codes in each of the 8 cells, at a distance of 1 pixel (10 codes), then 2 (18 codes).\n8 × (10 + 18) = 224 numbers", 19, weight=BOLD)
                         .to_edge(DOWN, buff=0.5)))


class Gradients(Page):
    """HOG, as a lesson. One real cell of the same patch."""

    def construct(self):
        f = FACTS["hog"]
        self.head("Tutorial  ·  HOG: in which directions do the strokes go?", "Histograms of Oriented Gradients (Dalal and Triggs, 2005). Same patch, one real cell of 8 × 8 pixels",
                  notes="The arrow crosses the stroke: a horizontal stroke gives vertical arrows, 90 degrees.")
        patch = picture("b0_binary", width=3.9, pixels=True).move_to([-4.5, 0.85, 0])
        u = patch[0].width / 12
        spot = Square(u, color="#B3261E", stroke_width=4).move_to(patch[0].get_corner(UL) + RIGHT * (f["col"] + 0.5) * u + DOWN * (f["row"] + 0.5) * u)
        self.play(FadeIn(patch), Create(spot), FadeIn(txt("1. take a small cell", 20).next_to(patch, UP, buff=0.2)))
        s, mid = 0.34, np.array([-0.3, 0.85, 0])
        cell, arrows = VGroup(), VGroup()
        for r in range(8):
            for c in range(8):
                at = mid + [(c - 3.5) * s, (3.5 - r) * s, 0]
                cell.add(Square(s, stroke_color=LINE, stroke_width=1, fill_opacity=1, fill_color="#8E98A5" if f["ink"][r][c] else WHITE).move_to(at))
                g = np.array([f["gx"][r][c], -f["gy"][r][c], 0])
                if np.any(g):
                    g = 0.42 * s * g / np.linalg.norm(g)
                    arrows.add(Arrow(at - g, at + g, buff=0, color="#B3261E", stroke_width=3, tip_length=0.09, max_stroke_width_to_length_ratio=20))
        self.step(FadeIn(cell), FadeIn(txt("2. where does the ink change?", 20).next_to(cell, UP, buff=0.2)))
        self.step(FadeIn(arrows))
        base, hist = np.array([2.75, -0.3, 0]), VGroup()
        for i, v in enumerate(f["hist"]):
            x = base + RIGHT * i * 0.42
            hist.add(Rectangle(width=0.34, height=max(2.2 * v, 0.01), stroke_width=0, fill_opacity=1, fill_color=ACCENT).move_to(x, aligned_edge=DL),
                     txt(f"{20 * i}°", 13, SOFT).move_to(x + RIGHT * 0.17 + DOWN * 0.18))
        hist.add(Line(base, base + RIGHT * 3.75, color=SOFT, stroke_width=1.5))
        self.step(FadeIn(hist), FadeIn(txt("3. count by direction, 9 bins", 20).move_to([4.6, cell.get_top()[1] + 0.32, 0])))
        self.step(FadeIn(VGroup(txt("4. group the cells 2 by 2 and divide by their total strength: pale and dark ink become comparable.", 21),
                                txt("5 × 11 blocks  ×  4 cells  ×  9 directions  =  1,980 numbers", 24, weight=BOLD)).arrange(DOWN, buff=0.25).shift(DOWN * 1.65)))
        self.step(FadeIn(txt("LBP says what the strokes look like up close; HOG says where they go.", 22).to_edge(DOWN, buff=0.95)))

        self.head("HOG  ·  Does it see what we expect?", "Average over 500 degraded test patches per class; share of the two main directions in the histogram",
                  notes="Preparing this slide we saw that a black and white image has only a few gradient directions. The scores are valid, but HOG on gray levels could do better.")
        rows = []
        for c in WRITING:
            h = f["classes"][c]
            rows.append((NAMES[c], h[0] / sum(h), h[4] / sum(h)))
        chart = paired(rows, ("vertical strokes", "horizontal strokes"), 4.6)
        top = max(max(a, b) for _, a, b in rows)
        chart = paired([(n, a, b) for n, a, b in rows], ("vertical strokes", "horizontal strokes"), 3.2 / top).to_edge(LEFT, buff=0.6).shift(UP * 0.35)
        self.play(FadeIn(chart))
        say = VGroup(txt("Yes", 24, ACCENT, BOLD), txt("Printed Latin: upright stems.\nHandwritten Arabic: the long\nhorizontal base line.", 21),
                     txt("And one weakness of ours", 24, ACCENT, BOLD),
                     txt(f"On black and white images only\n{sum(v > 1e-6 for v in f['classes'][WRITING[0]])} of the 9 bins are ever filled.\nTo try: HOG on gray levels.", 21)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        say[2:].shift(DOWN * 0.25)
        self.step(FadeIn(say[:2].move_to([4.1, 1.5, 0])))
        self.step(FadeIn(say[2:].move_to([4.1, -1.0, 0]).align_to(say[:2], LEFT)))


class Handcrafted(Page):
    def construct(self):
        r = results("baseline/degraded/results.json")

        clean = results("baseline/default/results.json")["runs"]
        runs = r["runs"]
        self.head("First experiment: LBP and HOG, with a linear SVM", f"{r['n']['test']:,} test patches, four classes, chance: 25%",
                  notes="Baseline first, as the requirements ask. The two descriptors complete each other.")
        rows = [(n, clean[k]["test_accuracy"], runs[k]["test_accuracy"]) for n, k in [("LBP", "lbp"), ("HOG", "hog"), ("LBP + HOG", "lbp+hog")]]
        self.play(FadeIn(paired(rows, ("clean patches", "degraded patches"), 8).move_to(UP * 0.6)))
        gain = clean["lbp+hog"]["test_accuracy"] - max(clean[k]["test_accuracy"] for k in ("lbp", "hog"))
        self.step(FadeIn(txt(f"Together they gain {100 * gain:.0f} points: texture and direction are different clues.\n{pct(clean['lbp+hog']['test_accuracy'])} looked like a good start.",
                             23).to_edge(DOWN, buff=1)))

        self.head("Where it goes wrong", f"LBP + HOG + linear SVM, {r['n']['test']:,} test patches. Errors drawn at random among the readable ones")
        table = self.confusion(runs["lbp+hog"]["confusion"]).scale(0.92).move_to(DOWN * 0.35).to_edge(LEFT, buff=0.5)
        self.play(FadeIn(table))
        errors = Group()
        for i, e in enumerate(FACTS["errors"][:6]):
            cap = VGroup(txt("true: " + NAMES[e["true"]], 14), txt("found: " + NAMES[e["pred"]], 14, weight=BOLD)).arrange(DOWN, buff=0.05)
            errors.add(Group(picture(f"error_{i}", width=2.1, pixels=True), cap).arrange(DOWN, buff=0.08))
        errors.arrange_in_grid(3, 2, buff=(0.3, 0.2)).to_edge(RIGHT, buff=0.5).shift(DOWN * 0.2)
        self.step(FadeIn(errors))

    @staticmethod
    def confusion(m: list[list[int]]) -> VGroup:
        cell, out = 1.15, VGroup()
        for i, row in enumerate(m):
            for j, n in enumerate(row):
                share = n / sum(row)
                sq = Square(cell, stroke_color=PAPER, stroke_width=3, fill_opacity=1,
                            fill_color=interpolate_color(ManimColor("#EEF3FA"), ManimColor("#174A87"), share))
                sq.move_to(RIGHT * j * cell + DOWN * i * cell)
                out.add(VGroup(sq, txt(pct(share, 0), 20, WHITE if share > 0.45 else INK).move_to(sq)))
        names = VGroup()
        for i, c in enumerate(WRITING):
            names.add(txt(NAMES[c], 17).next_to(out[4 * i], LEFT, buff=0.15))
            names.add(txt(NAMES[c].replace(" ", "\n"), 13).next_to(out[12 + i], DOWN, buff=0.12))
        names.add(txt("found", 17, SOFT).next_to(out, DOWN, buff=0.75), txt("true", 17, SOFT).next_to(out[0], UL, buff=0.1))
        return VGroup(out, names)


class Shortcut(Page):
    def construct(self):
        by = results("ensembles/degraded/results.json")["runs"]["gradient boosting (LBP+HOG)"]["accuracy_by_source"]
        ident = results("baseline/degraded/results.json")["source_identification"]["printed_latin"]["cv_accuracy"]
        self.head("The trap: does it read the writing, or recognize the scanner?",
                  "Gradient boosting on LBP + HOG, degraded test patches",
                  notes="Same class, two sources, very different scores. The class is tied to its dataset.")
        names = {"rendered": "rendered by us", "rvl_cdip": "RVL-CDIP scans", "khatt": "KHATT", "ifnenit": "IFN/ENIT"}
        rows = []
        for key, v in by.items():
            c, s = key.split(" / ")
            rows.append((f"{NAMES[c]}, {names[s]}", v))
        chart = bars(rows, width=5.6, thick=0.4, gap=0.26, size=20, highlight={0, 1}).move_to(UP * 0.7)
        self.play(FadeIn(chart))
        say = VGroup(txt(f"The same features tell the two printed Latin sources apart {pct(ident, 0)} of the time (chance: 50%).", 22),
                     txt("So the ordinary score is not enough: we must test on sources never seen in training.", 22, weight=BOLD))
        self.step(FadeIn(say.arrange(DOWN, buff=0.25).to_edge(DOWN, buff=0.8)))

        a, b = (results(f"baseline/{n}/results.json")["source_identification"]["printed_latin"]["cv_accuracy"] for n in ("default", "degraded"))
        x = results("baseline/cross_eval.json")
        get = lambda i, j: x[f"train {i} / test {j}"]["accuracy"]
        self.head("Is it the low resolution of the scans? We tested it", "Poor: half of the lines of every source lose resolution. Left: 5-fold cross-validation inside printed Latin. Right: accuracy, LBP + HOG, linear SVM",
                  notes="Our guess was mostly wrong, but the degradation is still useful for poor images.")
        left = VGroup(txt("Can the features still name the dataset?", 21, weight=BOLD),
                      bars([("clean patches", a), ("half made poor", b), ("pure chance", 0.5)], width=2.6, size=19, highlight={0, 1})).arrange(DOWN, buff=0.4)
        left.to_edge(LEFT, buff=0.6).shift(UP * 0.8)
        self.play(FadeIn(left))
        grid, lo, hi = VGroup(), 0.74, 0.85
        for i, tr in enumerate(("default", "degraded")):
            for j, te in enumerate(("default", "degraded")):
                v = get(tr, te)
                sq = Rectangle(width=1.7, height=1.0, stroke_color=PAPER, stroke_width=3, fill_opacity=1,
                               fill_color=interpolate_color(ManimColor("#E3ECF8"), ManimColor("#174A87"), (v - lo) / (hi - lo))).move_to([4.0 + 1.75 * j, 1.2 - 1.05 * i, 0])
                grid.add(VGroup(sq, txt(pct(v), 22, WHITE if v > 0.785 else INK, BOLD).move_to(sq)))
        names = VGroup(*[txt(t, 18, SOFT).move_to([4.0 + 1.75 * j, 1.95, 0]) for j, t in enumerate(("tested on clean", "on poor"))],
                       *[txt(t, 18, SOFT).move_to([3.0, 1.2 - 1.05 * i, 0], aligned_edge=RIGHT) for i, t in enumerate(("learned on clean", "on poor"))])
        self.step(FadeIn(grid), FadeIn(names))
        self.step(FadeIn(bullets("The dataset is still recognized: resolution was not the main cause.",
                                 f"But learning on poor images pays: {100 * (get('degraded', 'degraded') - get('default', 'degraded')):+.1f} points on poor ones, "
                                 f"{100 * (get('degraded', 'default') - get('default', 'default')):+.1f} on clean ones.", size=22).to_edge(DOWN, buff=1)))


class OutOfBag(Page):
    """Out-of-bag error, as a lesson. The draws of the small example are real random draws."""

    def construct(self):
        n, models = 8, 5
        self.head("Tutorial  ·  Out-of-bag: a free test, hidden in the bagging", "Small example: 8 patches, 5 models. Each model draws 8 patches at random, with replacement",
                  notes="Bagging: many copies of a model, each trained on its own random draw, then a vote. Some patches are drawn twice, others never.")
        rng = np.random.default_rng(3)
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(models)])
        x0, y0, dx, dy = -3.6, 1.0, 1.15, 0.62
        tops = Group(*[picture(f"patch_{WRITING[i // 2]}_{i % 2}", width=1.02, pixels=True).move_to([x0 + i * dx, 1.95, 0]) for i in range(n)])
        rows = VGroup()
        for m in range(models):
            row = VGroup(txt(f"model {m + 1}", 20).move_to([x0 - 0.85, y0 - m * dy, 0], aligned_edge=RIGHT))
            for i in range(n):
                k = counts[m, i]
                sq = Rectangle(width=1.02, height=0.5, stroke_width=1.5, color=ACCENT if k else MUTED, fill_opacity=1 if k else 0, fill_color=ACCENT).move_to([x0 + i * dx, y0 - m * dy, 0])
                row.add(VGroup(sq, txt(f"× {k}", 18, WHITE, BOLD).move_to(sq)) if k else VGroup(sq))
            rows.add(row)
        self.play(FadeIn(tops))
        self.step(FadeIn(rows[0]))
        self.step(LaggedStart(*[FadeIn(r) for r in rows[1:]], lag_ratio=0.3))
        key = VGroup(VGroup(Rectangle(width=0.4, height=0.22, stroke_width=0, fill_opacity=1, fill_color=ACCENT), txt("in the bag: learned", 18)).arrange(RIGHT, buff=0.12),
                     VGroup(Rectangle(width=0.4, height=0.22, color=MUTED, stroke_width=1.5), txt("out of the bag: never seen", 18)).arrange(RIGHT, buff=0.12)).arrange(RIGHT, buff=0.6)
        self.add(key.move_to([0.4, -2.05, 0]))
        pick = max(range(n), key=lambda i: ((counts[:, i] == 0).sum() in (2, 3), i))
        free = [m for m in range(models) if counts[m, pick] == 0]
        frame = Rectangle(width=1.12, height=4.15, color="#B3261E", stroke_width=4).move_to([x0 + pick * dx, 0.28, 0])
        names = " and ".join(str(m + 1) for m in free) if len(free) < 3 else ", ".join(str(m + 1) for m in free[:-1]) + f" and {free[-1] + 1}"
        self.step(Create(frame), *[rows[m][pick + 1][0].animate.set_fill("#F6D9D6", 1) for m in free],
                  FadeIn(txt(f"To judge this patch, only models {names} vote: they have never seen it.\nDo it for every patch: the share of good answers is the out-of-bag accuracy.", 22)
                         .to_edge(DOWN, buff=0.7)))

        runs = results("ensembles/degraded/results.json")["runs"]
        bag = runs["bagging, 15 linear SVMs (LBP+HOG)"]
        self.head("Out-of-bag in our experiment", "Bagging of 15 linear SVMs on LBP + HOG, degraded patches",
                  notes="Our bags are half the size: 12,000 draws among 24,000 patches. (1 - 1/24000)^12000 is about 0.61. A warning: patches of one image can be on both sides of a bag.")
        left = bullets("24,000 training patches", "each model draws 12,000, with replacement", "a patch escapes a given model 61% of the time", "so about 9 of the 15 models can judge it", size=21)
        left.to_edge(LEFT, buff=0.6).shift(UP * 1.3)
        eq = MathTex(r"\left(1-\tfrac{1}{24000}\right)^{12000}\approx e^{-1/2}\approx 0.61", color=INK).scale(0.8).next_to(left, DOWN, buff=0.45).align_to(left, LEFT)
        self.play(FadeIn(left))
        self.step(Write(eq))
        chart = VGroup(txt("accuracy", 20, weight=BOLD), bars([("out-of-bag", bag["oob_accuracy"]), ("real test set", bag["test_accuracy"]), ("one SVM alone", runs["single linear SVM (LBP+HOG)"]["test_accuracy"])],
                       width=2.3, size=20, highlight={0, 1})).arrange(DOWN, buff=0.35).to_edge(RIGHT, buff=0.5).shift(UP * 0.9)
        self.step(FadeIn(chart))
        self.step(FadeIn(bullets("The estimate was right, without touching the test set.", "But bagging did not help: it calms unstable models, and a linear SVM is already stable.",
                                 "Lesson: bag decision trees instead (a random forest).", size=22).to_edge(DOWN, buff=0.75)))


class OutOfFold(Page):
    """Out-of-fold predictions, as a lesson."""

    def construct(self):
        runs = results("ensembles/degraded/results.json")["runs"]
        stacked = runs["stacking (SVM-LBP, SVM-HOG, GB-LBP)"]
        self.head("Tutorial  ·  Out-of-fold: honest predictions, for stacking", "Training patches cut into 5 folds. All patches of one image stay in the same fold",
                  notes="Stacking: a small model learns whom to trust. It must learn from honest predictions, not from answers learned by heart.")
        self.play(FadeIn(txt("Stacking: a last model learns how much to trust each first model. It needs their predictions.\n"
                             "On patches they have already learned? They would look far too good: the last model would be fooled.", 20).move_to([0, 2.3, 0])))
        x0, y0, w, dy = -3.2, 1.05, 1.75, 0.52
        heads = VGroup(*[txt(f"fold {i + 1}", 18, SOFT).move_to([x0 + i * w, y0 + 0.45, 0]) for i in range(5)])
        rounds, kept = VGroup(), VGroup()
        for r in range(5):
            row = VGroup(txt(f"round {r + 1}", 19).move_to([x0 - 1.05, y0 - r * dy, 0], aligned_edge=RIGHT))
            for i in range(5):
                held = i == r
                sq = Rectangle(width=w - 0.1, height=dy - 0.1, stroke_width=0, fill_opacity=1, fill_color=ACCENT if held else "#DCE2E9").move_to([x0 + i * w, y0 - r * dy, 0])
                t = VGroup(sq, txt("predict" if held else "learn", 17, WHITE if held else SOFT, BOLD if held else NORMAL).move_to(sq))
                row.add(t)
                if held:
                    kept.add(t)
            rounds.add(row)
        self.step(FadeIn(heads), FadeIn(rounds[0]))
        self.step(LaggedStart(*[FadeIn(r) for r in rounds[1:]], lag_ratio=0.35))
        y = y0 - 5 * dy - 0.3
        down = kept.copy()
        self.add(down)
        self.step(*[t.animate.move_to([x0 + i * w, y, 0]) for i, t in enumerate(down)], FadeIn(txt("result", 19, weight=BOLD).move_to([x0 - 1.05, y, 0], aligned_edge=RIGHT)), run_time=1.2)
        self.step(FadeIn(txt("Every patch now has a prediction from a model that never saw it:\nan \"out-of-fold\" prediction.", 22, weight=BOLD).to_edge(DOWN, buff=0.95)))

        self.head("Out-of-fold in our experiment: stacking three models", "Degraded patches. Accuracy of each first model on its out-of-fold predictions, then of the stack on the test set",
                  notes="At test time the three first models are trained again on the whole training set.")
        firsts = VGroup(*[box(n, f"out-of-fold: {pct(stacked[k])}", width=3.5, height=1.1) for n, k in
                          [("SVM on LBP", "oof_accuracy_svm_lbp"), ("SVM on HOG", "oof_accuracy_svm_hog"), ("boosting on LBP", "oof_accuracy_hgb_lbp")]]).arrange(DOWN, buff=0.3)
        firsts.to_edge(LEFT, buff=0.7).shift(UP * 0.75)
        last = box("logistic regression", "12 numbers in: 3 models × 4 classes", ACCENT, 4.0, 1.3).move_to([0.6, 0.75, 0])
        score = VGroup(txt("on the test set", 20, SOFT), txt(pct(stacked["test_accuracy"]), 52, ACCENT, BOLD)).arrange(DOWN, buff=0.15).move_to([5.2, 0.75, 0])
        self.play(FadeIn(firsts))
        self.step(*[GrowArrow(Arrow(b.get_right(), last.get_left() + UP * (0.25 - 0.25 * i), buff=0.1, color=SOFT, stroke_width=3)) for i, b in enumerate(firsts)], FadeIn(last))
        self.step(GrowArrow(Arrow(last.get_right(), score.get_left(), buff=0.15, color=SOFT, stroke_width=3)), FadeIn(score))
        self.step(FadeIn(txt("Better than each of its three parts: they do not make the same mistakes.", 23, weight=BOLD).to_edge(DOWN, buff=1.1)))

        self.head("Out-of-bag or out-of-fold?", notes="Same idea, two uses: never judge a model on what it has learned.")
        rows = [("", "out-of-bag", "out-of-fold"), ("Comes from", "bagging: random draws", "cross-validation: fixed folds"),
                ("A patch is judged by", "the models that did not draw it", "the one model trained without its fold"), ("Extra cost", "none", "each model is trained 5 times more"),
                ("We use it to", "estimate the error", "feed the last model of a stack"), ("Danger", "patches of one image on both sides", "the same: so we group by image")]
        self.play(FadeIn(table(rows, [-6.5, -3.1, 1.75], 2.2, 0.82, 21)))
        self.step(FadeIn(txt("Same principle: never judge a model on what it has learned.", 25, weight=BOLD).to_edge(DOWN, buff=0.85)))


class Ensembles(Page):
    def construct(self):
        runs = results("ensembles/degraded/results.json")["runs"]
        self.head("Ensembles: which ones help?", "Same degraded test patches for every model. Bars start at zero")
        order = [("linear SVM", "single linear SVM (LBP+HOG)"), ("bagging, 15 SVMs", "bagging, 15 linear SVMs (LBP+HOG)"),
                 ("stacking, out-of-fold", "stacking (SVM-LBP, SVM-HOG, GB-LBP)"), ("gradient boosting", "gradient boosting (LBP+HOG)")]
        values = [(n, runs[k]["test_accuracy"]) for n, k in order]
        best = max(range(4), key=lambda i: values[i][1])
        chart = bars(values, width=7, thick=0.5, gap=0.35, highlight={best}, size=23).move_to(UP * 0.9)
        for i, row in enumerate(chart):
            (self.play if i == 0 else self.step)(FadeIn(row[0]), GrowFromEdge(row[1], LEFT), FadeIn(row[2]), run_time=0.7)
        oob = runs["bagging, 15 linear SVMs (LBP+HOG)"]["oob_accuracy"]
        say = bullets(f"Bagging: no gain (out-of-bag {pct(oob)}). A linear SVM is stable, so its copies agree.",
                      "Boosting corrects its own errors, tree after tree: the best score of all our experiments.", size=22)
        self.step(FadeIn(say.to_edge(DOWN, buff=0.8)))


class Autoencoder(Page):
    def construct(self):
        r = results("autoencoder/degraded/results.json")
        self.head("Learned without labels: the autoencoder", f"{r['latent']}-number code per patch, {r['epochs']} epochs, test patches")
        cols = Group(*[Group(picture(f"ae_in_{c}", width=2.6, pixels=True), Arrow(UP * 0.3, DOWN * 0.3, buff=0, color=SOFT, stroke_width=3),
                             picture(f"ae_out_{c}", width=2.6, pixels=True)).arrange(DOWN, buff=0.15) for c in range(4)])
        cols.arrange(RIGHT, buff=0.3).shift(UP * 0.7 + RIGHT * 0.8)
        side = VGroup(txt("input", 20, SOFT).next_to(cols[0][0], LEFT, buff=0.3), txt("rebuilt", 20, SOFT).next_to(cols[0][2], LEFT, buff=0.3))
        self.play(FadeIn(side), FadeIn(cols))
        svm = results("baseline/degraded/results.json")["runs"]["lbp+hog"]["test_accuracy"]
        chart = bars([("linear probe on the codes", r["test_accuracy"]), ("LBP + HOG, linear SVM", svm)], width=5, highlight={0})
        self.step(FadeIn(chart.move_to(DOWN * 2.2)))

        p = FACTS["ae_pca"]
        self.head("What do its codes describe?",
                  f"PCA of the codes, 150 test patches per class. The two axes hold {pct(sum(p['explained']), 0)} of the variance",
                  notes="Same points, two colorings. First by class, then printed Latin only, by source. "
                        "The figure is only a hint: the number on the left is the evidence.")
        far = int(np.ceil(max(map(abs, p["x"] + p["y"]))))
        ax = Axes(x_range=[-far, far], y_range=[-far, far], x_length=7.4, y_length=5.5, tips=False,
                  axis_config={"color": LINE, "include_ticks": False}).to_edge(RIGHT, buff=0.5).shift(DOWN * 0.1)
        dots = VGroup(*[Dot(ax.c2p(x, y), radius=0.05, color=COLORS[c], fill_opacity=0.75)
                        for x, y, c in zip(p["x"], p["y"], p["cls"])])
        by_class = VGroup(txt("by class", 24, weight=BOLD), *legend(WRITING, 19)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        by_class.to_edge(LEFT, buff=0.7).shift(UP * 1.3)
        self.play(Create(ax), FadeIn(dots), FadeIn(by_class))
        names = {"rendered": "rendered by us", "rvl_cdip": "RVL-CDIP scans"}
        colors = {"rendered": "#0E7C86", "rvl_cdip": "#B4531A"}  # not the class colors: these are sources
        by_source = VGroup(txt("printed Latin, by source", 24, weight=BOLD), *legend(list(names), 19, names, colors))
        by_source.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        by_source.move_to(by_class, aligned_edge=UL)
        latin = [c == "printed_latin" for c in p["cls"]]
        self.step(*[d.animate.set_color(colors[s]) if on else d.animate.set_color(LINE).set_opacity(0.35)
                    for d, s, on in zip(dots, p["source"], latin)], FadeTransform(by_class, by_source), run_time=1.2)
        say = txt(f"From the codes alone, the source\nof a printed Latin patch is found\n{pct(r['source_identification']['printed_latin'], 0)} of the time (chance: 50%).\n"
                  "Rebuilding pixels describes mostly\nthe scan, not the writing.", 22)
        self.step(FadeIn(say.next_to(by_source, DOWN, buff=0.6, aligned_edge=LEFT)))


class Scoreboard(Page):
    def construct(self):
        runs = results("ensembles/degraded/results.json")["runs"]
        ae = results("autoencoder/degraded/results.json")["test_accuracy"]
        self.head("All our experiments, on the same test", "Accuracy on 6,000 degraded test patches from the same datasets as in training. Chance: 25%",
                  notes="Same datasets in training and in test: so even the best score does not prove that the trap is avoided.")
        rows = [("gradient boosting, LBP + HOG", runs["gradient boosting (LBP+HOG)"]), ("stacking", runs["stacking (SVM-LBP, SVM-HOG, GB-LBP)"]),
                ("gradient boosting, LBP", runs["gradient boosting (LBP)"]), ("linear SVM, LBP + HOG", runs["single linear SVM (LBP+HOG)"]),
                ("bagging of 15 SVMs", runs["bagging, 15 linear SVMs (LBP+HOG)"])]
        chart = bars([*[(n, r["test_accuracy"]) for n, r in rows], ("autoencoder + linear probe", ae)], width=6, thick=0.42, gap=0.24, highlight={0}, size=21).move_to(UP * 0.75)
        self.play(FadeIn(chart))
        self.step(FadeIn(bullets("Descriptors made for strokes beat features learned by copying pixels.", "Same features, better classifier: 5 points. Same linear classifier, better features: 10 points.",
                                 "All of them are weakest on RVL-CDIP print: the trap is still there.", size=22).to_edge(DOWN, buff=0.65)))


class LookAtImages(Page):
    def construct(self):
        b = FACTS["bugs"]
        self.head("Bugs that the images showed us, not the scores", "Real images, with the faults made again on purpose",
                  notes="No score ever said that something was wrong. Looking at a sheet of patches did.")
        items = [("no patch at all from IFN/ENIT", Group(picture("bug_otsu_before", height=0.8, width=2.1), picture("bug_otsu_after", height=0.8, width=2.1)).arrange(RIGHT, buff=0.12),
                  "the threshold is 0 on a black and white\nimage: write \"at most\", not \"below\""),
                 ("ruled paper cut out as text", Group(picture("bug_rules_before", width=2.2), picture("bug_rules_after", width=2.2)).arrange(RIGHT, buff=0.12),
                  "lines of the paper are ink too:\nerase them first"),
                 ("page edges taken for writing", Group(*[picture(f"bug_bar_{i}", width=1.9, pixels=True) for i in range(2)]).arrange(RIGHT, buff=0.12),
                  f"{pct(b['bars'], 0)} of the handwritten Latin test patches:\nreject ink held in a narrow band"),
                 ("empty squares in our Arabic", picture("bug_squares", height=0.75), "letters missing from the font: filter them\n(this one escaped the filter)")]
        for i, (title, im, fix) in enumerate(items):
            y = 2.05 - i * 1.28
            row = Group(txt(title, 20, weight=BOLD).move_to([-6.5, y, 0], aligned_edge=LEFT), im.move_to([-0.2, y, 0]), txt(fix, 17, width=4.3).move_to([2.35, y, 0], aligned_edge=LEFT))
            (self.step if i else self.play)(FadeIn(row))
        self.step(FadeIn(txt("Look at a sheet of patches before every training run.", 24, weight=BOLD).to_edge(DOWN, buff=0.62)))

        c = FACTS.get("cleaning", {"first": 0, "new": 0})
        self.head("A bug of ours: the first cleaner erased small print", "Page: RVL-CDIP. Erased on this page: "
                  f"{pct(c['first'], 0)} of the ink, then {pct(c['new'], 0)}. Medians over 150 printed pages",
                  notes="It removed ruled lines, and took dense rows of small letters for rules. This page is one of the worst. "
                        "The scores of the handcrafted models on RVL-CDIP print were measured with the first cleaner.")
        shown = Group(*[Group(txt(t, 20, weight=BOLD), picture(f"clean_{n}", width=4.2)).arrange(DOWN, buff=0.15)
                        for n, t in [("before", "scan"), ("first", "first cleaner"), ("new", "new cleaner")]])
        shown.arrange(RIGHT, buff=0.25).shift(UP * 0.95)
        self.play(FadeIn(shown[0]))
        self.step(FadeIn(shown[1], shift=RIGHT * 0.2))
        self.step(FadeIn(shown[2], shift=RIGHT * 0.2))
        # medians measured on 150 printed pages, APPROACH.md section 4.1
        chart = bars([("first cleaner", 0.167), ("new cleaner", 0.041)], width=4, top=0.167, size=20, show=lambda v: pct(v, 0))
        left = VGroup(txt("ink erased on a typical printed page", 20, weight=BOLD), chart).arrange(DOWN, buff=0.25)
        say = txt("Our older scores on RVL-CDIP print\nwere measured on damaged text.\nWe report them as such.", 20)
        self.step(FadeIn(VGroup(left, say).arrange(RIGHT, buff=0.9).move_to(DOWN * 2.45)))


class Corrections(Page):
    def construct(self):
        runs = results("ensembles/degraded/results.json")["runs"]
        svm, gb = (runs[k]["accuracy_by_source"] for k in ("single linear SVM (LBP+HOG)", "gradient boosting (LBP+HOG)"))
        key = "printed_latin / rendered"
        others = [100 * (gb[k] - svm[k]) for k in svm if k != key]
        hand, ae = results("baseline/degraded/results.json")["source_identification"], results("autoencoder/degraded/results.json")["source_identification"]
        self.head("What we believed, and what the numbers say", "Degraded patches. Source recognition: chance is 50%", notes="We keep these corrections: an average result that is well analyzed is better than a suspicious one.")
        rows = [("we believed", "in fact"),
                ("RVL-CDIP print scores low\nbecause its labels are noisy", "incomplete: our own cleaner had erased 17% of the ink\non a typical printed page"),
                ("Boosting improves every source", f"rendered Latin goes down, {pct(svm[key])} to {pct(gb[key])}; the five others gain\n{min(others):.0f} to {max(others):.0f} points, but on datasets already seen in training"),
                ("The autoencoder recognizes the\ndataset as well as LBP + HOG", f"true in printed Latin ({pct(ae['printed_latin'])} against {pct(hand['printed_latin']['cv_accuracy'])}),\n"
                 f"false in handwritten Arabic ({pct(ae['handwritten_arabic'])} against {pct(hand['handwritten_arabic']['cv_accuracy'])})"),
                ("Low resolution gives the\nold scans away", "mostly wrong: with the same damage in every source,\nthe dataset is still recognized")]
        t = table(rows, [-6.5, -1.6], 2.4, 1.05, 20)
        self.play(FadeIn(t[0]), FadeIn(t[1]))
        for r in t[2:]:
            self.step(FadeIn(r, shift=RIGHT * 0.2), run_time=0.5)
        self.step(FadeIn(txt("So the next test must use datasets that the model has never seen.", 24, weight=BOLD).to_edge(DOWN, buff=0.7)))


class TwoQuestions(Page):
    def construct(self):
        self.head("What comes next: two questions, two methods",
                  notes="The code is written and runs from end to end on a small sample. The real training is still to do, so there is no score here.")
        cols = VGroup()
        for name, ask, rest in [
            ("A. Layout", "Where are the tables, figures, formulas?",
             ["seen at page scale: grids, frames", "exact boxes on about 69,000 pages", "a small detector, trained (YOLO11n)"]),
            ("B. Writing type", "Printed or handwritten? Arabic or Latin?",
             ["seen in the strokes of a few letters", "no page carries our labels", "DINOv2, frozen, + simple classifier"]),
        ]:
            card = RoundedRectangle(width=6.1, height=4.3, corner_radius=0.12, color=LINE, fill_color=CARD,
                                    fill_opacity=1, stroke_width=1.5)
            inside = VGroup(txt(name, 30, ACCENT, BOLD), txt(ask, 22, weight=BOLD, width=5.5), bullets(*rest, size=21))
            inside.arrange(DOWN, buff=0.4, aligned_edge=LEFT).align_to(card, UL).shift(RIGHT * 0.35 + DOWN * 0.45)
            cols.add(VGroup(card, inside))
        cols.arrange(RIGHT, buff=0.5).shift(UP * 0.1)
        self.play(FadeIn(cols[0], shift=UP * 0.2))
        self.step(FadeIn(cols[1], shift=UP * 0.2))
        self.step(FadeIn(txt("Train where the labels are good. Do not train where they are not.", 25, weight=BOLD)
                         .to_edge(DOWN, buff=0.7)))


class CrossSource(Page):
    def construct(self):
        self.head("The test that matters: sources never seen in training", "One real line per source, reduced to its ink in the same way. Not measured yet: it needs the full training",
                  notes="A model that learned the scanner instead of the writing fails here.")
        groups = {"group 1": ["rvl_print", "openiti", "rimes", "khatt"], "group 2": ["doclaynet", "freococo", "iam", "ifnenit"]}
        names = {"rvl_print": "RVL-CDIP", "openiti": "OpenITI", "rimes": "RIMES", "khatt": "KHATT", "doclaynet": "DocLayNet",
                 "freococo": "freococo", "iam": "IAM", "ifnenit": "IFN/ENIT"}
        cols = Group()
        for g, (title, sources) in enumerate(groups.items()):
            rows = Group(txt(title, 26, weight=BOLD).move_to(RIGHT * (5.35 * g - 1.4) + UP * 2.45))
            for i, s in enumerate(sources):
                im = picture(f"line_{s}", height=0.55, width=5).move_to(RIGHT * (5.35 * g - 1.4) + UP * (1.45 - i * 1.15))
                rows.add(Group(im, txt(names[s], 16, SOFT).next_to(im, DOWN, buff=0.06)))
            cols.add(rows)
        tags = VGroup(*[tag(c, 17).move_to(RIGHT * -5.55 + UP * cols[0][i + 1][0].get_y()) for i, c in enumerate(WRITING)])
        self.play(FadeIn(tags), FadeIn(cols))
        here = [c.get_bottom() for c in cols]
        y = min(h[1] for h in here) - 0.3
        a, b = np.array([cols[0].get_x(), y, 0]), np.array([cols[1].get_x(), y, 0])
        go = VGroup(Arrow(a, b, color=ACCENT), txt("learn on 1, test on 2", 18).next_to((a + b) / 2, DOWN, buff=0.12))
        back = VGroup(Arrow(b, a, color=ACCENT), txt("learn on 2, test on 1", 18).next_to((a + b) / 2, DOWN, buff=0.12))
        self.step(GrowArrow(go[0]), FadeIn(go[1]))
        self.step(ReplacementTransform(go, back))


class FrozenFeatures(Page):
    def construct(self):
        r = results("novelty/results.json")
        self.head("First trial of DINOv2: how unlike print is it?", "Page: RVL-CDIP. Real output of novelty.heatmap, one-class version",
                  notes="DINOv2 is not trained. We only compute a mean and a covariance on printed pages.")
        page = picture("b1_handwritten_page", height=5.4).to_edge(LEFT, buff=0.7)
        heat = picture("b1_handwritten_map", height=5.4).move_to(page)
        grid = VGroup(*[Line(page.get_corner(UL) + RIGHT * x, page.get_corner(DL) + RIGHT * x) for x in np.arange(0, page.width, 0.2)],
                      *[Line(page.get_corner(UL) + DOWN * y, page.get_corner(UR) + DOWN * y) for y in np.arange(0, page.height, 0.2)])
        grid.set_stroke(ACCENT, 0.8, 0.5)
        self.play(FadeIn(page))
        s = [txt("1. cut the page into small cells (grid not to scale)", 22), txt("2. describe each inked cell with DINOv2, not trained", 22),
             txt("3. distance to the average printed cell:", 22)]
        eq = MathTex(r"d(x)=\sqrt{(x-\mu)^{\top}\,\Sigma^{-1}\,(x-\mu)}", color=INK).scale(0.95)
        text = VGroup(*s, eq).arrange(DOWN, buff=0.4, aligned_edge=LEFT).next_to(page, RIGHT, buff=0.8).shift(UP * 0.9)
        self.step(Create(grid, lag_ratio=0.01), FadeIn(text[0]))
        self.step(FadeIn(text[1]))
        self.step(FadeIn(text[2]), Write(text[3]))
        key = legend(["near", "far"], 20, {"near": "like print", "far": "unlike print"}, {"near": "#6A6AFF", "far": "#FF6A6A"})
        self.step(FadeOut(grid), FadeIn(heat), FadeIn(key.next_to(text, DOWN, buff=0.6, aligned_edge=LEFT)))

        self.head("A printed page, and a note in the margin", "Pages: RVL-CDIP. Printed pages that were not used to fit the model",
                  notes="Look at the handwritten note and the stamp: they are flagged, the print is not.")
        both = Group(*[Group(picture(f"b1_{n}_page", height=5.4), picture(f"b1_{n}_map", height=5.4)).arrange(RIGHT, buff=0.08)
                       for n in ("mixed", "printed")]).arrange(RIGHT, buff=0.45)
        if both.width > 13.2:
            both.scale_to_fit_width(13.2)
        both.shift(DOWN * 0.15)
        self.play(FadeIn(both[0][0]), FadeIn(both[1][0]))
        self.step(FadeIn(both[0][1], shift=RIGHT * 0.2), FadeIn(both[1][1], shift=RIGHT * 0.2))

        m = r["median_flagged_share"]
        self.head("Promising, and not yet an accuracy",
                  f"{r['pages']['printed']} printed and {r['pages']['handwritten']} handwritten pages; {r['pages_checked_by_hand']} pages checked by hand so far",
                  notes="Page labels are noisy and Arabic was not tested.")
        chart = bars([("printed pages", m["printed"]), ("handwritten pages", m["handwritten"])], width=2.3, size=19)
        left = VGroup(txt("writing flagged on the median page", 21, weight=BOLD), chart).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        left.to_edge(LEFT, buff=0.5).shift(UP * 1.4)
        fails = Group(*[Group(picture(f"b1_{n}_map", height=4.4), txt(t, 18, SOFT)).arrange(DOWN, buff=0.12)
                        for n, t in [("fail_rules", "ruled lines flagged"), ("fail_table", "a printed table flagged")]])
        fails.arrange(RIGHT, buff=0.25).to_edge(RIGHT, buff=0.4).shift(DOWN * 0.1)
        self.play(FadeIn(left))
        self.step(FadeIn(fails))


class Closing(Page):
    def construct(self):
        self.head("Where we are, and what is still open", notes="The laptop froze on the full data: the training will run on Kaggle.")
        done = VGroup(txt("Done and measured", 25, weight=BOLD), bullets("LBP, HOG and linear SVM", "bagging, boosting, stacking", "autoencoder and linear probe",
                                                                         "the trap, measured", "a first trial of DINOv2", size=20))
        ready = VGroup(txt("Written, not trained yet", 25, weight=BOLD), bullets("layout detector", "DINOv2, four classes", "cross-source test", "the whole first stage", size=20))
        todo = VGroup(txt("Open questions", 25, weight=BOLD), bullets("does sending regions to readers beat\none reading of the whole page?", "how does it do on 50 real course pages?",
                                                                      "how noisy are the RVL-CDIP labels?", "handwritten formulas: not in our data", size=20))
        cols = VGroup(done, ready, todo)
        for c in cols:
            c.arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        cols.arrange(RIGHT, buff=0.75, aligned_edge=UP)
        if cols.width > 13:
            cols.scale_to_fit_width(13)
        cols.shift(UP * 0.5)
        self.play(FadeIn(done))
        self.step(FadeIn(ready))
        self.step(FadeIn(todo))

        self.head("Our project in five sentences", notes="Thank you. Questions? Backup slides follow.")
        lines = ["We wanted to classify course documents, but the classes were not visible in the images.",
                 "We moved to a more useful question: what is each region, and which tool should read it?",
                 f"Our first good score, {pct(results('baseline/default/results.json')['runs']['lbp+hog']['test_accuracy'])}, hid a trap: the model partly recognized the dataset.",
                 "We measured that trap: neither poorer images nor an autoencoder removed it.",
                 "So we rebuilt the project around it: several sources per class, and a test on sources never seen."]
        rows = VGroup(*[VGroup(txt(str(i + 1), 34, ACCENT, BOLD), txt(s, 23)) for i, s in enumerate(lines)])
        common = min(1, 11.8 / max(r[1].width for r in rows))  # one size for the five sentences
        for i, r in enumerate(rows):
            r[1].scale(common)
            r[0].move_to([-6.2, 2.1 - i * 1.05, 0])
            r[1].move_to([-5.6, 2.1 - i * 1.05, 0], aligned_edge=LEFT)
        self.play(FadeIn(rows[0]))
        for r in rows[1:]:
            self.step(FadeIn(r, shift=UP * 0.15), run_time=0.5)


class Backup(Page):
    def construct(self):
        self.play(FadeIn(VGroup(txt("Backup slides", 44, weight=BOLD), txt("for questions", 24, SOFT)).arrange(DOWN, buff=0.3)))


class IdeasSetAside(Page):
    def construct(self):
        self.head("Ideas we set aside, and how we would judge the routing")
        rows = [("idea", "why not"), ("Image search", "optional, of little use to a student"), ("Our own Arabic handwriting reader", "a whole project in itself"),
                ("Routing as our main contribution", "Tesseract already accepts Arabic and French in one call: the gain must be shown"),
                ("The 16 classes of RVL-CDIP", "once the goal was regions, it became a source of text only")]
        self.play(FadeIn(table(rows, [-6.5, -1.9], 2.35, 0.68, 20)))
        self.step(FadeIn(VGroup(txt("Planned test: reading errors, in characters, for", 22, weight=BOLD),
                                bullets("one Arabic + French call on the whole page", "our labels, then the right reader", "the true labels, then the right reader", size=21),
                                txt("If the third does not beat the first, routing is useless, however good our labels are.", 21)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
                         .to_corner(DL, buff=0.6)))


class ComposedPages(Page):
    def construct(self):
        self.head("Composed pages: the same treatment for every source", "Real lines from DocLayNet, freococo, IAM and IFN/ENIT. "
                  "Real labels: they are known because we placed the lines",
                  notes="Print is pasted too, so that pasted never means handwritten. These are true labels, not a model.")
        page, color = picture("composed_page", height=5.5).to_edge(LEFT, buff=0.6), picture("composed_labels", height=5.5)
        color.next_to(page, RIGHT, buff=0.25)
        self.play(FadeIn(page))
        self.step(FadeIn(color, shift=RIGHT * 0.2))
        say = VGroup(bullets("only the ink is pasted,\nprint and handwriting alike", "same range of heights\nand of sharpness for all",
                             "ruled, squared or plain paper\nunder every class", "1,640 pages, 11 sources", size=19),
                     legend(WRITING, 17).arrange(DOWN, buff=0.12, aligned_edge=LEFT)).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        self.step(FadeIn(say.next_to(color, RIGHT, buff=0.35)))


class LayoutBaseline(Page):
    def construct(self):
        self.head("Layout baseline: structure, no deep learning",
                  "Page: DocLayNet. Binarization, smearing (RLSA) and blocks are computed; the classifier is not trained yet",
                  notes="Steps 1 to 3 are really computed on this page. The random forest is still to be trained.")
        names = ["layout_page", "a0_ink", "a0_smeared"]
        titles = ["page", "1. binarize (Otsu)", "2. smear the ink", "3. connected blocks"]
        pages = Group(*[picture(n, height=4.1) for n in [*names, "layout_page"]]).arrange(RIGHT, buff=0.22).shift(UP * 0.35)
        caps = VGroup(*[txt(t, 18, SOFT).next_to(p, DOWN, buff=0.15) for t, p in zip(titles, pages)])
        self.play(FadeIn(pages[0]), FadeIn(caps[0]))
        for i in (1, 2):
            self.step(FadeIn(pages[i], shift=RIGHT * 0.3), FadeIn(caps[i]))
        im = pages[3][0]
        blocks = VGroup(*[Rectangle(width=w * im.width, height=h * im.height, color=ACCENT, stroke_width=1.5)
                          .move_to(im.get_corner(UL) + RIGHT * (x + w / 2) * im.width + DOWN * (y + h / 2) * im.height)
                          for x, y, w, h in FACTS["a0_blocks"]])
        self.step(FadeIn(pages[3], shift=RIGHT * 0.3), FadeIn(caps[3]), Create(blocks, lag_ratio=0.02), run_time=1.5)
        say = txt("4. 22 measurements per block (size, rules, crossings, line spacing) into a random forest, "
                  "with its out-of-bag error", 20, width=12.8)
        self.step(FadeIn(say.to_edge(DOWN, buff=0.75)))


class Distillation(Page):
    def construct(self):
        self.head("Distillation: keep the quality, drop the cost",
                  notes="The student sees a degraded page and must say what the teacher says of the clean one.")
        clean, bad = box("clean page"), box("degraded page", "blur, shadow, noise")
        teacher, student = box("DINOv2, frozen", "teacher, 22 M parameters", SOFT), box("MobileNetV3-small", "student, 0.9 M parameters", ACCENT)
        grid = VGroup(clean, teacher, bad, student).arrange_in_grid(2, 2, buff=(1.3, 0.9)).to_edge(LEFT, buff=0.6).shift(UP * 0.2)
        arrows = VGroup(Arrow(clean.get_right(), teacher.get_left(), buff=0.1, color=SOFT), Arrow(bad.get_right(), student.get_left(), buff=0.1, color=SOFT),
                        DoubleArrow(teacher.get_bottom(), student.get_top(), buff=0.08, color=ACCENT))
        same = txt("same answer", 18, ACCENT, BOLD).next_to(arrows[2], RIGHT, buff=0.1)
        self.play(FadeIn(clean), FadeIn(teacher), GrowArrow(arrows[0]))
        self.step(FadeIn(bad), FadeIn(student), GrowArrow(arrows[1]))
        self.step(FadeIn(arrows[2]), FadeIn(same))
        self.step(FadeIn(txt("The student learns to ignore the scanner: no label is used.\nGoal: at least 20 times faster on a processor, "
                             "at most 2 points lost.", 22).to_edge(DOWN, buff=0.8)))


class Fusion(Page):
    def construct(self):
        self.head("Putting the two answers together: simple, readable rules")
        rules = VGroup(
            VGroup(txt("figure that B sees as handwriting", 21), txt("handwriting, Arabic or Latin", 21, weight=BOLD)),
            VGroup(txt("table", 21), txt("stays a table, content printed or handwritten", 21)),
            VGroup(txt("formula", 21), txt("stays a formula", 21)),
            VGroup(txt("all other ink", 21), txt("the label given by B", 21)),
            VGroup(txt("ink far from every class", 21), txt("unknown", 21, weight=BOLD)))
        for r in rules:
            r.insert(1, Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0, color=SOFT, stroke_width=3))
            r.arrange(RIGHT, buff=0.25)
        rules.arrange(DOWN, buff=0.5, aligned_edge=LEFT).to_edge(LEFT, buff=0.6)
        if rules.width > 12.5:
            rules.scale_to_fit_width(12.5).to_edge(LEFT, buff=0.6)
        self.play(FadeIn(rules[0]))
        self.step(LaggedStart(*[FadeIn(r) for r in rules[1:]], lag_ratio=0.3))


class Cost(Page):
    def construct(self):
        # measured on our machine, APPROACH.md section 2
        rows = [("DINOv2-small", 5.5), ("YOLO11n, 640 px", 0.020), ("MobileNetV3-small", 0.010)]
        self.head("Cost: seconds per page on a CPU", "Measured on our 12-thread CPU. Network alone, except DINOv2, which includes reading and preparing the page",
                  notes="Nothing to train does not mean cheap to run: hence the distillation.")
        chart = bars(rows, width=7, top=5.5, thick=0.55, gap=0.4, highlight={0}, size=23,
                     show=lambda s: f"{s:g} s" if s >= 1 else f"{1000 * s:.0f} ms").move_to(UP * 0.6)
        self.play(FadeIn(chart))
        self.step(FadeIn(txt("DINOv2 needs no training, but it is too slow to run on every page.\nThe goal of the distillation: at least 20 times faster, at most 2 points lost.", 23)
                         .to_edge(DOWN, buff=1)))


class Targets(Page):
    """The goals are real and were written before any training."""

    def construct(self):
        self.head("What we promised, before training", "APPROACH.md, section 7, written before any model of this plan was trained",
                  notes="Fixed in advance so that we cannot move the goal afterwards. A missed goal is reported like the others.")
        rows = [("A1  detector", "beats A0; table 75, figure 65, formula 55 or more", "1024 px once, then report"),
                ("Pasted handwriting", "fewer handwriting errors, at most 1 point lost", "keep the version without"),
                ("B1  DINOv2", "at least 5 points above handcrafted, cross-source", "keep boosting, lighter"),
                ("B2  stacking", "at least 1 point above its best part", "drop it"),
                ("B3  student", "at most 2 points below B1, at least 20 times faster", "DINOv2 at lower zoom")]
        self.play(FadeIn(table([("", "kept if", "otherwise"), *rows], [-6.5, -3.5, 3.4], 2.15, 0.82, 20)))
        self.step(FadeIn(txt("Not measured yet: training comes next.", 24, weight=BOLD)
                         .to_edge(DOWN, buff=0.75)))
