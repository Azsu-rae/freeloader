"""The slides. One class per section, so that sections can be moved, dropped or rendered alone.

The order of the talk is DECK, below. Speaker notes are in `notes=` and shown by the presenter view.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from theme import *  # noqa: E402,F403  (manim's own convention)

DECK = ["Opening", "Problem", "TwoQuestions", "LayoutBaseline", "LayoutDetector", "WritingData", "Handcrafted",
        "Ensembles", "Shortcut", "Autoencoder", "FrozenFeatures", "LaterSteps", "CrossSource", "Fusion", "Cost",
        "Closing"]
WRITING = ["printed_latin", "printed_arabic", "handwritten_latin", "handwritten_arabic"]
LAYOUT = ["text", "table", "figure", "formula"]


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
        end = txt("One large model for every page is slow and expensive:\na light first stage decides who reads what.", 23, width=6.6)
        self.step(FadeIn(end.next_to(rows, DOWN, buff=0.8, aligned_edge=LEFT)))


class TwoQuestions(Page):
    def construct(self):
        self.head("Two different questions, two different methods",
                  notes="Train where we have good labels. Do not train where we do not.")
        cols = VGroup()
        for name, ask, rest in [
            ("A. Layout", "Where are the tables, figures, formulas?",
             ["seen at page scale: grids, frames", "exact boxes on about 69,000 pages", "supervised object detection"]),
            ("B. Writing type", "Printed or handwritten? Arabic or Latin?",
             ["seen in the strokes of a few letters", "no page carries our labels", "frozen features + simple classifier"]),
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


class LayoutBaseline(Page):
    def construct(self):
        self.head("A0  ·  Baseline: structure, no deep learning",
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
        say = txt("4. about 15 measurements per block (size, rules, crossings, line spacing) into a random forest, "
                  "with its out-of-bag error", 20, width=12.8)
        self.step(FadeIn(say.to_edge(DOWN, buff=0.75)))
        self.head("A0  ·  Result")
        self.play(FadeIn(slot("a0_output", "A0: random forest on blocks", "labelled blocks and feature importances",
                              11, 5)))


class LayoutDetector(Page):
    def construct(self):
        self.head("A1  ·  Main model: a nano detector (YOLO11n)", "Left: true boxes from DocLayNet")
        page = picture("layout_page", height=5.1).to_edge(LEFT, buff=0.45)
        truth = VGroup(*[region(page[0], b["box"], b["region"]) for b in FACTS["layout_boxes"]])
        out = slot("a1_output", "A1: YOLO11n output", "the same page, with the boxes found", page.width, 5.1)
        out.next_to(page, RIGHT, buff=0.3)
        caps = VGroup(txt("truth", 18, SOFT).next_to(page, DOWN, buff=0.12), txt("found", 18, SOFT).next_to(out, DOWN, buff=0.12))
        info = bullets("pre-trained on photos, fine-tuned", "2.6 M parameters", "4 classes", "no mirroring: mirrored\nwriting does not exist",
                       size=19).next_to(out, RIGHT, buff=0.45).shift(UP * 0.6)
        keys = legend(LAYOUT, 17).arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(info, DOWN, buff=0.6, aligned_edge=LEFT)
        self.play(FadeIn(page), FadeIn(caps[0]), Create(truth, lag_ratio=0.05), FadeIn(info), FadeIn(keys))
        self.step(FadeIn(out), FadeIn(caps[1]))
        self.head("A1  ·  It has hardly seen any handwriting: does it matter?",
                  notes="DocLayNet has almost no handwriting. In a very short trial a signature came out as a figure.")
        pair = Group(slot("a1_without_handwriting", "Trained on DocLayNet only", "handwriting called a figure?", 5.8, 4),
                     slot("a1_with_handwriting", "Handwriting pasted in training", "labelled as text", 5.8, 4)).arrange(RIGHT, buff=0.5)
        self.play(FadeIn(pair))
        self.play(FadeIn(txt("Measure: how often handwriting is called table, figure or formula", 22).next_to(pair, DOWN, buff=0.4)))


class WritingData(Page):
    def construct(self):
        self.head("B  ·  Four kinds of writing",
                  "48 × 96 test patches, half of them degraded on purpose. Examples that the baseline gets right")
        grid = Group()
        for c in WRITING:
            row = Group(*[picture(f"patch_{c}_{i}", width=1.85, pixels=True) for i in range(5)]).arrange(RIGHT, buff=0.12)
            grid.add(Group(tag(c, 19), row))
        for i, (name, row) in enumerate(grid):
            row.move_to(RIGHT * 1.6 + UP * (2 - i * 1.25))
            name.next_to(row, LEFT, buff=0.35)
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in grid], lag_ratio=0.25), run_time=1.8)
        self.step(FadeIn(txt("A patch shows 2 to 4 letters: some cannot be labelled, even by a person.", 22)
                         .to_edge(DOWN, buff=0.65)))


class Handcrafted(Page):
    def construct(self):
        r = results("baseline/degraded/results.json")
        self.head("B0  ·  Baseline: describe the strokes by hand", "Patch: KHATT (handwritten Arabic), test set")
        steps = [("b0_patch", "patch"), ("b0_binary", "ink only"), ("b0_lbp", "LBP: local texture"), ("b0_hog", "HOG: stroke directions")]
        pics = Group(*[Group(picture(n, width=2.9, pixels=True), txt(t, 20, SOFT)).arrange(DOWN, buff=0.15) for n, t in steps])
        pics.arrange(RIGHT, buff=0.3).shift(UP * 1.5)
        self.play(FadeIn(pics[0]))
        self.step(FadeIn(pics[1], shift=RIGHT * 0.2))
        self.step(FadeIn(pics[2], shift=RIGHT * 0.2), FadeIn(pics[3], shift=RIGHT * 0.2))
        runs = r["runs"]
        chart = bars([(n, runs[k]["test_accuracy"]) for n, k in [("LBP", "lbp"), ("HOG", "hog"), ("LBP + HOG", "lbp+hog")]],
                     width=6, highlight={2}).move_to(DOWN * 1.4)
        self.step(FadeIn(chart), FadeIn(txt("accuracy of a linear SVM on degraded patches (chance: 25%)", 17, SOFT).next_to(chart, DOWN, buff=0.3)))

        self.head("B0  ·  Where it goes wrong", f"LBP + HOG + linear SVM, {r['n']['test']:,} test patches. Errors drawn at random among the readable ones")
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


class Ensembles(Page):
    def construct(self):
        runs = results("ensembles/degraded/results.json")["runs"]
        self.head("B0  ·  Ensembles: which ones help?", "Same degraded test patches for every model. Bars start at zero")
        order = [("linear SVM", "single linear SVM (LBP+HOG)"), ("bagging, 15 SVMs", "bagging, 15 linear SVMs (LBP+HOG)"),
                 ("stacking, out-of-fold", "stacking (SVM-LBP, SVM-HOG, GB-LBP)"), ("gradient boosting", "gradient boosting (LBP+HOG)")]
        values = [(n, runs[k]["test_accuracy"]) for n, k in order]
        best = max(range(4), key=lambda i: values[i][1])
        chart = bars(values, width=7, thick=0.5, gap=0.35, highlight={best}, size=23).move_to(UP * 0.9)
        for i, row in enumerate(chart):
            (self.play if i == 0 else self.step)(FadeIn(row[0]), GrowFromEdge(row[1], LEFT), FadeIn(row[2]), run_time=0.7)
        oob = runs["bagging, 15 linear SVMs (LBP+HOG)"]["oob_accuracy"]
        say = bullets(f"Bagging: no gain (out-of-bag {pct(oob)}). A linear SVM is stable, so its copies agree.",
                      "Boosting is the best handcrafted model: the score that the next methods must beat.", size=22)
        self.step(FadeIn(say.to_edge(DOWN, buff=0.8)))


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


class FrozenFeatures(Page):
    def construct(self):
        r = results("novelty/results.json")
        self.head("B1  ·  Frozen DINOv2 features: how unlike print is it?", "Page: RVL-CDIP. Real output of novelty.heatmap, one-class version",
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

        self.head("B1  ·  A printed page, and a note in the margin", "Pages: RVL-CDIP. Printed pages that were not used to fit the model",
                  notes="Look at the handwritten note and the stamp: they are flagged, the print is not.")
        both = Group(*[Group(picture(f"b1_{n}_page", height=5.4), picture(f"b1_{n}_map", height=5.4)).arrange(RIGHT, buff=0.08)
                       for n in ("mixed", "printed")]).arrange(RIGHT, buff=0.45)
        if both.width > 13.2:
            both.scale_to_fit_width(13.2)
        both.shift(DOWN * 0.15)
        self.play(FadeIn(both[0][0]), FadeIn(both[1][0]))
        self.step(FadeIn(both[0][1], shift=RIGHT * 0.2), FadeIn(both[1][1], shift=RIGHT * 0.2))

        m = r["median_flagged_share"]
        self.head("B1  ·  Promising, and not yet an accuracy",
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
        nxt = txt("Next: from one class to four,\nthen the cross-source test.", 22)
        self.step(FadeIn(nxt.next_to(left, DOWN, buff=0.9, aligned_edge=LEFT)))
        self.head("B1  ·  Four classes")
        self.play(FadeIn(slot("b1_output", "B1: four classes", "one page colored by printed / handwritten, Latin / Arabic", 11, 5)))


class LaterSteps(Page):
    def construct(self):
        self.head("B2  ·  Stacking: do handcrafted features still add something?")
        self.play(FadeIn(slot("b2_output", "B2: boosting + B1, out-of-fold", "keep it only if it gains at least 1 point", 11, 5)))
        self.head("B3  ·  Distillation: keep the quality, drop the cost",
                  notes="The student sees a degraded page and must say what the teacher says of the clean one.")

        def box(a, b, color):
            t = VGroup(txt(a, 22, weight=BOLD), txt(b, 17, SOFT)).arrange(DOWN, buff=0.1)
            return VGroup(RoundedRectangle(width=3.7, height=1.2, corner_radius=0.1, color=color, fill_color=CARD, fill_opacity=1), t)
        clean, bad = box("clean page", "", LINE), box("degraded page", "blur, shadow, noise", LINE)
        teacher, student = box("DINOv2, frozen", "teacher, 22 M parameters", SOFT), box("MobileNetV3-small", "student, 0.9 M parameters", ACCENT)
        grid = VGroup(clean, teacher, bad, student).arrange_in_grid(2, 2, buff=(1.3, 0.9)).to_edge(LEFT, buff=0.6).shift(UP * 0.2)
        arrows = VGroup(Arrow(clean.get_right(), teacher.get_left(), buff=0.1, color=SOFT), Arrow(bad.get_right(), student.get_left(), buff=0.1, color=SOFT),
                        DoubleArrow(teacher.get_bottom(), student.get_top(), buff=0.08, color=ACCENT))
        same = txt("same answer", 18, ACCENT, BOLD).next_to(arrows[2], RIGHT, buff=0.1)
        self.play(FadeIn(clean), FadeIn(teacher), GrowArrow(arrows[0]))
        self.step(FadeIn(bad), FadeIn(student), GrowArrow(arrows[1]))
        self.step(FadeIn(arrows[2]), FadeIn(same))
        self.step(FadeIn(slot("b3_output", "B3: student vs teacher", "same page, both maps", 3.8, 4).to_edge(RIGHT, buff=0.4).shift(UP * 0.2)))


class CrossSource(Page):
    def construct(self):
        self.head("The main test for B: sources never seen in training", "One real line per source, reduced to its ink in the same way",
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
        self.head("Cross-source results")
        self.play(FadeIn(slot("cross_source", "Macro-F1 on lines, B0 to B3", "cross-source first, ordinary score second", 11, 5)))


class Fusion(Page):
    def construct(self):
        self.head("Putting A and B together")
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
        if rules.width > 7.6:
            rules.scale_to_fit_width(7.6).to_edge(LEFT, buff=0.6)
        self.play(FadeIn(rules[0]))
        self.step(LaggedStart(*[FadeIn(r) for r in rules[1:]], lag_ratio=0.3))
        self.step(FadeIn(slot("fusion_output", "Final output", "a real course page, seven labels", 4.5, 5.4).to_edge(RIGHT, buff=0.5)))
        self.play(FadeIn(legend(WRITING + LAYOUT[1:], 15).to_edge(DOWN, buff=0.35)))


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


class Closing(Page):
    def construct(self):
        self.head("Where we are")
        done = VGroup(txt("Done", 26, weight=BOLD), bullets("handcrafted baseline and ensembles", "autoencoder and linear probe",
                                                           "first DINOv2 heat maps (one class)", size=22))
        todo = VGroup(txt("Next", 26, weight=BOLD), bullets("cross-source test of B0 and B1", "layout: A0, then YOLO11n",
                                                           "stacking, distillation, fusion", "40 real course pages, opened once", size=22))
        for c in (done, todo):
            c.arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        VGroup(done, todo).arrange(RIGHT, buff=1.2, aligned_edge=UP).shift(UP * 0.9)
        self.play(FadeIn(done))
        self.step(FadeIn(todo))
        limits = VGroup(txt("Known limits", 26, weight=BOLD), bullets("handwritten formulas are not covered",
                        "one label per line, even when Arabic and Latin are mixed", "writing on top of print is not separated", size=22))
        self.step(FadeIn(limits.arrange(DOWN, buff=0.3, aligned_edge=LEFT).next_to(VGroup(done, todo), DOWN, buff=0.5, aligned_edge=LEFT)))
