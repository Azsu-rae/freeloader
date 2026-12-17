"""Every result in one page, checked against the targets fixed in APPROACH.md, section 7, before any training.

Reads results/**/*.json; steps that were not run are simply absent.

Run:  python -m report     (writes results/summary.md and results/figures/)
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np

from runtime import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIGURES = OUT / "figures"
INK, SOFT, OWN, OTHER = "#191919", "#666666", "#f47230", "#257de0"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0c2f5c"])
WRITING = ["printed Latin", "printed Arabic", "handwritten Latin", "handwritten Arabic"]
LABELS = [*WRITING, "table", "figure", "formula"]
TITLES = {"svm": "B0 LBP+HOG, linear SVM", "boosting": "B0 LBP+HOG, boosting", "gaussian": "B1 DINOv2, Gaussians",
          "probe": "B1' DINOv2, linear probe", "stacking": "B2 stacking", "student": "B3 distilled, Gaussians"}


def read(name: str) -> dict:
    f = OUT / name
    return json.loads(f.read_text()) if f.exists() else {}


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def verdict(ok: bool | None) -> str:
    return "not measured" if ok is None else "**reached**" if ok else "**missed**"


def matrix(m: list, rows: list[str], cols: list[str], title: str, file: str) -> None:
    """Rows are true labels, in shares of the row."""
    m = np.array(m, float)
    share = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.6 + 0.85 * len(cols), 1.4 + 0.6 * len(rows)))
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(*share.shape):
        if share[i, j] >= 0.005:
            ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", color=SOFT)
    ax.set_yticks(range(len(rows)), rows, color=SOFT)
    ax.set_xlabel("answer", color=SOFT)
    ax.set_ylabel("truth", color=SOFT)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / file, dpi=150)
    plt.close(fig)


def cross(r: dict, method: str, where: str = "other") -> float:
    return float(np.mean([r[d][method][where]["macro_f1"] for d in ("g1_to_g2", "g2_to_g1")]))


def writing() -> tuple[list[str], list[list[str]]]:
    r, s = read("writing/dinov2.json"), read("writing/student.json")
    if not r:
        return [], []
    found = [(m, r, m) for m in ("svm", "boosting", "gaussian", "probe", "stacking")]
    found += [("student", s, "gaussian")] if s else []
    rows = [[TITLES[k], *(f"{pct(d[w][m]['other']['macro_f1'])} ({pct(d[w][m]['other']['ci95'][0])}–"
                          f"{pct(d[w][m]['other']['ci95'][1])})" for w in ("g1_to_g2", "g2_to_g1")),
             f"**{pct(cross(d, m))}**", pct(cross(d, m, "own")), pct(d["all"][m]["g1+g2"]["macro_f1"])] for k, d, m in found]
    text = ["## B. Writing type", "", "Macro-F1 on lines, in %. *Cross-source*: learned on one group of sources, tested on "
            "the other. This is the main result.", ""]
    text += table(["Method", "g1 → g2", "g2 → g1", "cross-source mean", "same sources", "learned on all"], rows)

    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.5 * len(found)))
    for i, (k, d, m) in enumerate(reversed(found)):
        a, b = cross(d, m), cross(d, m, "own")
        ax.plot([100 * a, 100 * b], [i, i], color="#d8d8d8", lw=2, zorder=1)
        ax.scatter(100 * b, i, s=70, color=OWN, edgecolor="white", lw=2, zorder=2, label="same sources" if i == 0 else None)
        ax.scatter(100 * a, i, s=70, color=OTHER, edgecolor="white", lw=2, zorder=3, label="cross-source" if i == 0 else None)
        ax.annotate(f"{100 * a:.0f}", (100 * a, i), (0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(found)), [TITLES[k] for k, _, _ in reversed(found)], color=SOFT)
    ax.set_ylim(-0.6, len(found) - 0.3)
    ax.set_xlabel("macro-F1 on lines (%)", color=SOFT)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=SOFT)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, 1.2), ncol=2, labelcolor=SOFT)
    fig.tight_layout()
    fig.savefig(FIGURES / "writing_ladder.png", dpi=150)
    plt.close(fig)
    for w in ("g1_to_g2", "g2_to_g1"):
        matrix(r[w]["gaussian"]["other"]["confusion"], WRITING, WRITING,
               f"B1, {w.replace('_to_', ' to ')}: % of the lines of each class", f"writing_{w}.png")

    b0, b1, b2 = (cross(r, m) for m in ("boosting", "gaussian", "stacking"))
    speed = read("fusion/speed.json").get("cpu", {}).get("student is faster by")
    targets = [["B1 ≥ 5 points above B0", f"{100 * (b1 - b0):+.1f}", verdict(b1 - b0 >= 0.05)],
               ["B2 ≥ 1 point above its best part", f"{100 * (b2 - max(b0, b1)):+.1f}", verdict(b2 - max(b0, b1) >= 0.01)]]
    if s:
        targets.append(["B3 at most 2 points below B1", f"{100 * (cross(s, 'gaussian') - b1):+.1f}",
                        verdict(cross(s, "gaussian") >= b1 - 0.02)])
    targets.append(["B3 ≥ 20 times faster on CPU", "–" if speed is None else f"{speed:.0f}×",
                    verdict(None if speed is None else speed >= 20)])
    check = read("writing/source_check.json")
    if check:
        text += ["Can the features name the dataset, inside one class? Balanced accuracy (chance level in brackets); "
                 "closer to chance is better.", ""]
        classes = list(next(iter(check.values())))
        text += table(["Features", *(c.replace("_", " ") for c in classes)],
                      [[f, *(f"{pct(d[c]['balanced_accuracy'])} ({pct(d[c]['chance'])})" for c in classes)]
                       for f, d in check.items()])
    return text, targets


def layout() -> tuple[list[str], list[list[str]]]:
    r = read("layout/results.json")
    models = [(m, t) for m, t in (("forest", "A0 blocks + random forest"), ("clean", "A1 YOLO11n"),
                                  ("hand", "A1 YOLO11n + pasted handwriting")) if "test" in r.get(m, {})]
    if not models:
        return [], []
    regions = ["text", "table", "figure", "formula"]
    text = ["## A. Layout", "", "AP50-95 (AP50) per class on the DocLayNet test pages, in %.", ""]
    text += table(["Model", *regions, "handwriting taken for something else (% of its ink)"],
                  [[t, *(f"{pct(r[m]['test'][c]['AP50-95'])} ({pct(r[m]['test'][c]['AP50'])})" for c in regions),
                    pct(r[m].get("mixed_test", {}).get("handwriting_ink"))] for m, t in models])
    targets = []
    kept = r.get("chosen")
    if kept:
        text += [f"Kept for the system, from validation pages: **{kept}**.", ""]
        for c, goal in (("table", 0.75), ("figure", 0.65), ("formula", 0.55)):
            v = r[kept]["test"][c]["AP50-95"]
            targets.append([f"A1, {c}: AP50-95 ≥ {100 * goal:.0f}", pct(v), verdict(v >= goal)])
        if "test" in r.get("forest", {}):
            ok = all(r[kept]["test"][c]["AP50-95"] > r["forest"]["test"][c]["AP50-95"] for c in regions[1:])
            targets.append(["A1 above A0 on the three non-text classes", "", verdict(ok)])
        c = r["choice"]
        targets += [["Pasted handwriting: fewer handwriting errors (validation)",
                     f"{-100 * c['validation_handwriting_errors_removed']:+.1f}",
                     verdict(c["validation_handwriting_errors_removed"] > 0)],
                    ["Pasted handwriting: at most 1 point lost on DocLayNet (validation)",
                     f"{-100 * c['validation_AP_lost']:+.1f}", verdict(c["validation_AP_lost"] <= 0.01)]]
    return text, targets


def system() -> list[str]:
    r, text = read("fusion/results.json"), []
    if r:
        text += ["## Whole system, on composed mixed pages", "", "IoU on ink pixels, in %. These pages are composed: the "
                 "scores are optimistic.", ""]
        keys = list(next(iter(r.values()))["iou"])
        text += table(["System", *(k.replace("_", " ") for k in keys), "mean", "ink sent to the right reader"],
                      [[n, *(pct(d["iou"][k]) for k in keys), f"**{pct(d['mean_iou'])}**", pct(d["right_reader"])]
                       for n, d in r.items()])
        matrix(np.array(r["chosen"]["confusion"])[1:-1], LABELS, ["no answer", *LABELS, "unknown"],
               "Whole system, mixed pages: % of the ink of each label", "system_mixed.png")
    for name, title in (("final", "the 40 final pages"), ("dev", "the 10 development pages (not a result)")):
        d = read(f"fusion/real_{name}.json")
        if d:
            text += [f"## Real course pages: {title}", "",
                     f"Mean IoU **{pct(d['mean_iou'])}** ({pct(d['mean_iou_ci95'][0])}–{pct(d['mean_iou_ci95'][1])}), ink sent "
                     f"to the right reader **{pct(d['right_reader'])}**, {d['pages']} pages."
                     + (f" Second person: mean IoU {pct(d['second_person']['mean_iou'])} on "
                        f"{d['second_person']['pages']} pages." if "second_person" in d else ""), ""]
            text += table(["", *d["iou"]], [["IoU", *(pct(v) for v in d["iou"].values())]])
    s = read("fusion/speed.json")
    if s:
        both = [k for k in ("cpu", "cuda") if k in s]
        text += ["## Cost", "", f"Seconds per page ({s['cpu_threads']} CPU threads; GPU: {s['gpu']}). Parameters: "
                 + ", ".join(f"{k} {v / 1e6:.1f} M" for k, v in s["parameters"].items()) + ".", ""]
        text += table(["Part", *both], [[k, *(f"{s[b][k]:.3f}" for b in both)] for k in s["cpu"] if "faster" not in k])
    return text


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    a, ta = layout()
    b, tb = writing()
    text = ["# Results", "", "Written by `python -m report`. Do not edit by hand.", ""]
    if ta or tb:
        text += ["## Targets fixed before training", ""] + table(["Target", "Measured", ""], ta + tb)
    (OUT / "summary.md").write_text("\n".join(text + a + b + system()))
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
