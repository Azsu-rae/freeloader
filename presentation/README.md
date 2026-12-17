# Slides

Built with [manim-slides](https://manim-slides.eertmans.be) (already in `.venv`). Run everything from the project folder.

```sh
.venv/bin/python presentation/prepare.py           # real images and numbers -> data/slides/assets/  (~15 s)
.venv/bin/python presentation/build.py             # every section -> data/slides/presentation.html  (--final for 1080p)
.venv/bin/python presentation/build.py Problem     # render one section again
chromium data/slides/presentation.html             # one file, works offline; arrows to move, S for the speaker notes
```

| File | Role |
|---|---|
| `prepare.py` | collects pages, patches, heat maps, reconstructions and lines from `data/` and `results/` |
| `theme.py` | colors, text, images, bars, boxes, empty slots |
| `deck.py` | one class per section; `DECK` sets the order |
| `build.py` | renders the sections and exports the HTML file |

## When an approach has run

A result that does not exist yet is shown as a dashed box marked **NOT RUN YET**. To fill it, save a picture under this
name in `data/slides/incoming/` and build the section again. No code to change.

| Picture | Section | Expected content |
|---|---|---|
| `a0_output.png` | LayoutBaseline | page with labelled blocks, feature importances |
| `a1_output.png` | LayoutDetector | the page of `assets/layout_page.png` with the boxes found (same proportions) |
| `a1_without_handwriting.png`, `a1_with_handwriting.png` | LayoutDetector | same page with handwriting, both trainings |
| `b1_output.png` | FrozenFeatures | one page colored by the four classes |
| `b2_output.png` | LaterSteps | stacking against its parts |
| `b3_output.png` | LaterSteps | student and teacher on one page |
| `cross_source.png` | CrossSource | macro-F1 per method, cross-source and ordinary |
| `fusion_output.png` | Fusion | a real course page with the seven labels |

Use the colors of `COLORS` in `theme.py` in these pictures, so that a label keeps its color during the whole talk.

Scores are read from `results/*/results.json` at each build, so they follow new runs. Typed by hand, from `APPROACH.md`:
the times of section `Cost`, the parameter counts, the keep-or-drop thresholds, and the lists of section `Closing`.

`novelty.heatmap` deletes its old maps at each run, so `prepare.py` keeps its own copies. `--refresh` takes the new ones;
check `HEATMAPS` at the top of `prepare.py` then, because a file number may point to another page.

The dataset images stay in `data/` (git-ignored): we do not redistribute them.
