# Slides

Built with [manim-slides](https://manim-slides.eertmans.be) (already in `.venv`). Run everything from the project folder.

```sh
.venv/bin/python presentation/prepare.py           # real images and numbers -> data/slides/assets/  (~15 s)
.venv/bin/python presentation/examples.py          # temporary pictures -> data/slides/examples/
.venv/bin/python presentation/build.py             # every section -> data/slides/presentation.html  (--final for 1080p)
.venv/bin/python presentation/build.py Problem     # render one section again
chromium data/slides/presentation.html             # one file, works offline; arrows to move, S for the speaker notes
```

| File | Role |
|---|---|
| `prepare.py` | collects pages, patches, heat maps, reconstructions and lines from `data/` and `results/` |
| `examples.py`, `examples.json` | temporary pictures and **invented** numbers, for what has not run yet |
| `palette.py` | one color per label |
| `theme.py` | text, images, bars, boxes, empty slots |
| `deck.py` | one class per section; `DECK` sets the order |
| `build.py` | renders the sections and exports the HTML file |

## Examples, and how they disappear

What has not run yet is shown as an **example with a yellow mark**: the numbers are invented (round values), and the pictures
are drawn from the true labels with a few mistakes added by hand. **They are not results: keep the mark, and say so during
the talk.** `build.py` ends with the list of what is still an example. Another version:

```sh
.venv/bin/python presentation/build.py --no-examples    # holes marked NOT RUN YET instead
```

Real results replace them without touching the slides:

1. Unpack `rfvi_trained.zip` (from `notebooks/Train-Kaggle.ipynb`) in the project folder. The charts now read `results/`.
2. `.venv/bin/python presentation/examples.py --real` draws the pictures with the trained models, into
   `data/slides/incoming/` (one page at a time, no training; this option has never been run).
3. `.venv/bin/python presentation/build.py`, then read the titles and comments again: they must agree with the real numbers.

| Example | Section | Replaced by |
|---|---|---|
| weights of the forest | LayoutBaseline | `results/layout/forest.json` |
| scores of A0 and A1, handwriting errors | LayoutDetector | `results/layout/results.json` |
| stacking, cross-source chart | LaterSteps, CrossSource | `results/writing/dinov2.json`, `student.json` |
| whole system | Fusion | `results/fusion/results.json` |
| `a0_output`, `a1_output`, `a1_without_handwriting`, `a1_with_handwriting`, `b1_output`, `b3_output`, `fusion_output` | several | `data/slides/incoming/NAME.png` |

The section `Targets` has no example on purpose: its goals are real, and nothing is claimed before it is measured.

Use the colors of `COLORS` in `palette.py` in these pictures, so that a label keeps its color during the whole talk.

Scores are read from `results/*/results.json` at each build, so they follow new runs. Typed by hand, from `APPROACH.md`:
the times of section `Cost`, the parameter counts, the goals of section
`Targets`, the medians of section `SameTreatment`, and the lists of section `Closing`.

`novelty.heatmap` deletes its old maps at each run, so `prepare.py` keeps its own copies. `--refresh` takes the new ones;
check `HEATMAPS` at the top of `prepare.py` then, because a file number may point to another page.

The dataset images stay in `data/` (git-ignored): we do not redistribute them.
