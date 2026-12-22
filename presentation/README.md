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
| `palette.py` | one color per label |
| `theme.py` | text, images, bars, boxes |
| `deck.py` | one class per section; `TALK` then `BACKUP` set the order |
| `build.py` | renders the sections and exports the HTML file |

## What the slides show

- **Only what was measured.** There is no placeholder: the detector, the four-class DINOv2, the cross-source test and the whole
  system are presented as a plan, without any score, until the training on Kaggle is done. `results/smoke/` is never read:
  its numbers come from a few pages and mean nothing.
- **The tutorials (LBP, HOG) use one real patch**, with the library and settings of `rfvi.baseline` (`prepare.py`, step
  `tutorial`). The small out-of-bag example is a real random draw; the out-of-fold one is a diagram.
- **The bug pictures** are real images on which the old fault is made again (`prepare.py`, step `bugs`).

**Length.** The talk is longer than 15 minutes. To shorten it, move names from `TALK` to `BACKUP` in `deck.py` and run `build.py`:
the slides stay available after the last one, for questions.

Scores are read from `results/*/results.json` at each build, so they follow new runs. Typed by hand: the dataset sizes and
licences (sections `Datasets`, `Licences`), the times (`Platform`, `Cost`), the parameter counts, the goals (`Targets`), the
medians of the page cleaner (`LookAtImages`), and the lists of `Closing`.

Licences were checked in December 2026 on the official pages: RIMES (Zenodo 10812725, CC BY-NC 4.0) and IAM (non-commercial research)
are stricter there than the "MIT" written on the copies we downloaded.

`novelty.heatmap` deletes its old maps at each run, so `prepare.py` keeps its own copies. `--refresh` takes the new ones;
check `HEATMAPS` at the top of `prepare.py` then, because a file number may point to another page.

The dataset images stay in `data/` (git-ignored): we do not redistribute them.
