# Overnight work log (2026-12-17, 02:13 → stop at 04:00)

Nothing here is committed: review the changes and commit what you want to keep.

## Done

- **DocLayNet moved and cleaned.** Deleted the partial extraction (`PNG/`, `COCO/`, `__MACOSX/`,
  about 4.8 GB) and moved `DocLayNet_core.zip` to `~/datasets/DocLayNet/`, next to the Hugging Face
  loader repo. `~/data` is gone (it held nothing else). The zip is listed in that repo's
  `.git/info/exclude`, so `git status` there ignores it. Before deleting `COCO/`, the three JSON
  files were checked byte-identical (CRC-32 and size) to the copies inside the zip.
- **`DocLayNet.ipynb` reads only from the zip** (annotations and pages), never extracts. Re-run,
  outputs saved.
- **Report, section 2:** DocLayNet subsection (licence, role, the notebook's findings, split
  after deduplication, domain shift); a table of final split sizes per dataset; RVL-CDIP
  deduplication count (248 pages); KHATT split sizes. Compiles.
- **`rfvi/manifests.py`** (`python -m rfvi.manifests`, ~30 s): one parquet manifest per dataset in
  `data/manifests/`, with split, style, script, group (document/form/writer) and cleaning applied
  (RVL-CDIP dedup by hash, KHATT form-level split 85/15 seed 0 with the given validation set as
  test, IFN/ENIT a–c/d/e minus the 12 mislabeled pf001 words, DocLayNet dedup by zip CRC and
  boxes clipped to the page). Checks that no group crosses splits: none does.
  - RVL-CDIP drops 248 pages, not ~218: some Bates numbers occur in up to 10 folders (467 files
    under the 217 shared names). One identical group has conflicting labels and is dropped whole.
  - I first wrote the DocLayNet split sizes into the report by hand and they were wrong; they are
    now taken from the manifest (68,938 / 6,482 / 4,993).
  - `data/` is git-ignored: the manifests are rebuilt by the script.
- **`rfvi/render.py`** (`python -m rfvi.render`, ~50 s): printed text lines, **Arabic and French
  rendered the same way**, so that rendering is not a clue to the script. 12,000 lines per script
  in `data/rendered/`, manifest `data/manifests/rendered.parquet`.
  - Text: Arabic and French UI translations already on this machine (`/usr/share/locale`): real
    sentences, no download. Sentences with placeholders, code, or characters outside a per-script
    whitelist are dropped (this removed missing-glyph boxes and broken sentences).
  - Fonts: 11 Arabic faces (Noto Naskh, Noto Sans Arabic, Noto Kufi, DejaVu Sans), 12 Latin.
    Font variety is limited for Arabic: installing more Arabic fonts (Amiri, Scheherazade,
    Cairo…) would help.
  - Split by program (one .mo file = one group), 80/10/10; no sentence in two splits.
  - Arabic shaping (letter joining, right to left) checked visually: correct.
- **`rfvi/patches.py`** (`python -m rfvi.patches`, ~2 min): 48×96 text patches for the four
  classes (printed/handwritten × Latin/Arabic), 6,000 / 1,500 / 1,500 per class for
  train / val / test, in `data/patches/*.npz`. Same steps for every source: binarize → tight crop
  to the ink → rescale to 48 px text height → windows with enough ink and at least one real
  stroke. RVL-CDIP pages are cut into lines with a projection profile first.
  - Recipe: printed Latin = ½ RVL-CDIP + ½ rendered French; printed Arabic = rendered Arabic;
    handwritten Latin = RVL-CDIP `handwritten`; handwritten Arabic = ½ KHATT + ½ IFN/ENIT.
  - **Ruled paper:** many RVL-CDIP handwritten pages are on ruled paper, and the rules became
    "text lines". Rules and specks are now erased from the page (painted with the paper's gray),
    because otherwise "ruled paper" would be a clue to the handwritten Latin class only. Student
    notes are often on ruled or squared paper, so the right long-term fix is to *add* rules to
    every class as an augmentation.
  - Bug found and fixed on the way: Otsu's threshold on a 0/255 image is 0, so `gray < t` found
    no ink in IFN/ENIT; it is now `gray <= t`.
  - Python 3.14 uses forkserver for worker processes: scripts using the pool must be run as
    modules or files, not piped through stdin.
- **`rfvi/baseline.py`** (`python -m rfvi.baseline --patches NAME`, ~7 min): LBP (2 scales, 2×4
  grid, 224 dims) and HOG (1,980 dims) on binarized patches, linear SVM with C chosen on val.
  Reports accuracy, macro-F1, confusion, style accuracy within each script (and script within
  each style), accuracy per source, and a **source-identification check** (can the same features
  tell the two sources of one class apart?). Writes `results/baseline/NAME/`.
- **First baseline run (before the max-ink filter, kept in
  `results/baseline/first-run-before-max-ink/`):** LBP+HOG 83.3% accuracy, macro-F1 0.832.
  It exposed the shortcut the report predicted: printed Latin was 97.7% right on rendered lines
  but 63.9% on RVL-CDIP scans (mostly called handwritten Latin, the class that comes only from
  RVL-CDIP), and the features told RVL-CDIP from rendered lines 95% of the time (chance 50%).
- **Low-resolution scan simulation** (`--degrade P` in `rfvi.patches`): shrink a line's text to
  10–24 px and add noise, with the same probability for every source. Patch set `degraded` uses
  P = 0.5. Also added a maximum ink share per window (50%): the degraded patches showed solid
  black scan borders passing as handwriting. Both patch sets were rebuilt with it.
- **Report, section 4 (Méthodologie):** drafted the code pipeline, rendered text, patch
  construction, scan simulation and the baseline's protocol and diagnostics. The rubric line is
  kept as a `//` comment.
- **`README.md`** (pipeline commands, dataset paths) and **`requirements.txt`** (added numpy,
  pandas, pyarrow, scipy, scikit-learn, scikit-image, joblib; all installed in `.venv`).
- **Baseline results** (both patch sets rebuilt with the max-ink filter; `Baseline.ipynb`
  shows everything, `results/baseline/*/results.json` has the numbers):

  | Patches | LBP | HOG | LBP+HOG | source id. printed Latin | source id. hw Arabic |
  |---|---|---|---|---|---|
  | default | 75.7 | 73.0 | **83.5** | 95.7 | 85.0 |
  | degraded | 69.1 | 71.5 | 79.6 | 91.1 | 81.3 |

  - The scan simulation **barely reduces the shortcut**: resolution is not the main thing that
    separates RVL-CDIP from the other sources. Printed Latin from RVL-CDIP stays at ~62%.
  - **Cross-evaluation** (`python -m rfvi.cross_eval`): trained on degraded → 79.6 on degraded
    and 82.3 on default; trained on default → 76.0 on degraded and 83.5 on default. Degraded
    training is +3.6 on poor images for −1.2 on clean ones: kept for the next experiments.
  - **Errors** (see the notebook): many "handwritten Latin" RVL-CDIP patches are really printed
    text (letterheads, typed names) that the model rightly calls printed. Page-level label noise,
    so RVL-CDIP accuracy is a lower bound. Some patches are degraded past readability at 10 px
    text height: the simulation range should be checked against real phone photos.
- **Report, section 5 (Résultats) and section 6 (Analyse):** tables of the baseline, accuracy
  per source, source identification, cross-evaluation, and a first error analysis. Rubric lines
  kept as `//` comments.
- **`rfvi/ensembles.py`** (`python -m rfvi.ensembles --patches degraded`, ~5 min), results in
  `results/ensembles/degraded/results.json`, shown at the end of `Baseline.ipynb`, written into
  the report (methodology 4.4 and results 5.2):

  | Model (degraded patches) | Accuracy |
  |---|---|
  | linear SVM, LBP+HOG (reference) | 79.6 |
  | bagging, 15 linear SVMs (OOB 78.9) | 78.9 |
  | gradient boosting, LBP | 80.6 |
  | **gradient boosting, LBP+HOG** | **84.7** |
  | stacking (SVM-LBP, SVM-HOG, GB-LBP), out-of-fold, folds grouped by image | 83.6 |

  - Boosting's gain is real, not a stronger shortcut: it improves every source, most of all
    handwritten Arabic (KHATT 76.4 → 85.6, IFN/ENIT 81.6 → 89.2). RVL-CDIP printed Latin only
    goes 61.1 → 64.5 and stays the bottleneck.
  - Bagging does nothing (stable model); its OOB accuracy equals its test accuracy.
  - Grouped out-of-fold accuracy of each stacking base model matches its test accuracy within a
    point: no leakage between folds.
- **`rfvi/autoencoder.py`** (third course family, learned representations): convolutional
  autoencoder (3 strided convs → 128-d code) trained 30 epochs without labels on the degraded
  training patches, on the RTX 3050 (~2 min), then a **linear probe** (logistic regression on the
  frozen codes). PyTorch is not in this project's venv; I ran it with the parent venv, which has
  torch 2.15 + CUDA:
  `PYTHONPATH=. ~/projects/asura-mlkit/.venv/bin/python -m rfvi.autoencoder --patches degraded`
  - **Linear probe: 69.8%**, below the handcrafted features (79.6% for a linear SVM). The
    reconstructions are faithful, but the codes encode appearance (background, contrast, blur),
    which is what differs between *sources*: source identification on the codes is 94.6% in
    printed Latin. Written into the report (4.5 and 5.3) as the motivation for self-supervised
    learning with augmentations that include the degradations.
  - Added to `Baseline.ipynb` (now "handcrafted baseline, ensembles, autoencoder"), and `torch`
    to `requirements.txt` with a comment.
- **Data flaw found (not fixed):** ~4% of handwritten-Latin and 1–1.6% of printed-Latin RVL-CDIP
  patches are just a vertical black bar (scan page edge), and no other source has any: a small
  shortcut. Fix: reject windows whose ink is one narrow column. Not done tonight because it means
  regenerating patches and re-running every experiment (~35 min) and updating all numbers.
  Written into the report's error analysis.

- **Report, section 3 (État de l'art):** written (script identification as texture, LBP/HOG,
  document datasets and RVL-CDIP label noise, ensembles, autoencoders and self-supervised
  learning, shortcut learning). **`refs.bib`** created with 18 references, and the report's
  plain-text citations converted to `@keys`; `#bibliography("refs.bib")` at the end. Entries
  keep only fields I was sure of: check each against the publisher before submission (Larson
  et al. 2023 is flagged in the file).
- **Bar fix, as an opt-in flag** (`python -m rfvi.patches --reject-bars`): off by default so the
  results above stay reproducible with the current code. Started a `v2-*` run (patches with the
  flag + baselines) into separate folders; see its result at the end of this log if it finished
  before 04:00.

## Next steps (in order)

1. **Fix the page-edge bars** in `rfvi/patches.py`, then re-run the whole chain (commands in
   `README.md`; ~35 min) and update the numbers in the report and the notebook.
2. **Measure RVL-CDIP label noise:** label ~200 RVL-CDIP patches of each Latin class by hand (a
   tiny labeling notebook would do). This decides how much of the 61–65% on RVL printed Latin is
   label noise rather than model error.
3. **Pre-trained encoder + self-supervised learning** (the rest of the "learned representations"
   family): a pre-trained ResNet/ViT with a linear probe, then SimCLR or DINO on the patches with
   the degradations as augmentations. Needs torch/torchvision in this venv (or keep using the
   parent venv).
4. **More printed Arabic variety:** only 4 Arabic font families are installed; adding Amiri,
   Scheherazade New, Cairo, Tajawal… (all open fonts) would make the printed Arabic class less
   font-specific.
5. **Ruled paper as augmentation** for every class (student notes are on ruled/squared paper).
6. **Segmentation stage** (DocLayNet + composed pages): not started.
7. **Real Algerian test pages:** not started; nothing tonight was evaluated on real target data.

## Decisions left to you

- **Nothing is committed.** The project requires a regular commit history; review and commit
  (suggested split: manifests/render; patches/baseline; ensembles/autoencoder; report).
- Whether to install torch in this project's venv (large download) or keep using the parent's.
- The report's new sections (4 Méthodologie, 5 Résultats, 6 Analyse) are drafts in my words:
  check them against what your group wants to claim. The `// TODO` notes from earlier remain
  (verify the Larson et al. 8% figure; KHATT and IFN/ENIT registrations).

## v2 run (bar fix), finished 03:32

`--reject-bars` cuts page-edge bars from 3.9% to 0.3% of handwritten-Latin patches and from 1.2%
to 0% of printed-Latin RVL-CDIP patches. Baseline (LBP+HOG, linear SVM):

| Patch set | v1 accuracy | v2 accuracy | RVL printed Latin v1 → v2 | source id. printed Latin v1 → v2 |
|---|---|---|---|---|
| default | 83.5 | 83.8 | 63.2 → 64.1 | 95.7 → 95.7 |
| degraded | 79.6 | 79.6 | 61.1 → 61.5 | 91.1 → 91.3 |

The bars were not driving any result; noted in the report's error analysis. The report's tables
still show v1 (ensembles, cross-evaluation and autoencoder were run on v1 only). Next session:
make `--reject-bars` the default and re-run the whole chain once, so that every number comes
from the same patches (step 1 of "Next steps" is now just that).

# 2026-12-17: the approach, its data and its code

- `APPROACH.md` approved. RIMES and IAM downloaded; `ultralytics` installed and added to `pyproject.toml`.
- **Bug found in our first page cleaner** (`rfvi/patches.py`, left as it was so that old results can be reproduced): it erased
  dense small print, a median of 17% of the ink of printed pages. The 61–65% on RVL-CDIP printed Latin were measured on partly
  damaged text. New cleaner in `writing/pages.py`: 4% (details in `APPROACH.md`, section 4.1). To be said in the report.
- Built: line bank (11 sources), composed pages, DocLayNet pages without and with pasted handwriting.
- **The laptop froze** (memory full): 8 processes each loaded the line bank while DINOv2 was running. No file was damaged.
  Decision: **no training on this machine.** Processes now share the bank, and heavy steps refuse to start under 20 GB.
- All the code of the plan is written (list and state in `APPROACH.md`, section 10). **Nothing has been trained, and the code
  written after the crash has never been run**: run the smoke test of `notebooks/Train-Kaggle.ipynb` first.
- `data/writing/features/` (3.5 GB) holds features in an old format that the code no longer reads: it can be deleted.

Next: `python -m layout.data --workers 2`, `python -m bundle`, then Kaggle. For the group: the 50 real pages (section 12).
