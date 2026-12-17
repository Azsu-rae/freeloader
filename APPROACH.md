# Approach

Status (2026-12-17): **approved; the code is written; nothing is trained yet, so there is no result yet.** Training runs on
Kaggle, not on the 15 GB laptop, which froze while the data was being prepared. Section 10 says what each file does and
what has really been run; section 11 says how to launch everything.

References such as *C3 s22* point to the course: C1 = Introduction, C2 = Feature Extraction,
C3 = Similarity Measures, SSL = `self-supervised.pdf`, followed by the PDF page.

## 1. Summary

For every part of a scanned or photographed course page, we must say what it is, quickly, so that it can be sent to
the right reader. That is two different questions, so we answer them with two different kinds of method:

| | **A. Layout** | **B. Writing type** |
|---|---|---|
| Question | *Where* are the tables, figures and formulas? | *What kind* of writing is the rest: printed or handwritten, Arabic or Latin? |
| What gives the answer away | **shape and arrangement**, seen at page scale: grids, frames, isolated lines | **stroke texture**, seen at the scale of a few letters |
| Labels we have | exact boxes, about 69,000 training pages (DocLayNet) | no page with our labels; only one kind of writing per source, some labels noisy |
| So the method is | **supervised object detection**, trained end to end | **frozen self-supervised features + a very simple statistical classifier** |
| Baseline | connected blocks + structural measurements + random forest | LBP + HOG + SVM (done) |
| Main model | YOLO11n, 2.6 M parameters | DINOv2 features (not trained) + one Gaussian per class |
| Ensemble | random forest with OOB error (baseline) | stacking with out-of-fold predictions |
| Made light by | choosing the smallest detector | **distilling** DINOv2 into a 0.9 M-parameter network |

In one sentence: **train where we have good labels (A); do not train where we do not (B), then compress.**

## 2. What we already know

| Finding | Consequence |
|---|---|
| LBP+HOG + linear SVM: 79.6% on degraded patches; gradient boosting: 84.7% | A solid baseline. Boosting is the best handcrafted model. |
| Bagging linear SVMs: 78.9%, no gain | Bagging needs unstable models: we use it on *trees* instead. |
| Autoencoder + linear probe: 69.8% | Rebuilding pixels describes the scan, not the writing. Reconstruction is the wrong objective here. |
| The features tell RVL-CDIP from rendered text 91–96% of the time | **Each class is tied to its dataset.** This is our main scientific risk (section 5). |
| 48×96 patches show 2 to 4 letters; even a person cannot label many of them | Decide on larger areas, and evaluate on whole text lines. |
| First trial of DINOv2 + Mahalanobis distance, learned on 240 printed pages only: median page has 1.6% of its writing flagged on unseen printed pages, 92% on handwritten pages | The best lead for B, with no training. **Not an accuracy:** page borders, ruled lines and dirt are flagged too, the page labels are noisy, and Arabic was not tested. |
| In a very short detector test, a signature was labelled "figure" in DocLayNet itself | A will confuse handwriting with figures unless we act on it (section 3.3). |

Measured on our machine (RTX 3050 8 GB, 12-thread CPU), inference only:

| Model | Parameters | GPU, per page | CPU, per page |
|---|---|---|---|
| YOLO11n, 640 px / 1024 px | 2.6 M | 5 / 8 ms | 20 / 56 ms |
| YOLO11s, 640 px / 1024 px | 9.4 M | 6 / 16 ms | 52 / 175 ms |
| DINOv2-small, as in our heat maps | 22 M | 227 ms | **5.5 s** |
| MobileNetV3-small, one 896×672 image | 0.9 M | 3 ms | 10 ms |

The network alone is timed, except for DINOv2, where reading and preparing the page is included. DINOv2 is light to
*use* (nothing to train) but not light to *run*. Distillation (step B3) is there to fix that.

## 3. Problem A: layout

### 3.1 Baseline A0: structure, no deep learning

1. Binarize and smear the ink horizontally and vertically (RLSA), so that each paragraph, table or figure becomes one
   connected block. The amount of smearing is chosen on 200 training pages, then fixed.
2. Describe each block with 22 interpretable numbers: size and proportions, position, ink density, number and
   length of horizontal and vertical rules, number of rule crossings, regularity of the line spacing, spread of the
   component sizes, number of columns of white space.
3. Classify with a **random forest** (300 trees, 3,000 pages), reporting its out-of-bag error. A fifth class, "other", lets
   it drop blocks that match no region. OOB is computed by block: two blocks of one page can be on both sides, so it is a
   little optimistic, and the test pages decide.

*Why:* it is the structural representation of the course (C2 s9), it runs on a CPU, and its feature importances say
*what makes a table a table*. Bagging makes sense here because trees are unstable, unlike the SVMs we bagged before.

### 3.2 Main model A1: a nano detector

- **YOLO11n**, pre-trained on photos and fine-tuned (C2 s35–36) on four classes: `text`, `table`, `figure`, `formula`.
- 8,000 training pages: half drawn at random, half among pages that contain a table, a figure or a formula. 1,500
  validation pages. The test split is kept whole, apart from repeated pages (4,993 pages).
- DocLayNet stores every page as a square. Pages get their true proportions back, like the pages we will receive.
- 640 px first. Formulas are the smallest and rarest class (0.8% of the pixels): if they are the weak point, the only
  planned change is 1024 px, which is still 56 ms on a CPU.
- No mirroring (mirrored writing does not exist). Slight rotation, perspective and lighting changes imitate photos.

*Why a detector:* each region must be cut out and sent to a reader, so we need separate boxes, each with a confidence
that the fusion step can use. *Why the smallest:* four classes with distinct shapes do not need a large model, and the
DocLayNet authors themselves note that their detectors score close to one another.

Published reference, AP50-95 on DocLayNet: YOLOv5x6 (a far larger model, 1025 px, 11 classes) reaches 86.3 for tables,
77.1 for pictures, 66.2 for formulas; agreement between human annotators is 77–81, 69–71 and 83–85.

### 3.3 The one experiment that matters for A

DocLayNet has almost no handwriting, so the detector has never learned that handwriting is text. We train A1 twice:

- **without** and **with handwriting pasted** onto half of the training pages (margin notes, answers in blank areas),
  labelled `text`. Some text blocks are replaced, and one to three notes are added in blank places.

Everything else is identical (pages, seed, settings). We then count which share of the handwritten ink falls in a predicted
table, figure or formula, on composed pages and on our real pages. Writers of the test lines are never in training.

## 4. Problem B: writing type

### 4.1 Units and preparation

- **Same treatment for every source:** grayscale, flat background, ruled lines and page borders removed. Originally, a line
  is about 14 px high in printed RVL-CDIP pages, 23 px in its handwritten ones and 130 px in KHATT: scale alone would give
  the source away. So every source is reduced to its *ink*, and pasted at heights drawn from the same range (14 to 30 px on
  a page 1,000 px high), with the same loss of resolution. Real pages whose text is far outside this range are rescaled.
- **A new cleaner.** The one used for our first patches (`rfvi/patches.py`) erased dense small print: on 150 printed pages,
  a median of 17% of the ink was lost, and more than 20% on 39% of the pages. The new one (`writing/pages.py`) loses 4%,
  and more than 20% on 9% of the pages (handwritten pages: from 15% to 7%, partly real rules and borders). On composed pages, where the truth is known, it keeps 98.5% of the written ink
  (median) and leaves 0.06% of stray ink. **Our older scores on printed Latin (61–65%) were measured on partly damaged
  text**, which must be said in the report.
- **Cell:** a small area about two small text lines high, described by one vector. Only cells with ink are used.
- **Line:** the average decision of its cells. All methods of B, old and new, are compared **on the same test lines**.

### 4.2 The ladder: each step must earn its place

| Step | Method | Cost | Question it answers |
|---|---|---|---|
| **B0** | LBP + HOG, SVM and gradient boosting, re-scored on lines | CPU | How far do handcrafted descriptors go? |
| **B1** | **Frozen DINOv2 + PCA + one Gaussian per class** with a shared covariance | no gradient training | Are self-supervised features enough? |
| B1′ | Same features, logistic regression (linear probe) | seconds | Is the Gaussian assumption costing us anything? |
| **B2** | **Stacking** of B0 (boosting) and B1, out-of-fold, folds grouped by document | minutes | Do handcrafted features still add something? |
| **B3** | **Distillation** of DINOv2 into MobileNetV3-small | under an hour (estimate) | Can we keep the quality and drop the cost? |

**B1, the main model.** For each of the four classes we compute the mean of its vectors, plus one covariance shared by
all. (PCA keeps 32, 64, 128 or 256 components, chosen on validation lines *of the training sources*.) A cell goes to the class with the smallest **Mahalanobis distance** (C3 s22); this is exactly linear discriminant
analysis. It is our heat map, extended from one class to four, and it has three advantages:

- it is computed directly: no learning rate, no epochs, seconds to refit when a class or a source changes;
- correlated features are handled by the covariance, and PCA limits the curse of dimensionality (C1 s29, C2 s41);
- it gives **"none of these"** for free: a cell far from all four means is dirt, a drawing or a stamp.

**B3, the light version.** A large frozen *teacher* supervises a small *student*, without any label (SSL s70–71).
Our twist: **the student sees a degraded version of the page** (blur, low resolution, shadows, noise) **and must
predict what the teacher says about the clean one.** It therefore learns to ignore the acquisition differences that
defeated the autoencoder, which is the idea behind DINO's two views (SSL s74). The student predicts the PCA
components of the teacher rather than all 384 values, which also keeps the stored targets small. B1 is then refitted
on the student's features.

### 4.3 Cleaning the noisy labels

RVL-CDIP pages called "handwritten" also contain print. The one-class model of printed text (it never sees a handwriting
label) scores each line; we keep a line when it is further from "printed" than 95% of unseen printed lines. This kept 93% of
the training lines. We looked at a sample: most rejected lines are indeed printed, but a few printed or noisy lines remain.
Test lines are *not* cleaned, so that the score is not made easier. These lines are only an extra source: the cross-source
test does not use them.

## 5. Data: breaking the link between class and source

Every class gets at least two independent sources. The new ones are freely downloadable (checked).

| Class | Group 1 | Group 2 | Extra |
|---|---|---|---|
| Printed Latin | RVL-CDIP (checked pages) | DocLayNet text regions | rendered French |
| Printed Arabic | OpenITI scans, 933 pages (new) | freococo books, 3,032 pages (new) | rendered Arabic |
| Handwritten Latin | RIMES, French, 12,104 lines (**to download**, 0.25 GB) | IAM, English, 10,373 lines (**to download**, 0.27 GB) | RVL-CDIP, cleaned |
| Handwritten Arabic | KHATT lines | IFN/ENIT words | |

**The cross-source test.** Train on group 1 only and test on group 2 only, then swap. A model that learned the scanner
instead of the writing fails here, whatever its ordinary score. **This is the main result for B**; the ordinary score
comes second.

**Page composer.** KHATT, RIMES, IAM and IFN/ENIT are isolated lines or words, so we assemble them into pages, also
mixed with print, on blank, ruled and squared paper. Only the *ink* is pasted, and **printed lines are pasted in the
same way**, so that "pasted" never means "handwritten". This gives exact labels for mixed pages.

**Final test: real course pages.** 50 pages from at least 8 people, scanned and photographed, Arabic and French,
printed and handwritten: 10 to find bugs, **40 that nobody looks at before the end**. Two people annotate 10 of the
pages, which tells us how well humans agree. Nothing replaces this set: it is the only measure of the real problem.

Splits stay by document, writer or book, never by line, as in our manifests.

## 6. Putting A and B together

1. A proposes tables, figures and formulas.
2. B labels all the writing: cells are averaged over each piece of line (ink closer than about one line height).
3. Simple, readable rules decide:
   - a *figure* that B confidently sees as handwriting becomes handwriting (the signature problem);
   - a *table* stays a table, and notes whether its content is printed or handwritten;
   - a *formula* stays a formula;
   - all other ink takes B's label, or "unknown" if it is far from every class.
4. Neighbouring pieces with the same label, close to each other, are merged into blocks. Margin notes separate from
   the paragraph next to them because their label differs.

The five thresholds (confidence of each of the three regions, the handwriting rule, "unknown") are set on 150 composed
validation pages, never on the 40 final pages. 400 other composed pages give the score. These "mixed" pages are DocLayNet
pages where about 70% of the text blocks are replaced by lines of the four kinds, so the true label of each pixel is known.

We compare the chosen system with: the same without the handwriting rule; the other detector; DINOv2 instead of the student;
and a version **without any deep learning** (A0 + boosting), which shows what the networks really bring.

## 7. Evaluation

| What | Measure |
|---|---|
| A | AP50 and AP50-95 **per class**; share of handwriting called table, figure or formula |
| B | macro-F1 on lines: cross-source, then ordinary; confusion matrix; source-identification check |
| Whole system | per-class IoU (Jaccard, C3 s35) **on ink pixels**, so that empty paper does not inflate the score; share of the ink sent to the right reader |
| Cost | seconds per page on CPU and GPU, number of parameters |

Uncertainty: 95% intervals by resampling *pages*, because lines of one page are not independent. Figures: PCA of the
features colored by class **and by source**, confusion matrices, heat maps, and a page of typical errors.

**Targets, fixed in advance** (they are goals, not predictions):

| | Keep it if | Otherwise |
|---|---|---|
| A1 | beats A0 on the three non-text classes; AP50-95 of at least 75 table, 65 figure, 55 formula | go to 1024 px once, then report as is |
| Pasted handwriting | fewer handwriting errors, and at most 1 point lost on DocLayNet | keep the version without |
| B1 | at least 5 points of cross-source macro-F1 above B0 | keep boosting on handcrafted features: lighter still |
| B2 | at least 1 point above the best of its parts | drop it from the system, report the result |
| B3 | at most 2 points below B1, at least 20 times faster on CPU | use DINOv2 at lower zoom |

How the final pieces are chosen, without looking at the test of the whole system:

- *detector*: the version with pasted handwriting if, on **validation** pages, it makes fewer handwriting errors and loses at
  most 1 point; otherwise the version without;
- *writing type*: boosting if B1 does not beat it by 5 points; otherwise the student if it is within 2 points of B1 (the
  light version wins); otherwise stacking if it earns its point, or else B1.

The second choice reads the cross-source scores, so these scores are slightly optimistic for the method that wins. The 40
real pages are not used by any choice.

A negative result is reported like the others: the requirements prefer an average result well analyzed to a
suspicious one.

## 8. Does it meet the requirements?

| Requirement | Where |
|---|---|
| At least 3 families of approaches | **All 3 listed.** *Learned representations:* autoencoder (done), frozen DINOv2 with linear probe, distillation. *Ensembles:* random forest with OOB, gradient boosting (done), out-of-fold stacking. *Specialized module:* object detection. |
| Simple baseline first | A0 and B0 |
| Latent representations, extracted and analyzed | autoencoder and DINOv2 embeddings, PCA by class and by source |
| Compare supervised, self-supervised, ensembles | the ladder of section 4.2, on the same test lines |
| Real and difficult problem | rare classes, noise, similar classes, and more than classification (detection, segmentation) |
| Rigorous split, no leakage | manifests by document, writer and book; a final test set seen once |
| Clear licences | to be completed, see section 13 |
| Reproducible | fixed seeds, one command per step or one for all (section 11), results in `results/` |
| Error analysis and limits | sections 7 and 13; the worst pages are saved by `fusion.evaluate` |
| Repository with regular history | commit after every step of section 11 |
| Demonstration | a notebook: photo in, colored regions out, on a CPU |

## 9. What we considered and rejected

| Idea | Why not |
|---|---|
| One network for all 7 labels | No real page carries our labels, so it would learn from composed pages only and could learn the pasting. It would also hide which of the two problems fails. A good comparison if time remains. |
| "Not printed" as the final answer | One-class detection finds handwriting, dirt and drawings alike, and cannot tell Arabic from Latin. We keep it for cleaning and for "unknown". |
| Training SimCLR ourselves | It needs large batches (SSL s25), too large for 8 GB, and treats every other image as a negative: with four classes, about one negative in four is of the *same* class, the false-negative problem of SSL s20. |
| MAE | A reconstruction objective, like the autoencoder that failed here; the course notes that it is weaker in linear probing (SSL s52), which is how we use features. |
| Fine-tuning a ViT | Heavy, data-hungry (C2 s34), and the surest way to learn our dataset shortcuts. |
| Labelling every pixel with a U-Net | The right tool for writing *on top of* print (Jo et al. did it with synthetic pages). Our regions rarely need it, and it is heavier. Listed as a limitation. |
| A large vision-language model for everything | The expensive solution this project wants to avoid. |

## 10. The code

Everything is in `src/`. A = layout, B = writing type.

| File | What it does |
|---|---|
| `runtime.py` | protects the machine: number of processes, steps refused on a small computer |
| `writing/sizes.py`, `pages.py`, `bank.py`, `clean.py` | true page sizes; page cleaner; bank of text lines from 11 sources; removal of printed lines |
| `writing/compose.py` | composed pages with the label of every line |
| `writing/handcrafted.py` | LBP + HOG of each line (B0) |
| `writing/features.py` | DINOv2 or student features of each cell (B1, B3) |
| `writing/models.py`, `classify.py` | the models; the ladder B0, B1, B1′, B2 with the cross-source test |
| `writing/distill.py` | B3: DINOv2 into MobileNetV3-small |
| `writing/source_check.py` | can the features name the dataset? PCA figures |
| `layout/data.py` | DocLayNet pages without and with pasted handwriting; mixed pages |
| `layout/blocks.py` | A0: RLSA + random forest |
| `layout/train.py` | A1: YOLO11n, `clean` or `hand` |
| `layout/evaluate.py` | the same AP and handwriting-error measures for A0 and A1; keeps one detector |
| `fusion/system.py` | the whole first stage: page in, labelled regions out |
| `fusion/evaluate.py`, `real.py`, `speed.py` | thresholds and scores on mixed pages; our real pages; seconds per page |
| `report.py` | all results in `results/summary.md`, against the targets of section 7 |
| `pipeline.py`, `bundle.py` | run all steps in order; pack everything for Kaggle |

**What has really been run** (2026-12-17):

| Part | State |
|---|---|
| Line bank (11 sources), cleaning, 1,640 composed pages | done, samples looked at |
| DocLayNet pages (train, validation, test; with and without handwriting) | done, no damaged file |
| Mixed pages | about 130 of 150 validation pages; the 400 test pages are missing (the laptop froze) |
| LBP + HOG and DINOv2 features | an earlier version of the code ran; the storage was rewritten since, not rerun |
| **Everything else:** ladder, distillation, A0, A1, fusion, report, notebooks | **written, never run.** Only syntax and names were checked. Expect some bugs: this is what the smoke test is for |

## 11. How to run it

**Why not on the laptop.** It froze because several processes each held their own copy of the line bank (1.2 GB unpacked)
while DINOv2 was running. Now the bank is read from disk and shared, features are written page by page, the number of
processes follows the free memory, and the heavy steps **refuse to start with less than 20 GB of memory**.

**1. On the laptop, light.** Finish the mixed pages and pack. It reads DocLayNet from the 28 GB archive, which is why it is
done here; nothing is trained. Close the browser and other large programs first.

```sh
export PYTHONPATH=src
python -m layout.data --workers 2     # continues where it stopped: about 420 pages
python -m bundle                      # data/kaggle/rfvi.zip, about 1.5 GB
```

**2. On Kaggle.** Upload `rfvi.zip` as a **private** dataset, open `notebooks/Train-Kaggle.ipynb`, choose a GPU and turn the
internet on. The notebook first runs a **smoke test** (every step on a few pages), then the real run. Its steps, in order:

| # | Step of `pipeline.py` | Answers |
|---|---|---|
| 1 | `writing.compose`, `writing.handcrafted`, `writing.features` | – |
| 2 | `writing.classify` | B0, B1, B1′, B2 |
| 3 | `layout.blocks` | A0 |
| 4 | `layout.train clean`, `layout.train hand` | A1 (estimated at about 1 h each) |
| 5 | `layout.evaluate` | which detector is kept |
| 6 | `writing.distill`, then features and `classify` with `--encoder student` | B3 |
| 7 | `writing.source_check`, `fusion.evaluate`, `fusion.speed`, `report` | the whole system |

A step that fails stops the run, and the same command continues from there. Kaggle stops a session after some hours; results
and models are copied to the output folder after each step.

**3. Back on the laptop.** Unpack `rfvi_trained.zip` in the project folder. `notebooks/Demo.ipynb` and `fusion.real` only *use*
the models, one page at a time.

If a target on tables, figures or formulas is missed: `python -m layout.train hand --size 1024 --batch 12`, once. Compare its
predictions by adding `hand_1024` to `MODELS` in `layout/evaluate.py`.

If time runs short, cut in this order: B2, the 1024 px run, B3. **Never cut the real pages or the cross-source test.**

Roles for a group of 5 to 6: data and composer; problem A; problem B; real pages and annotation; fusion, evaluation and
demonstration; report. Everyone must be able to explain both problems.

## 12. The real pages (the group's part)

1. **Collect 50 pages from at least 8 people**: scans and phone photos, Arabic and French, printed and handwritten, with some
   tables, figures and formulas. Ask permission; hide names and grades. Start file names with `scan_` or `photo_`.
2. Put **10 pages** in `data/real/dev/images/` (to find bugs) and **40 pages** in `data/real/final/images/`. Choose at random,
   and no person should appear in both.
3. **Draw boxes** with any tool that exports the YOLO format, classes in this order: `0 printed_latin`, `1 printed_arabic`,
   `2 handwritten_latin`, `3 handwritten_arabic`, `4 table`, `5 figure`, `6 formula`. Save one `.txt` per page in `labels/`. Use a
   tool that works offline, or make sure the pages may be uploaded.
   - One box per block of the same kind; draw tightly, since ink outside every box is not scored.
   - A signature is handwriting. A handwritten formula on its own line is a formula. A note inside a table gets its own box.
   - Mixed line (Arabic with Latin symbols): the main script decides.
4. A **second person** annotates 10 of the final pages, without seeing the first boxes, in `data/real/final/labels_b/`.
5. `python -m fusion.real dev` as often as needed. `python -m fusion.real final` **once**, at the very end: it refuses to run twice.

Also useful: check the 300 printed pages in `notebooks/Check-Printed.ipynb`. Pages marked "yes" are left out when the line bank
is built again (`python -m writing.bank`, then `writing.clean`).

## 13. Risks and limits

- **Handwritten formulas are not covered.** DocLayNet formulas are printed, while science notes are full of
  handwritten ones. They will probably be called handwritten text. We measure it on the real pages and state it.
- **Composed pages are not real pages.** Scores on them will be optimistic; only the 40 final pages count.
- **Small final test set.** 40 pages give wide intervals, which we will show.
- **Mixed lines** (Arabic with Latin symbols) get a single label per cell or line.
- **Writing on top of print** is not separated.
- **Licences.** OpenITI has no licence file that we could find, and freococo is non-commercial and forbids modified
  copies. RIMES and IAM are marked MIT on Hugging Face, but the original databases may have their own terms. We cite
  all of them and redistribute none. The YOLO library is AGPL: fine for this project, to be reconsidered for a
  commercial platform.
- **The student sees unlabelled training pages of both groups.** No label and no test page is used, but its cross-source
  score is a little easier than that of a model that never met the other sources. DINOv2 (B1) does not have this problem.
- **RIMES and IAM give no writer name** in the copies we use. Neighbouring lines are grouped by six, and the published splits
  are kept; we cannot verify more.
- **The topic must be approved by the instructor** if that is not already done.

## Sources

- Pfitzmann et al., 2022, *DocLayNet*: <https://arxiv.org/abs/2206.01062>
- Jo et al., 2019, handwritten text segmentation trained on synthetic pages: <https://arxiv.org/abs/1906.05229>
- RIMES lines: <https://huggingface.co/datasets/Teklia/RIMES-2011-line>;
  IAM lines: <https://huggingface.co/datasets/Teklia/IAM-line>
- OpenITI: <https://github.com/OpenITI/arabic_print_data>;
  freococo: <https://huggingface.co/datasets/freococo/ocr_arabic_books>
- The course PDFs in `../cours/` and `RFVI_Project_RequirementsNDD.pdf`. The ensemble and detection chapters are not
  among these PDFs; for them we rely on the list of techniques in the requirements.
