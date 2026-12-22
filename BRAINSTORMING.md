# Brainstorming

How the project went from "classify course documents" to "label every region of a page": the ideas, the reasons, what went
wrong, and what we believed that turned out to be false.

It covers one working session with Claude, the night of 16–17 December 2026. What was decided afterwards is only
summarized in section 7. For the current plan, read `APPROACH.md`; for the detailed log, `WORKLOG.md`.

## 1. The starting point and its problems

**First idea:** classify course documents (TD, exam, solution, slides, notes), recognize the script, and offer image
search (CBIR), perhaps with OCR routing as a demo.

**The doubt that started everything:** "what exact classes would I have? Am I only going to do classification?"

| Problem found | Why it matters |
|---|---|
| No dataset contains "TD", "exam" or "solution" | Only 3 of the 16 RVL-CDIP classes came close: handwritten, presentation, scientific publication. |
| These classes do not *look* different | One word in the header ("Examen", "Corrigé") separates them. That is a text problem, not a visual one. |
| "Arabic / French / English / mixed" mixes two questions | French and English share one script. Telling them apart is language identification. |
| Script was tied to dataset | Arabic was always handwritten (KHATT, IFN/ENIT), Latin almost always printed (RVL-CDIP). A model could score close to 100% by recognizing the *dataset*. |

The last point became the main scientific thread of the project.

## 2. How the idea evolved

**Step 1: repair the classification.** Proposal: document type on RVL-CDIP's own 16 classes, script on small patches, and
OCR routing as a measured experiment.

**Step 2: drop CBIR.** The requirements ask for segmentation, detection, CBIR *or* document classification, so it was
optional, and nobody saw its interest. "Structuring lessons" was more useful, but counts as pattern recognition
only if it is framed as **layout analysis** (finding titles, tables, figures, formulas). This is how DocLayNet came in.

**Step 3: the new idea (the group's).** A fast first stage cuts the page into regions, names each one, and sends it to a
specialized pre-trained model. It brought the separate pieces together:

- the script and printed/handwritten question becomes *region labeling*;
- layout analysis becomes the same task, on the same page;
- OCR routing becomes the *purpose* instead of a side demo;
- speed and cost become something to measure, against sending everything to one big model.

**Step 4: fix the classes.**

| Class | Where the region goes |
|---|---|
| Printed Arabic, printed Latin | Tesseract (`ara`, `fra`, `eng`) |
| Handwritten Latin | TrOCR |
| Handwritten Arabic | no good ready-made reader known: open problem |
| Formula | formula-to-LaTeX model |
| Table | table-structure model |
| Figure | image captioning |
| Background | nothing |

- **French and English are merged**: the language is decided after OCR.
- **Charts, diagrams and photos are merged** into "figure": the hardest classes to separate, and all go to the same kind of
  model. They can be split later by a second classifier.
- **Formula was added** because science courses are full of them.

## 3. Ideas set aside

| Idea | Why not |
|---|---|
| Image search (CBIR) | Optional, little value for a student |
| TD / exam / solution as classes | No data, and not visible in the image |
| Arabic handwriting OCR of our own | A whole project in itself |
| Routing as the main contribution | Tesseract already accepts `ara+fra` in one call, and recent multilingual OCR needs no routing. The benefit has to be *shown*. |
| Extracting DocLayNet | 32 GB on a nearly full disk; pages are read straight from the zip |
| Using RVL-CDIP's 16 classes | Once the goal was regions, it became a source of printed and handwritten Latin text |

**How routing would be judged:** character error rate of (a) one `ara+fra` call on the whole page, (b) our predicted
routing, (c) routing with the true labels. If (c) does not beat (a), routing is pointless, however good our classifier is.
This experiment has not been run.

## 4. The reasoning behind the experiments

**Breaking the class/dataset link.** Three answers:

1. Render printed Arabic, since we had none, **and render French in the same way**, so that "looks rendered" does not mean
   "is Arabic".
2. Apply the same steps to every source: same text height, same patch size, same degradations.
3. **Measure the shortcut instead of hoping it is gone**: within a single class, can the same features tell which dataset a
   patch comes from? 50% is chance.

**Small patches of text (48×96).** Pages, lines and words are not comparable as they are. Text at one height, cut into equal
windows, is.

**Baseline before networks.** LBP and HOG with a linear SVM, as the requirements ask. Then one experiment per
course family: ensembles, then an autoencoder with a linear probe.

**Degraded patches.** Hypothesis: RVL-CDIP stands out because its scans have low resolution. So we simulated low
resolution everywhere, to see whether the shortcut would disappear.

## 5. What we measured

Accuracy on four classes (chance: 25%).

| Model | Patches | Accuracy |
|---|---|---|
| LBP + HOG, linear SVM | clean | 83.5% |
| LBP + HOG, linear SVM | degraded | 79.6% |
| Bagging, 15 linear SVMs | degraded | 78.9% (OOB 78.9%) |
| Gradient boosting, LBP + HOG | degraded | **84.7%** |
| Stacking, out-of-fold | degraded | 83.6% |
| Autoencoder + linear probe | degraded | 69.8% |

- **The shortcut is real.** In printed Latin, the features tell RVL-CDIP from rendered text 95.7% of the time. Printed Latin is
  98.0% right on rendered lines and only 63.2% on RVL-CDIP. The average hides this completely.
- **The resolution hypothesis was mostly wrong.** With degraded patches, the dataset is still recognized 91.1% of the time.
- **Degrading still helps robustness:** +3.6 points on poor images, −1.2 on clean ones.
- **Bagging brings nothing:** a linear SVM is too stable. It suits trees better, hence the random forest in the later plan.
- **The autoencoder failed in an instructive way.** Its reconstructions are faithful, but it encodes background, contrast and
  blur rather than writing. Rebuilding pixels is the wrong objective here.

## 6. Difficulties

### Data

| Difficulty | What we did |
|---|---|
| No dataset has our region labels | Compose training pages from pieces; annotate real pages by hand for the final test |
| RVL-CDIP "handwritten" pages also contain print | Counted as label noise. Its size has not been measured. |
| Copies of the same page across splits | 248 RVL-CDIP pages and 450 DocLayNet pages removed |
| KHATT copy without a test set | Its validation set became the test set; training forms split 85/15 |
| DocLayNet has boxes, no masks | Regions are filled rectangles |
| Text height from 12–16 px (DocLayNet) to about 130 px (KHATT) | Rescaling to one height |
| Formulas are 0.8% of DocLayNet's pixels | Scores reported per class |

### Bugs that the images revealed, not the scores

| Symptom | Cause | Fix |
|---|---|---|
| No patch at all from IFN/ENIT | Otsu's threshold is 0 on a 0/255 image, and we kept `gray < 0` | `<=` |
| Ruled paper cut out as "lines of text" | Rules are ink too | Erase the rules first |
| Black scan borders counted as handwriting | No upper limit on ink | Maximum 50% of ink per patch |
| Thin page-edge bars in 3.9% of handwritten Latin patches | Same family of problem | `--reject-bars`: down to 0.3%, scores almost unchanged |
| Empty squares and bits of code in rendered text | Missing glyphs, software strings | Filter characters and templates |

**Lesson:** look at a sheet of patches before every training run.

### Tools

- `unzip` took the DocLayNet archive for a "zip bomb" and stopped at 11,430 of 80,863 pages. It was a false alarm: no
  two files overlap. Reading from the zip in Python avoids the problem.
- Python 3.14 starts its worker processes differently: parallel scripts must be files or modules, not piped text.

## 7. What we got wrong, and what came next

**Corrections to what was said during the session:**

- *"RVL-CDIP printed Latin stays near 62% because of label noise and the shortcut."* Incomplete. Our page cleaner **erased
  a median of 17% of the ink on printed pages**. These scores were measured on partly damaged text. The cleaner has since been
  rewritten (`APPROACH.md`, section 4.1).
- *"Boosting improves every source."* Not quite: rendered Latin goes from 98.7% to 97.7%. The five other sources improve, by 3 to
  9 points. And a gain on the *same* datasets does not prove that the model avoids the shortcut: only a test on unseen
  datasets can.
- *"The autoencoder recognizes the dataset as easily as the handcrafted features."* True in printed Latin (94.6% against
  91.1%), false in handwritten Arabic (72.2% against 81.3%).
- Some DocLayNet counts were first typed by hand into the report, and were wrong. Numbers now come from the manifests.

**Decided after this session** (details in `APPROACH.md`):

- **Two problems instead of one.** Layout has good labels, so we train a small detector (YOLO11n). Writing type has no page
  with our labels, so we use frozen DINOv2 features and a very simple classifier, then make it lighter by distillation.
- **At least two independent groups of sources per class**, with RIMES, IAM and scanned Arabic books added. The main result
  becomes the **cross-source test**: learn on one group, test on the other.
- **No training on the laptop**, which froze when its memory filled up: Kaggle instead.

## 8. Still open

- The full training on Kaggle: so far, `results/smoke/` only shows that the steps run. **Its numbers are not results.**
- The 50 real course pages, to collect and annotate. Nothing has been measured on our real target yet.
- Does routing really beat a single OCR call? (section 3)
- How noisy are the RVL-CDIP labels? `labels/rvl_patches.csv` has only 12 labelled patches.
- Handwritten formulas: common in our notes, absent from our data.
- The instructor's approval of the topic, if not done: it changed a lot since the first version.
- Checks before submission: the RVL-CDIP label-error figure (about 8%, Larson et al.) was quoted from memory, and the
  bibliography and dataset licences need verifying.

## 9. The story in five sentences, for the defense

1. We wanted to classify course documents, but the classes were not visible in the images and no data had them.
2. We moved to a more useful question: what is each region of the page, and which tool should read it?
3. Our first good score, 83.5%, hid a shortcut: the model partly recognized the dataset, not the writing.
4. We measured that shortcut, and saw that neither degrading the images nor an autoencoder removed it.
5. So we redesigned the project around it: several sources per class, and a test on sources the model has never seen.
