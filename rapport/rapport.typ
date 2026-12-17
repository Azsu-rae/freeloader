
#set heading(numbering: "1. ")

*Abstract*

We propose a two-stage pipeline that structures scanned and photographed course documents. The first stage is a fast, lightweight model that splits each page into regions and labels each region by what it contains: printed or handwritten text, in Arabic or Latin script, a formula, a table, or a figure (chart, diagram or photo). The second stage sends each region to the pre-trained model suited to it (an OCR engine for its script and writing style, a table or formula reader, an image model) and assembles their outputs into one structured document. The first stage is our pattern recognition contribution and is evaluated in full. The second stage uses existing models; for it we evaluate only whether our routing does better than sending the whole page to a single model.

= Introduction et Problématic

== Context

The long-term goal is a platform where Algerian students share their class notes and course material. Most of that material will be scanned PDFs and phone photos: handwritten notes, printed slides, exercise sheets (TD), past exams and their solutions. To offer study features on top of it (search, summaries, revision sheets, questions about a course), the platform must first turn each page image into structured content: text that can be read and searched, with its tables, figures and formulas kept in place.

== Impetus (Problem Interest)

The direct approach is to send every page to one large vision-language model and ask it for structured text. At the scale of a platform this is slow and expensive, and these models are least reliable on the content this platform will hold: Arabic handwriting, phone photos, and pages that mix Arabic and French.

Smaller specialized models already exist for each kind of content: OCR engines for printed Arabic and French, handwriting recognizers, and models that read tables, formulas and figures. What is missing is a fast first step that says, for each part of a page, what it is, and therefore which model should read it. This step is a pattern recognition problem:

- its classes can be told apart from pixels alone: stroke regularity separates printed from handwritten text, the connected baseline and dots of Arabic separate it from Latin script, and ruling lines and grids separate tables from figures;
- it must run cheaply on every page, so that the expensive models are called only on the regions that need them.

== Goals & Difficulties

*Goal.* Given a page image, produce a map of its regions, each with one of the labels below, fast enough to run on every upload. The label decides where the region is sent.

#table(
  columns: (auto, auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([Group], [Region class], [Routed to]),
  table.cell(rowspan: 4)[Text], [printed Arabic], [Tesseract `ara`],
  [printed Latin (French, English)], [Tesseract `fra` / `eng`],
  [handwritten Latin], [TrOCR],
  [handwritten Arabic], [Arabic handwriting recognizer, or flagged],
  [Math], [formula], [formula-to-LaTeX OCR],
  table.cell(rowspan: 2)[Non-text], [table], [table-structure recognition, then OCR per cell],
  [figure (chart, graph, diagram, photo)], [kept as an image, captioned by an image model],
  [—], [background], [ignored],
)

French and English are not separate classes: both use the Latin script and look alike at the pixel level. The language is decided after OCR, from the text. Charts, diagrams and photos form one *figure* class: they are hard to tell apart reliably, and the pipeline handles them the same way. Splitting the class later (for example, to send charts to a chart-to-table model) would be a second classification step on figure crops only.

We evaluate three things:
+ *Region labeling* (main task): per-class precision, recall, F1 and IoU, mean IoU, and confusion matrices.
+ *Routing benefit*: character error rate (CER) of the routed pipeline, compared with a single OCR call on the whole page (Tesseract `ara+fra`) and with routing by the true labels (oracle).
+ *Cost*: time per page of the first stage, and of the full pipeline, compared with sending the whole page to one large model.

*Difficulties.* The task is not solved for this kind of material, for the following reasons:

- *No dataset has our labels.* Each public dataset covers one piece: KHATT and IFN/ENIT give handwritten Arabic lines and words, RVL-CDIP gives printed Latin pages without region annotations, and layout datasets annotate tables, figures and formulas on printed Latin pages. We build training pages by compositing these pieces onto page backgrounds, which gives region masks for free, and we keep a small set of real Algerian pages, annotated by hand, as the test set only. The gap between composed and real pages is the main risk to our results.
- *Shortcut learning.* If every example of a class comes from one dataset, a model can learn to recognize the dataset (its scanner, resolution, crop shape) instead of the class. Each class needs several sources, and resolution and contrast must be normalized.
- *Handwritten vs printed is not always clear-cut:* neat handwriting, handwriting-style fonts, handwritten annotations over printed slides, photocopies of handwritten notes.
- *Mixed script within a line:* Arabic sentences with Latin variable names, units and formulas are common in Algerian science courses.
- *Ambiguous boundaries between classes:* table vs aligned text, a table drawn as a figure, formula vs a text line with symbols.
- *Imbalance:* text covers most of a page, while figures, tables and formulas are rare. Pixel accuracy would hide errors on the rare classes, so we report scores per class.
- *Acquisition noise:* phone-camera lighting, shadows, perspective, blur, low resolution.
- *Speed constraint:* the first stage must stay small, which limits the capacity it can spend on hard cases.

*Why the course methods fit.* Labeling a region is a classification of its crop (or of the patches that cover it). This lets us apply every method of the module to the same problem: a handcrafted baseline (LBP, HOG and Gabor texture features, the classic descriptors for script and handwriting identification), learned representations (autoencoder, pre-trained and self-supervised encoders evaluated by linear probing), ensembles over these features, and a specialized segmentation module that produces the regions.

== Pipeline and demo

#table(
  columns: (auto, auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([Stage], [What it does], [Evaluated]),
  [1. Preprocessing], [grayscale, deskew, resolution normalization, perspective correction for photos], [no],
  [2. Region segmentation], [split the page into regions. Baseline: classical layout analysis (binarization, run-length smoothing, connected components). Learned: a lightweight segmentation network], [yes (IoU)],
  [3. Region labeling], [assign each region one class from the table above], [yes (main task)],
  [4. Routing], [send each region to the module for its class], [yes (CER vs single engine and oracle)],
  [5. Specialized modules], [pre-trained OCR, table, formula and image models, used as they are], [no],
  [6. Assembly], [order regions for reading (right to left for Arabic) and write the page as Markdown/JSON with text, tables, formulas and images in place], [no],
)

Time is measured per stage, for the cost comparison.

The demo is a small Gradio app. A user uploads a page and sees the detected regions drawn over it in a color per class, the structured output next to it, and the time spent in each stage.

= Datasets et préparation

// For your script-identification task, keep in mind that IFN/ENIT gives single words and KHATT gives text lines, while your own pages and RVL-CDIP are full pages. You'll need to either cut your pages into lines and words or assemble these into page-like samples. That mismatch is worth a sentence in the report.

We use four public datasets. Three of them contain only text: they are our sources for the four text classes, which combine two binary labels, *style* (printed or handwritten) and *script* (Arabic or Latin). The fourth, DocLayNet, supplies tables, figures and formulas in real page layouts. The final test set will be made of real Algerian course pages annotated by hand (@planned).

#table(
  columns: (auto, auto, auto, auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([Dataset], [Content], [Unit], [Text classes it supplies], [Size used]),
  [RVL-CDIP], [US corporate documents, 16 page classes], [page], [printed Latin; handwritten Latin (one class only)], [400,000 pages],
  [KHATT], [Arabic paragraphs written on forms], [line], [handwritten Arabic], [11,427 lines],
  [IFN/ENIT], [Tunisian town names written on forms], [word], [handwritten Arabic], [32,480 words],
  [DocLayNet], [born-digital PDF pages in 6 categories, 11 layout classes], [page with boxes], [printed Latin text; table, figure, formula], [80,413 pages],
)

The four text classes are not covered evenly:

#table(
  columns: (auto, auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([], [Latin], [Arabic]),
  [*Printed*], [RVL-CDIP (most classes)], [none: to be rendered synthetically],
  [*Handwritten*], [RVL-CDIP `handwritten` class (page-level labels)], [KHATT, IFN/ENIT],
)

*Style and script are confounded.* In these datasets every Arabic sample is handwritten and almost every Latin sample is printed. A model trained on them to separate printed from handwritten text could learn to separate Arabic from Latin instead, and still score well on a test set drawn from the same sources. We break the confound in three ways:
- *Printed Arabic:* we render Arabic text in several fonts, sizes and degradations. The text of each rendered line is known, which also gives ground truth for the OCR experiment.
- *Handwritten Latin:* the `handwritten` class of RVL-CDIP. It is a weak source (English, page-level labels, see @rvl-role), and a handwriting dataset such as IAM will be added if it proves insufficient.
- *Evaluation:* we report style accuracy separately within each script. A model that learned only the script would be exposed by its accuracy on printed Arabic and handwritten Latin.

*Different units.* RVL-CDIP gives pages, KHATT lines and IFN/ENIT words. We bring them to a common unit: images are rescaled so that the text height is the same in every source, then cut into fixed-size patches. These patches train the region classifiers (stage 3 of the pipeline). The same lines and words are pasted onto page backgrounds to compose training pages for segmentation (stage 2), whose region masks are then known.

*Removing the source signature.* Each source can be recognized by its acquisition: IFN/ENIT is 1-bit black and white, KHATT is grayscale JPEG with deskewed lines, RVL-CDIP is 72 dpi grayscale with fax and photocopy noise. Left as they are, these differences would let a model recognize the source instead of the class. The handcrafted baseline works on binarized patches. For the learned models, the same random degradations (binarization, blur, JPEG compression, noise, contrast changes) are applied to every source, so that none of them belongs to one class only.

*Splits.* Each dataset is split by document or by writer *before* patches are cut, so that patches from one page or one writer never fall in two splits. The splits are given below and fixed once. The real Algerian pages are a separate test set, never used for training or model selection.

Splits, cleaning and labels are all decided in one place, a script (`rfvi/manifests.py`) that writes one manifest per dataset; every later step reads these manifests rather than the raw data. After cleaning:

#table(
  columns: (auto, auto, auto, auto, auto),
  inset: 6pt,
  align: (left, left, right, right, right),
  table.header([Dataset], [Unit], [Train], [Validation], [Test]),
  [RVL-CDIP, labeled pages], [page], [159,869], [19,867], [20,047],
  [RVL-CDIP, unlabeled pages], [page], [159,967], [20,081], [19,921],
  [KHATT], [line], [8,040], [1,482], [1,905],
  [IFN/ENIT], [word], [19,724], [6,735], [6,021],
  [DocLayNet], [page], [68,938], [6,482], [4,993],
)

"Labeled" RVL-CDIP pages are those of the text-dense classes (printed) and of the `handwritten` class; the other classes serve only for self-supervised pretraining. A check in the script confirms that no document, form or writer falls in two splits.



== RVL-CDIP

=== Sources & Licences

RVL-CDIP @harley2015 holds 400,000 grayscale page images in 16 classes of 25,000 each: letter, form, email, handwritten, advertisement, scientific report, scientific publication, specification, file folder, news article, budget, invoice, presentation, questionnaire, resume and memo. It is a subset of the IIT-CDIP Test Collection @lewis2006, itself drawn from the Legacy Tobacco Document Library of the University of California, San Francisco: internal documents of US tobacco companies, made public through litigation. The readme gives no explicit license and asks that the paper be cited. The dataset is widely used for academic research, which is our use.

=== Role in the project <rvl-role>

We do not use its 16 document classes. RVL-CDIP supplies:
- *printed Latin text:* patches from text-dense classes (letter, memo, email, scientific report, scientific publication, news article, resume);
- *handwritten Latin text:* the `handwritten` class. Its labels are per page, and many of these pages also carry printed parts (letterheads, form fields), so a patch cut from a "handwritten" page is not necessarily handwritten. We label a subset of these patches by hand;
- *unlabeled pages* for the self-supervised pretraining of encoders.

=== train/validation/test Split

We keep the official split: 320,000 / 40,000 / 40,000 pages (80/10/10). The checks in the RVL-CDIP notebook found no path listed twice and no missing file (48.5 GB on disk). All images are 8-bit grayscale at 72 dpi; their height is always 1000 px and their width varies from 611 to 1473 px (median 762).

A page's file name is its Bates number. 217 numbers appear under two different document folders; 214 of these pairs are byte-identical, 78 pairs fall in two different splits, and 4 pairs carry different labels. Some numbers repeat more than twice: 467 files share these 217 names. Before cutting patches, we deduplicate by file hash and keep one copy of each page, in the earliest of its splits (train, then validation, then test), so that no page appears in two splits. The one group of identical files with conflicting labels is dropped. In all, 248 pages are removed.

Larson et al. @larson2023 estimated that about 8% of RVL-CDIP labels are wrong. // TODO: verify the figure and add the reference.
This concerns us only for the `handwritten` class, and is one more reason to check its patches by hand.

=== Domain-Shift

- *Content:* decades-old US corporate documents in English, in typewriter and early laser-printer fonts. Our material is French and Arabic, typeset with modern word processors, LaTeX and slide software, and full of mathematics.
- *Acquisition:* scans, faxes and photocopies, downsampled to 72 dpi with a height of 1000 px, so body text is small and strokes carry little detail. Our pages are mostly phone photos, in color and at high resolution, with uneven lighting, shadows and perspective.

Text-height normalization and shared degradations reduce this gap; the test on real Algerian pages measures what remains.

== KHATT


=== Sources & Licences

KHATT @mahmoud2014, from King Fahd University of Petroleum and Minerals (KFUPM), contains paragraphs handwritten on forms by about 1,000 writers, both a fixed text that every writer copies and free text, cut into text lines. It is free for research after accepting KFUPM's license terms. Our copy is a redistribution with deskewed line images in two splits. // TODO: confirm it matches the official release and register with KFUPM.

Our copy has 9,522 training lines from 691 forms and 1,905 validation lines from 147 forms, one form per writer. Each line comes with its transcription, written as Latin tokens for Arabic letters (67 distinct tokens; the median line has 63 tokens, about 13 words). Images are stored as RGB JPEGs but are grayscale in content, with a median size of about 2,100×130 px.

=== Role in the project

KHATT supplies *handwritten Arabic running text*, closer to course notes than isolated words. Its transcriptions also give ground truth for measuring OCR error on handwritten Arabic regions in the routing experiment.

The KHATT notebook fixes the quirks of our copy: the CSVs name the images `.tif` while the files are `.jpg`; about half the rows end with a stray `;` token, which is removed; 29 images have no transcription, which does not matter for style and script labels, so they are kept for classification and left out of the OCR experiment; two file names break the naming pattern and are flagged. A few images are up to 1,216 px tall and contain several lines; they are re-cut or removed.

=== train/validation/test Split

Our copy has no test split. No form appears in both given splits, so they are writer-independent. We use the given validation set as our test set, and split the given training set by form (writer) into training and validation (85/15, random seed 0). This gives 8,040 / 1,482 / 1,905 lines.

Para1 and Para4 are the same text for every writer, and about 19% of validation lines have an exact text twin in training. This does not affect style and script labels, which do not depend on the text. For the OCR experiment it would inflate scores, so we also report them on Para2 and Para3 alone.

=== Domain-Shift

KHATT lines were written carefully on forms, scanned cleanly and cut into deskewed single lines. Student notes are written fast, often on ruled or squared paper, mixed with Latin symbols and formulas, and photographed rather than scanned.

== IFN/ENIT

=== Sources & Licences

IFN/ENIT @pechwitz2002, from the Institut für Nachrichtentechnik (TU Braunschweig) and the École Nationale d'Ingénieurs de Tunis, contains 32,492 handwritten word images: the names of 937 Tunisian towns and villages, written by 411 writers and published as sets a–e (version 2.0). It is free for non-commercial research after registration. Our copy is a third-party mirror of sets a–e. Its 569 demo words are byte-identical to the official demo, and its label files match apart from one extra line. // TODO: register for the official release and check the mirror against it.

=== Role in the project

IFN/ENIT is a *second source of handwritten Arabic*, with different writers, forms, scanning and unit (words) from KHATT, so that the handwritten Arabic class is not defined by a single dataset. Short isolated words also resemble the short Arabic text found in course material: titles, figure labels, table cells.

The IFN/ENIT notebook cleans the data. The 12 words of form page `pf001` in set e are pixel copies of page `pe001` with different labels; the `pe001` labels were checked and are correct, so the 12 copies are dropped, leaving 32,480 words. The images are 1-bit and are converted to 8-bit grayscale. The character count in the label files is wrong for about 500 words, which does not matter here since we use style and script labels only. The median word image is 376×94 px.

=== train/validation/test Split

Following the usual protocol, we train on sets a–c, validate on set d and test on set e. Sets a–d share no writer, and no image is copied between sets. Set e has form-page identifiers instead of writer identifiers, so we cannot check whether its writers also appear in sets a–d.

=== Domain-Shift

- *Binary images:* the strongest source signature of the three datasets, handled by the shared degradations described above.
- *Isolated words* written in boxes on forms, with a lot of white space around them, unlike dense lines of notes.
- *Writers from Tunisia*, a neighbouring country, which likely makes their handwriting the closest of our sources to that of Algerian students.

== DocLayNet

=== Sources & Licences

DocLayNet @pfitzmann2022, from IBM Research, contains 80,863 pages taken from PDF documents in six categories: financial reports, scientific articles, laws and regulations, government tenders, manuals and patents. Each page is rendered as a 1025×1025 PNG and annotated by hand with bounding boxes in 11 classes: Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text and Title. It is released under the CDLA-Permissive-1.0 license, which allows research and commercial use. We use the core release (pages and COCO annotations, 30 GB compressed) and read it directly from its archive without extracting it.

=== Role in the project

DocLayNet is our source for the *table*, *figure* and *formula* classes and for realistic page layouts. Its eight text classes differ by their role on the page (title, list item, footnote, …), not by their pixels, so they all become printed Latin text. `Title` and `Section-header` are kept as a separate attribute, since the assembly stage needs them to rebuild a lesson's outline. `Picture` becomes our figure class.

The DocLayNet notebook checks the annotations. They are clean: every page is 1025×1025 and every box belongs to a page. Three properties matter for us:
- *Boxes only:* every segmentation polygon is the bounding rectangle itself, so our region masks are filled boxes, not pixel-exact shapes.
- *One annotation per page:* the paper describes pages annotated two or three times, but the core release keeps one annotation per page, so we cannot measure annotator agreement from it.
- *Annotation choices:* a photograph behind text (for example, on a report cover) is not annotated as a picture. A model trained on DocLayNet learns to treat it as background.

The classes are strongly imbalanced. In the training pages, background covers 53% of the pixels, text 32%, tables 7.9%, figures 6.5% and formulas 0.8%. The non-text classes are also tied to document categories: formulas appear on 44% of scientific-article pages and on at most 2% of the pages of any other category, tables are most common in financial reports (49% of pages), and figures in patents (60%).

=== train/validation/test Split

DocLayNet comes with an official split by document: no source document appears in two splits, which we verified. Comparing the checksums stored in the archive found 174 groups of byte-identical pages (624 pages). The 4 groups that span splits are blank pages carrying only a page number; the largest has 236 copies. We keep one copy of each group, in the earliest of its splits, which removes 450 pages and leaves 68,938 / 6,482 / 4,993. The mix of categories differs slightly between splits: manuals are 29% of validation pages but 21% of training and 16% of test pages, so validation and test scores can differ for that reason alone.

=== Domain-Shift

- *Born-digital pages:* rendered from PDF files, perfectly straight, clean and evenly lit. Our pages are mostly phone photos and scans.
- *Language and style:* English, printed text only. Our material mixes French and Arabic, and much of it is handwritten.
- *Scale:* at 1025 px per page, a line of text is only 12 to 16 px tall (the median height of section headers, page headers and footers). KHATT lines are about 130 px tall. Bringing all sources to a common text height means upsampling DocLayNet pages, or rendering them again at a higher resolution from the PDF files of the full release.
- *Category mix:* financial reports make up a third of the pages and have no counterpart in course material. Scientific articles, with their typeset formulas, figures and tables, are the closest category to printed course handouts.

== Planned sources <planned>

- *Rendered printed Arabic*: fills the printed Arabic gap.
- *Algerian course pages*: pages scanned and photographed by the group from their own notes and handouts, used with their authors' consent, annotated by hand as the final test set.

= État de l'art et justification

// Rubric: références pertinentes ; justification des descripteurs, représentations et méthodes choisies.

*Script and handwriting identification.* Telling scripts apart from images is a long-studied problem; the review by Ghosh et al. @ghosh2010 distinguishes global approaches, which treat a block of text as a texture, from local ones, which analyze connected components or characters. Busch et al. @busch2005 showed that texture features computed on normalized blocks of text identify the script without segmenting characters. Our patches follow this global view: text is cropped, rescaled to a common height, and described as a texture. The same view applies to printed versus handwritten text, whose strokes differ in regularity, direction and thickness.

*Handcrafted descriptors.* Local binary patterns @ojala2002 describe micro-texture by thresholding each pixel's neighborhood, and are robust to monotonic changes of gray level. Histograms of oriented gradients @dalal2005 describe the distribution of edge directions in local cells. The two are complementary for text: LBP captures stroke texture and curvature, HOG the dominant stroke directions (the horizontal baseline of Arabic, the vertical stems of Latin print). Patches are binarized with Otsu's method @otsu1979 first, so that differences in gray levels between sources do not reach the features.

*Document image datasets.* RVL-CDIP @harley2015, drawn from the IIT-CDIP collection @lewis2006, is the standard benchmark for document image classification, but its page-level labels are noisy @larson2023. DocLayNet @pfitzmann2022 provides human-annotated layout boxes on varied, born-digital documents. For Arabic handwriting, IFN/ENIT @pechwitz2002 (words) and KHATT @mahmoud2014 (text lines) are the reference databases.

*Ensembles.* Bagging @breiman1996 averages models trained on bootstrap samples and mainly reduces variance; its out-of-bag samples give an estimate of the error without a separate validation set. Gradient boosting @friedman2001 fits a sequence of weak models to the residual errors of the previous ones and mainly reduces bias. Stacking @wolpert1992 trains a meta-model on out-of-fold predictions of diverse base models.

*Learned representations.* Convolutional autoencoders @masci2011 learn features without labels by reconstructing their input. Self-supervised methods such as SimCLR @chen2020 and DINO @caron2021 learn instead to give the same representation to different augmented views of an image, which makes the representation invariant to the chosen augmentations. This property is what our setting needs: acquisition differences between sources should be made invisible to the representation.

*Shortcut learning.* Models trained on data where a spurious property correlates with the label tend to learn that property instead of the intended one @geirhos2020. Combining datasets that each supply one class creates exactly such correlations, which is why we measure source identification alongside accuracy.

= Méthodologie et implémentation

// Rubric: pipeline clairement décrit ; baseline ; au moins trois familles d'approches mobilisées et choix techniques explicités.

The code is a small Python package, `rfvi`, run as a sequence of commands. Each step reads only the outputs of the previous one, and every random choice uses a fixed seed (0).

#table(
  columns: (auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([Command], [Output]),
  [`python -m rfvi.manifests`], [one manifest per dataset: split, labels, cleaning (section 2)],
  [`python -m rfvi.render`], [rendered printed lines, Arabic and French],
  [`python -m rfvi.patches`], [fixed-size text patches for the four text classes],
  [`python -m rfvi.baseline`], [handcrafted features, linear SVM, evaluation],
)

== Rendered printed text

No dataset gives printed Arabic, so we render it. We render French lines with exactly the same procedure: if printed Arabic were the only rendered class, "clean rendered image" would become a clue to the Arabic script.

The text comes from the Arabic and French translations of open-source desktop software (gettext catalogs): real sentences written by people, with a technical vocabulary. Sentences that contain placeholders, code, or characters outside each script's alphabet are dropped, which leaves 14,366 Arabic and 68,468 French sentences. Each line is drawn with a random font (11 Arabic faces in four families: Noto Naskh, Noto Sans Arabic, Noto Kufi and DejaVu Sans; 12 Latin serif and sans-serif faces), a random size between 24 and 48 px, and random ink and paper gray levels. Arabic text is shaped (letters joined, right to left) by the Raqm layout engine. We render 12,000 lines per script, split 80/10/10 *by software package*, so that no sentence, and no package's vocabulary, appears in two splits.

== Text patches

The four text classes are built from the following sources:

#table(
  columns: (auto, auto),
  inset: 6pt,
  align: horizon,
  table.header([Class], [Sources (share of the patches)]),
  [printed Latin], [RVL-CDIP text-dense pages (½), rendered French (½)],
  [printed Arabic], [rendered Arabic],
  [handwritten Latin], [RVL-CDIP `handwritten` pages],
  [handwritten Arabic], [KHATT lines (½), IFN/ENIT words (½)],
)

Every source goes through the same steps:
+ *Lines.* RVL-CDIP pages are cut into text lines with a horizontal projection profile of the binarized page. Before that, ruling lines (long horizontal runs, after closing the gaps of dotted rules) and isolated specks are erased with the paper's gray level. Many handwritten pages are on ruled paper, and leaving the rules would make ruled paper a clue to the handwritten Latin class only. The other sources are already lines or words.
+ *Scale.* Each line is cropped to its ink and rescaled to a text height of 48 px.
+ *Windows.* 48×96 windows are cut with a stride of 48 px and kept if their ink covers between 6% and 50% of the window, judged with the whole line's threshold, and if they contain at least one connected stroke of 25 pixels or more. These rules reject blank windows, dust, and solid scan borders.

We draw 6,000 patches per class for training and 1,500 for validation and for test, from the manifests' splits, with a cap on patches per image (1 to 6 depending on the source) so that each class covers many documents and writers.

*Low-resolution scan simulation.* RVL-CDIP pages are 72 dpi scans with text about 10 to 15 px high; every other source is sharper. To keep resolution from identifying RVL-CDIP, a second patch set (`degraded`) applies the same random degradation to half of the lines of *every* source: the text is shrunk to a random height between 10 and 24 px, Gaussian noise is added, and the line is then rescaled to 48 px like all the others.

== Handcrafted baseline

Patches are binarized with Otsu's threshold before feature extraction, because IFN/ENIT images are 1-bit and gray levels alone would identify them.
- *LBP:* uniform local binary patterns at two scales, (P, R) = (8, 1) and (16, 2), with one histogram per cell of a 2×4 grid over the patch: 224 dimensions. LBP histograms describe the local texture of strokes, the classic descriptor for script and writer identification.
- *HOG:* 9 orientations, 8×8-pixel cells, 2×2-cell blocks: 1,980 dimensions. HOG describes the direction of strokes: the regular vertical and horizontal strokes of print against the slanted, curved strokes of handwriting, and the horizontal baseline of Arabic.

A linear SVM (features standardized) is trained on each feature set and on their concatenation; its regularization constant $C$ is chosen on the validation split among $10^(-4), ..., 10^(-1)$.

Besides accuracy, macro-F1 and the confusion matrix, we report two diagnostics:
- the accuracy on each label *within* the other: style accuracy on Arabic patches only and on Latin patches only, script accuracy on printed and on handwritten patches. A model that had learned only one label would be at chance on the other;
- *source identification*: inside a class that has two sources, a linear SVM on the same features tries to predict the source. If it succeeds well above chance, the sources differ in ways unrelated to the class, which any classifier can use as a shortcut.

== Ensembles on handcrafted features

On the same features and the `degraded` patches, we compare three ensemble methods with the single linear SVM (`python -m rfvi.ensembles`):
- *Bagging:* 15 linear SVMs (LBP + HOG), each trained on a random half of the training patches, combined by vote. The out-of-bag (OOB) accuracy is computed from the votes of the models that did not see each patch. Patches cut from the same image can fall on both sides of a bag, so the OOB estimate could be optimistic; we report it next to the test accuracy.
- *Boosting:* histogram-based gradient boosting of decision trees (up to 300 iterations, learning rate 0.1, early stopping on 10% of the training patches), on LBP alone and on LBP + HOG.
- *Stacking:* three base models with different features and biases (a linear SVM on LBP, a linear SVM on HOG, gradient boosting on LBP). Their decision scores on the training patches are computed *out of fold*: in 5 folds grouped by source image, so that patches from one image are never on both sides of a fold. A logistic regression learns to combine these scores; at test time the base models are retrained on the whole training set.

== Learned representation: convolutional autoencoder

A convolutional autoencoder is trained on the training patches *without their labels*. The encoder has three convolutions with stride 2 (32, 64 and 128 channels, batch normalization, ReLU), taking a 48×96 patch to 6×12 maps, then a linear layer to a 128-dimensional code. The decoder mirrors it with transposed convolutions. It is trained for 30 epochs to reconstruct its input (binary cross-entropy on ink intensity, Adam, learning rate $10^(-3)$, batches of 256), on a GPU (about 2 minutes).

The codes are then frozen and evaluated by *linear probing*: a logistic regression is trained on the codes of the training patches, with its constant chosen on the validation split. The probe measures how much of the class information an unsupervised representation captures, without letting a classifier learn new features.

= Expérimentation et résultats

// Rubric: protocole reproductible, paramètres et métriques adaptés, tableaux/figures lisibles, comparaison des méthodes.

== Handcrafted baseline on text patches

All numbers are on the test split: 1,500 patches per class, 6,000 in all; chance is 25%. The notebook `Baseline.ipynb` shows the patches, the figures and examples of errors.

#table(
  columns: (auto, auto, auto, auto, auto, auto, auto, auto),
  inset: 5pt,
  align: (left, left, right, right, right, right, right, right),
  table.header([Patches], [Features], [Accuracy], [Macro-F1], [Style \| Arabic], [Style \| Latin], [Script \| printed], [Script \| handwr.]),
  [default], [LBP], [75.7], [75.5], [89.8], [81.5], [91.2], [81.8],
  [default], [HOG], [73.0], [73.0], [83.4], [81.2], [93.6], [81.1],
  [default], [LBP + HOG], [*83.5*], [*83.5*], [95.1], [83.8], [96.6], [88.0],
  [degraded], [LBP], [69.1], [69.0], [83.8], [80.6], [87.8], [75.7],
  [degraded], [HOG], [71.5], [71.4], [82.0], [80.8], [93.2], [80.2],
  [degraded], [LBP + HOG], [79.6], [79.6], [90.2], [83.8], [95.5], [85.2],
)

"Style | Arabic" is the printed-vs-handwritten accuracy on Arabic patches only, and so on. LBP and HOG are complementary: their concatenation gains about 8 points over either alone. Script is easier to recognize in print (96.6%) than in handwriting (88.0%), and style is easier to recognize in Arabic (95.1%) than in Latin script (83.8%).

*Accuracy per source* (LBP + HOG, default patches) shows where the errors are:

#table(
  columns: (auto, auto, auto),
  inset: 5pt,
  align: (left, left, right),
  table.header([Class], [Source], [Accuracy]),
  [printed Latin], [rendered French], [98.0],
  [printed Latin], [RVL-CDIP], [63.2],
  [printed Arabic], [rendered Arabic], [93.0],
  [handwritten Latin], [RVL-CDIP], [72.9],
  [handwritten Arabic], [IFN/ENIT], [86.0],
  [handwritten Arabic], [KHATT], [89.3],
)

Printed Latin text is recognized almost perfectly when it is rendered, but only 63% of the time when it comes from RVL-CDIP scans, where it is mostly mistaken for handwritten Latin, the one class that comes *only* from RVL-CDIP.

*Source identification* confirms a shortcut: inside the printed Latin class, the same features tell RVL-CDIP patches from rendered ones 95.7% of the time, and inside the handwritten Arabic class, KHATT from IFN/ENIT 85.0% of the time (chance: 50%). Part of what the classifier learns is "this looks like an RVL-CDIP scan", which is a clue to the handwritten Latin class.

*Low-resolution scan simulation.* Applying the same simulated low-resolution scan to half of the lines of every source lowers source identification only slightly (91.1% and 81.3%). Resolution is therefore not the main difference between RVL-CDIP and the other sources. It is more likely the typewriter fonts, the photocopy and fax artifacts, and the label noise of RVL-CDIP pages (see @analysis). Since each patch set is tested on its own test set, we compare them by cross-evaluation:

#table(
  columns: (auto, auto, auto),
  inset: 6pt,
  align: (left, right, right),
  table.header([Trained on], [Tested on default], [Tested on degraded]),
  [default], [*83.5*], [76.0],
  [degraded], [82.3], [*79.6*],
)

Training on degraded patches gains 3.6 points on degraded test patches and costs 1.2 points on clean ones. Since our target pages are phone photos and scans of varying quality, we keep the degradation for the following experiments.

== Ensembles on handcrafted features

On the `degraded` patches, with the same LBP and HOG features:

#table(
  columns: (auto, auto, auto, auto),
  inset: 5pt,
  align: (left, right, right, right),
  table.header([Model], [Accuracy], [Macro-F1], [OOB accuracy]),
  [Linear SVM, LBP + HOG (reference)], [79.6], [79.6], [],
  [Bagging, 15 linear SVMs, LBP + HOG], [78.9], [78.9], [78.9],
  [Gradient boosting, LBP], [80.6], [80.5], [],
  [Gradient boosting, LBP + HOG], [*84.7*], [*84.7*], [],
  [Stacking: SVM-LBP, SVM-HOG, GB-LBP], [83.6], [83.6], [],
)

- *Bagging* does not help: the linear SVM is a stable, low-variance model, so averaging versions of it trained on different samples changes little. Its OOB accuracy equals its test accuracy (78.9%), so the patches that share an image did not make the OOB estimate optimistic.
- *Gradient boosting* gains 5.1 points over the linear SVM on the same features. Its gain is not a stronger use of the RVL-CDIP shortcut: it improves every source, most of all handwritten Arabic (KHATT from 76.4% to 85.6%, IFN/ENIT from 81.6% to 89.2%) and printed Arabic (from 88.5% to 93.9%). Printed Latin from RVL-CDIP gains only 3.4 points (61.1% to 64.5%) and remains the weakest source.
- *Stacking* (83.6%) beats each of its base models (69.2%, 71.8% and 80.0% out of fold) and the linear SVM on the concatenated features, but not gradient boosting on the concatenated features. The out-of-fold accuracy of each base model matches its test accuracy within one point, which confirms that grouping the folds by image prevents leakage between folds.

== Autoencoder representation

The linear probe on the autoencoder's codes reaches *69.8%* accuracy (macro-F1 69.7) on the `degraded` test patches, well below a linear model on the handcrafted features (79.6%). The reconstructions are faithful (see `results/autoencoder/degraded/reconstructions.png`), so the codes do describe the patches, but a reconstruction objective rewards encoding whatever makes up most of the pixels: background gray level, contrast, blur and stroke thickness. These are precisely the properties that differ between *sources* rather than between classes. Source identification on the codes confirms it: 94.6% inside the printed Latin class (rendered vs RVL-CDIP), the same as with the handcrafted features. The weakest sources are again those of RVL-CDIP: printed Latin 48.9%, handwritten Latin 54.0%.

This motivates the next representations: encoders pre-trained on large image collections, and self-supervised objectives (SimCLR, DINO) whose augmentations, chosen to include the degradations above, teach the encoder to *ignore* acquisition differences instead of encoding them.

= Analyse critique et rédaction <analysis>

// Rubric: analyse des erreurs, limites, conclusion, perspectives, bibliographie et qualité globale de rédaction/structuration.

== Errors of the handcrafted baseline (preliminary)

Looking at the misclassified test patches (`Baseline.ipynb`) shows two kinds of error that are not the classifier's fault:
- *Label noise in RVL-CDIP.* Its labels describe whole pages. Pages of the `handwritten` class carry printed parts (letterheads, form fields, typed names), and printed letters carry handwritten signatures and notes. Many patches labeled handwritten Latin are in fact printed text, which the model rightly calls printed. The accuracy measured on RVL-CDIP is therefore a lower bound; checking a sample of its patches by hand would measure the label noise.
- *Over-degraded patches.* At the smallest simulated text height (10 px), some patches are no longer readable, even by a person. The range of the simulation should be checked against real phone photos of course pages.

- *Page-edge bars.* About 4% of the handwritten Latin patches and 1 to 1.6% of the printed Latin patches from RVL-CDIP are only a vertical black bar, the edge of a scanned page; no other source has any. They pass the ink filters because the bar covers less than half of the window. This is a small shortcut in favor of the class that comes only from RVL-CDIP. The patch extractor now has an option to reject windows whose ink lies in a band 12 pixels wide or narrower (`--reject-bars`), which brings the share of bars down to 0.3% and 0%. Re-running the baseline with this option changes no result by more than about one point (LBP + HOG accuracy 79.6% in both cases on `degraded` patches, 83.8% instead of 83.5% on `default` ones; printed Latin from RVL-CDIP 61.5% instead of 61.1%, and 64.1% instead of 63.2%; source identification unchanged within 0.2 points): the bars were not driving the results.

The other errors are genuine confusions: isolated letters and digits, which carry little information about style or script, and short Arabic words from IFN/ENIT with few strokes.

#bibliography("refs.bib")
