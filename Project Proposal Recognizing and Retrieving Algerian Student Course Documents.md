# Project Proposal: Recognizing and Retrieving Algerian Student Course Documents

Pattern Recognition — M2 I2A, UMBB · Dec 5, 2026 · @Ilyas

## Summary

We propose a pattern recognition pipeline that recognizes and retrieves scanned course documents shared by Algerian university students. Given a page image, the system predicts its **document type** and its **script** (Arabic, French, English, mixed), and retrieves the most similar pages already in the collection. The pipeline covers every stage of the module: a handcrafted-descriptor baseline, learned and self-supervised representations, ensembles, and a specialized module (document classification + content-based image retrieval). We ask the instructor to approve this topic.

**Group:** *to be completed (5–6 members).*

## Context and motivation

The long-term goal is a platform where Algerian students post their class notes and course material. Most of that material will be scanned PDFs and phone photos: handwritten notes, printed slides, exercise sheets (TD), past exams and their solutions.

Before such a platform can "read" a page, it must know **what kind of page it is** and **what it resembles**. The type decides how a page is indexed and shown. The script decides which OCR model can read it. Similarity makes it possible to remove duplicates and recommend related material. These are pattern recognition problems, and they are the scope of this project. Text recognition (OCR) is used only as a downstream demo component, not as the evaluated core.

## Problem statement and difficulty

The task is to map a scanned page image to a document type and a script, and to rank collection pages by visual similarity to it. It is not a solved toy problem, for six reasons:

- **Acquisition noise:** scanner artifacts, phone-camera lighting, shadows, skew, blur, low resolution.
- **Visually similar classes:** a TD sheet, an exam and a solution sheet share layout and typography.
- **Imbalanced classes:** handwritten notes will far outnumber exams on a real platform.
- **Mixed scripts:** pages that combine Arabic and French, or French text with mathematical notation.
- **High intra-class variation:** every student's handwriting and every teacher's slide template differ.
- **Domain shift:** public document datasets do not look like Algerian course material, so models trained on them may not transfer.

The methods of the course fit this problem. Texture and gradient descriptors capture layout and stroke structure. Learned embeddings capture higher-level visual semantics. Self-supervised learning exploits the many unlabeled pages a real platform collects. Ensembles help with imbalance and heterogeneous features.

## Tasks

**Task A: document classification (main task).** Two labels per page:

| Label | Classes |
| --- | --- |
| Document type | handwritten notes, printed slides, typed exercise sheet (TD), exam, solution, figure/table-heavy page |
| Script | Arabic, French, English, mixed |

Script identification is a classic pattern recognition problem and matters in Algeria, where course material switches between Arabic and French. It decides which OCR model a page is routed to.

**Task B: content-based image retrieval (CBIR).** Given a query page, return the k most similar pages in the collection: duplicate uploads, the same course from another student, related material. Retrieval compares several representations and similarity measures (cosine, Euclidean, Hamming on binary codes).

**Demo component: OCR routing.** After classification, printed pages are sent to an OCR engine for their script (Tesseract `ara` / `fra`, or TrOCR). Handwritten pages are flagged. The extracted text makes the collection searchable. This part is shown in the demo but not evaluated as a contribution.

## Dataset

We combine a large public dataset, for scale, with our own collection of Algerian course material, for realism. Figures below are approximate and will be checked against each dataset's official page.

| Source | Content | Role in the project | License |
| --- | --- | --- | --- |
| RVL-CDIP | \~400,000 grayscale scanned document images, 16 classes (letter, form, scientific publication, presentation, handwritten, …) | Pretraining, baseline comparison, large-scale experiments on a subset of a few thousand images per class | Research use; to confirm |
| KHATT or IFN/ENIT | Arabic handwriting images | Arabic examples for script identification | Research use after registration; to confirm |
| Own collection: "Algerian course pages" | Pages scanned or photographed by group members from their own notes and handouts, labeled by type and script | Target domain: fine-tuning and the final test set | Our own material, used with the authors' consent |

**Size target for the own collection:** at least a few hundred pages per class, as the project brief requires. With 5–6 members each contributing their own material, this is feasible for the main type classes. Rare classes (exams, solutions) may stay smaller and will be reported as such.

**Split protocol:**

- Train / validation / test fixed once, with a recorded random seed, before any experiment.
- Split **by source document and by contributing student**, never by page. Pages of the same course or the same handwriting must not appear on both sides of the split.
- Stratified by class, so rare classes are present in every split.
- The own-collection test set is never used for model selection.

## Methodology

The project uses all three families of approaches required by the brief, on top of a classical baseline. Each stage is compared against the previous one on the same split.

| Stage | Methods | Family required by the brief | Course chapter |
| --- | --- | --- | --- |
| 1. Baseline | HOG, LBP, Gabor / Fourier texture energy, horizontal and vertical projection profiles → SVM and k-NN | Baseline (classical descriptors) | C2: handcrafted descriptors |
| 2. Learned representations | Convolutional autoencoder on page images; pretrained ResNet / ViT and a document backbone (DiT) as frozen feature extractors; SimCLR or DINO on unlabeled pages; all evaluated by linear probing, then fine-tuning | Learned representations and latent spaces | C2: deep features, transfer learning; C3: latent space vs. embedding |
| 3. Ensembles | Bagging with out-of-bag error; gradient boosting / XGBoost on descriptors + embeddings; stacking of the stage 1–2 models with out-of-fold predictions | Advanced ensemble methods | Ensembles chapter |
| 4. Specialized modules | Document classification (type + script); CBIR over the best embeddings | Specialized modules | C3: distance and similarity measures |

**Design choices to justify in the report:**

- **Why self-supervision:** a real platform collects many unlabeled pages and few labeled ones, which is exactly the setting SSL is designed for.
- **Why several similarity measures:** C3 shows that the right distance depends on the representation (cosine for normalized embeddings, Euclidean for autoencoder latents, Hamming for binary codes); we test this on retrieval.
- **Why ensembles:** descriptors and embeddings fail on different pages; stacking can combine them, and boosting can be weighted against class imbalance.
- **Augmentations:** rotation of a few degrees, blur, JPEG compression, brightness and contrast changes, to imitate phone scans. No horizontal flips, since they corrupt text direction.

**Compute:** a single RTX 3050 laptop GPU. We use pretrained backbones, a small autoencoder and \~224 px inputs, and do not train large models from scratch.

## Evaluation protocol

Every model is reported on the same fixed test split, with the seed and hyperparameters logged.

| Task | Primary metric | Secondary metrics and outputs |
| --- | --- | --- |
| Document type | Macro-F1 (robust to imbalance) | Accuracy, per-class precision / recall, confusion matrix |
| Script | Macro-F1 | Confusion matrix, focus on mixed Arabic/French pages |
| Retrieval (CBIR) | mAP@k | Recall@k, precision-recall curve, example query results |
| Ensembles | Macro-F1 vs. best single model | Out-of-bag error vs. test error for bagging |

**Analysis we will include:**

- PCA and t-SNE projections of each representation (handcrafted, autoencoder, pretrained, SSL), colored by class.
- A gallery of misclassified pages with a short explanation of each failure type.
- **Domain-shift experiment:** train on the public data only, test on our own collection, then fine-tune on our collection and test again. The gap measures how far public datasets are from real Algerian course material.
- An honest account of limits: small rare classes, label noise, and bias toward the members' own universities and handwriting.

## Organization, timeline and deliverables

We target the December 17 defense slot. December 10 leaves too little time for the evaluation the brief asks for.

| Role | Responsibility | Member |
| --- | --- | --- |
| Data | Collection and scanning, labeling, split, dataset card | *TBD* |
| Baseline and ensembles | Handcrafted descriptors, SVM / k-NN, bagging, boosting, stacking | *TBD* |
| Representations | Autoencoder, pretrained backbones, SSL, linear probing | *TBD* |
| Evaluation and retrieval | Metrics, CBIR, visualizations, error analysis | *TBD* |
| Interface and report | Demo app, README, report assembly, slides | *TBD* |

Every member works across the whole pipeline and can explain each stage at the defense.

**Plan:**

1. **Dec 5–6:** topic approval, Git repository, class definitions, start of scanning, public data downloaded.
2. **Dec 7–8:** fixed split; handcrafted baseline with SVM / k-NN (safety net).
3. **Dec 9–11:** pretrained embeddings with linear probing; convolutional autoencoder; SSL run on unlabeled pages.
4. **Dec 12–13:** ensembles and stacking; CBIR on the best embeddings.
5. **Dec 14–15:** domain-shift experiment, error analysis, demo app.
6. **Dec 16:** report (15–20 pages) and slides finalized.
7. **Dec 17:** 15-minute defense with a live demo.

**Deliverables:** a Git repository with organized code, a README, requirements.txt and a regular commit history; a 15–20 page technical report (context, state of the art, methodology, results, analysis, limitations, bibliography); the defense with a working demo.

## Pipeline and demo

&#91;embedded content: end-to-end pipeline · 8 stages, 3 evaluated\]

The demo is a small Gradio app. A user uploads a page and gets its predicted type and script, the most similar pages in the collection, and, for printed pages, the OCR text.

## Risks and limitations

| Risk | Fallback |
| --- | --- |
| Own collection too small for some classes | Merge rare classes (exam + solution), rely on the public data for those, and report class sizes openly |
| Mixed-script pages are ambiguous to label | Keep "mixed" as an explicit class and write a labeling guide before annotating |
| SSL training too slow on one RTX 3050 | Smaller backbone (ResNet-18), lower resolution, or a pretrained SSL checkpoint (DINO) evaluated by linear probing |
| Leakage between pages of the same document | Split by document and contributor, checked by a script before training |
| OCR quality poor on handwriting | OCR stays a demo component; handwritten pages are flagged, not transcribed |

The main limit is scope: the own collection reflects the members' universities, courses and handwriting, so results may not hold for all Algerian students.

## References

Cited from memory; titles, years and licenses will be checked before the report.

- Harley, Ufkes, Derpanis (2015). Evaluation of deep convolutional nets for document image classification and retrieval. *(RVL-CDIP)*
- Mahmoud et al. (2014). KHATT: an open Arabic offline handwritten text database.
- Pechwitz et al. (2002). IFN/ENIT database of handwritten Arabic words.
- Dalal, Triggs (2005). Histograms of oriented gradients for human detection.
- Ojala, Pietikäinen, Mäenpää (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.
- He et al. (2016). Deep residual learning for image recognition.
- Dosovitskiy et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale.
- Li et al. (2022). DiT: self-supervised pre-training for document image transformer.
- Chen et al. (2020). A simple framework for contrastive learning of visual representations. *(SimCLR)*
- Caron et al. (2021). Emerging properties in self-supervised vision transformers. *(DINO)*
- Chen, Guestrin (2016). XGBoost: a scalable tree boosting system.
- Smith (2007). An overview of the Tesseract OCR engine.
- Li et al. (2021). TrOCR: transformer-based optical character recognition with pre-trained models.
- Touazi, F. Pattern Recognition course, chapters C1–C3, UMBB.
