# Region labeling for Algerian course documents (RFVI project)

Pattern recognition module project, M2 I2A, UMBB. A fast first stage labels each region of a
scanned or photographed course page (printed or handwritten text in Arabic or Latin script,
formula, table, figure) so that each region can be sent to the right specialized model. The
report is `rapport/rapport.typ` (compiled: `rapport/rapport.pdf`).

## Data

All datasets live in `~/datasets/` and are never modified:

| Dataset | Path | Notebook |
|---|---|---|
| RVL-CDIP | `~/datasets/RVL-CDIP-full/` | `notebooks/datasets/RVL-CDIP.ipynb` |
| KHATT | `~/datasets/khatt/` | `notebooks/datasets/KHATT.ipynb` |
| IFN/ENIT | `~/datasets/ifnenit/full-sets-a-e/` | `notebooks/datasets/IFN-ENIT.ipynb` |
| RIMES 2011 and IAM lines | `~/datasets/teklia-rimes-2011-line/`, `~/datasets/teklia-iam-line/` | – |
| Printed Arabic: OpenITI, freococo | `~/datasets/openiti-arabic-print/`, `~/datasets/freococo-arabic-books/` | – |
| DocLayNet (core) | `~/datasets/DocLayNet/DocLayNet_core.zip`, read without extracting | `notebooks/datasets/DocLayNet.ipynb` |

Everything the code generates goes to `data/` (git-ignored, rebuilt by the commands below).

## Pipeline

```sh
pip install -e .                  # dependencies are in pyproject.toml
export PYTHONPATH=src             # the rfvi package is in src/; run everything from this folder
python -m rfvi.manifests          # splits, labels, cleaning -> data/manifests/*.parquet   (~30 s)
python -m rfvi.render             # printed Arabic + French lines -> data/rendered/        (~1 min)
python -m rfvi.patches                               # text patches -> data/patches/default/   (~3 min)
python -m rfvi.patches --degrade 0.5 --name degraded # same, with simulated low-res scans
python -m rfvi.baseline --patches default            # LBP/HOG + linear SVM -> results/baseline/default/
python -m rfvi.baseline --patches degraded
python -m rfvi.cross_eval                            # train on one patch set, test on the other
python -m rfvi.ensembles --patches degraded          # bagging (OOB), boosting, stacking -> results/ensembles/
python -m novelty.pages                              # page lists for the "printed only" model; check them in notebooks/Check-Printed.ipynb
python src/detection/build_subset.py                 # DocLayNet subset for Kaggle -> data/doclaynet_subset/ (~3 min)
# heat maps of "unlike printed" (frozen DINOv2 + Mahalanobis), needs PyTorch -> data/novelty/heatmaps/ (~2 min)
~/projects/asura-mlkit/.venv/bin/python -m novelty.heatmap
```

### The two problems (layout, writing type) and the whole system

The method, the state of each part and the instructions are in **`APPROACH.md`**. Training runs on Kaggle
(`notebooks/Train-Kaggle.ipynb`): the heavy steps refuse to start on a machine with less than 20 GB of memory.

```sh
python -m writing.sizes && python -m writing.bank && python -m writing.clean   # line bank (done)
python -m layout.data --workers 2    # DocLayNet pages, continues if interrupted
python -m bundle                     # data/kaggle/rfvi.zip, to upload as a PRIVATE Kaggle dataset
python -m pipeline --list            # the steps run on Kaggle
python -m pipeline --smoke           # every step on a few pages (on Kaggle)
python -m fusion.real dev            # our own course pages, with the trained models
```

`notebooks/Demo.ipynb`: a photo in, labelled regions out, with the trained models.

`notebooks/Baseline.ipynb` shows the results of the handcrafted baseline and the ensembles. All random choices use seed 0.
