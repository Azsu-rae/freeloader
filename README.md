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
| DocLayNet (core) | `~/datasets/DocLayNet/DocLayNet_core.zip`, read without extracting | `notebooks/datasets/DocLayNet.ipynb` |

Everything the code generates goes to `data/` (git-ignored, rebuilt by the commands below).

## Pipeline

```sh
pip install -r requirements.txt
export PYTHONPATH=src             # the rfvi package is in src/; run everything from this folder
python -m rfvi.manifests          # splits, labels, cleaning -> data/manifests/*.parquet   (~30 s)
python -m rfvi.render             # printed Arabic + French lines -> data/rendered/        (~1 min)
python -m rfvi.patches                               # text patches -> data/patches/default/   (~3 min)
python -m rfvi.patches --degrade 0.5 --name degraded # same, with simulated low-res scans
python -m rfvi.baseline --patches default            # LBP/HOG + linear SVM -> results/baseline/default/
python -m rfvi.baseline --patches degraded
python -m rfvi.cross_eval                            # train on one patch set, test on the other
python -m rfvi.ensembles --patches degraded          # bagging (OOB), boosting, stacking -> results/ensembles/
python src/detection/build_subset.py                 # DocLayNet subset for Kaggle -> data/doclaynet_subset/ (~3 min)
```

`notebooks/Baseline.ipynb` shows the results of the handcrafted baseline and the ensembles. All random choices use seed 0.
