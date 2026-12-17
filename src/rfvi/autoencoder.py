"""Learned representation: a convolutional autoencoder on text patches, evaluated by linear probing.

The autoencoder is trained on the training patches *without their labels* (reconstruction loss
only). Its 128-dimensional codes are then frozen, and a linear classifier (logistic regression)
is trained on them: the linear probe measures how much of the class information the
unsupervised representation captured. Same evaluation as rfvi.baseline: accuracy, per source,
and source identification.

Needs PyTorch, which is not in this project's venv yet; it runs with the parent venv:
    PYTHONPATH=. ~/projects/asura-mlkit/.venv/bin/python -m rfvi.autoencoder --patches degraded
Writes results/autoencoder/NAME/ (results.json, reconstructions.png).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
LATENT = 128


def load(split: str, name: str) -> dict:
    d = np.load(ROOT / "data" / "patches" / name / f"{split}.npz")
    return {k: d[k] for k in d.files}


def to_tensor(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(1.0 - X.astype(np.float32) / 255.0).unsqueeze(1)  # ink = 1


class AE(nn.Module):
    def __init__(self, latent: int = LATENT):
        super().__init__()
        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())

        self.encoder = nn.Sequential(down(1, 32), down(32, 64), down(64, 128),  # 48×96 -> 6×12
                                     nn.Flatten(), nn.Linear(128 * 6 * 12, latent))
        self.decoder_fc = nn.Linear(latent, 128 * 6 * 12)
        self.decoder = nn.Sequential(up(128, 64), up(64, 32),
                                     nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1))

    def forward(self, x):
        z = self.encoder(x)
        h = self.decoder_fc(z).view(-1, 128, 6, 12)
        return self.decoder(h), z


@torch.no_grad()
def encode(model: AE, X: torch.Tensor, device) -> np.ndarray:
    model.eval()
    return torch.cat([model.encoder(X[i:i + 1024].to(device)).cpu()
                      for i in range(0, len(X), 1024)]).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--patches", default="degraded")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    out_dir = ROOT / "results" / "autoencoder" / args.patches
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = {s: load(s, args.patches) for s in ["train", "val", "test"]}
    X = {s: to_tensor(d["X"]) for s, d in data.items()}
    classes = [str(c) for c in data["train"]["classes"]]

    model = AE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    t0 = time.time()
    g = torch.Generator().manual_seed(SEED)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X["train"]), generator=g)
        total = 0.0
        for i in range(0, len(perm), 256):
            xb = X["train"][perm[i:i + 256]].to(device)
            recon, _ = model(xb)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = np.mean([loss_fn(model(X["val"][i:i + 1024].to(device))[0],
                                   X["val"][i:i + 1024].to(device)).item()
                           for i in range(0, len(X["val"]), 1024)])
        history.append({"epoch": epoch + 1, "train_loss": total / len(perm), "val_loss": float(val)})
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            print(f"epoch {epoch + 1:>3}  train {total / len(perm):.4f}  val {val:.4f}", flush=True)
    train_seconds = round(time.time() - t0)

    Z = {s: encode(model, X[s], device) for s in X}
    y = {s: d["y"] for s, d in data.items()}

    # Linear probe: logistic regression on the frozen codes, C chosen on validation.
    val_scores = {}
    for C in [0.01, 0.1, 1.0, 10.0]:
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        val_scores[C] = accuracy_score(y["val"], probe.fit(Z["train"], y["train"]).predict(Z["val"]))
    C = max(val_scores, key=val_scores.get)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Z["train"], y["train"])
    pred = probe.predict(Z["test"])
    src = data["test"]["source"]
    results = {
        "patches": args.patches, "latent": LATENT, "epochs": args.epochs, "device": device,
        "train_seconds": train_seconds, "history": history,
        "probe_C": C, "val_accuracy_by_C": {str(k): v for k, v in val_scores.items()},
        "test_accuracy": float(accuracy_score(y["test"], pred)),
        "test_macro_f1": float(f1_score(y["test"], pred, average="macro")),
        "accuracy_by_source": {f"{classes[c]} / {s}": float((pred[m] == y["test"][m]).mean())
                               for c in range(len(classes)) for s in np.unique(src)
                               if (m := (y["test"] == c) & (src == s)).any()},
        "source_identification": {},
    }
    print(f"\nlinear probe on autoencoder codes: C={C}  test accuracy {results['test_accuracy']:.3f}"
          f"  macro-F1 {results['test_macro_f1']:.3f}")
    for k, v in results["accuracy_by_source"].items():
        print(f"  {k}: {v:.3f}")
    tr_src = data["train"]["source"]
    for c, cls in enumerate(classes):
        m = y["train"] == c
        if len(np.unique(tr_src[m])) < 2:
            continue
        probe_src = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        acc = cross_val_score(probe_src, Z["train"][m], tr_src[m], cv=5).mean()
        results["source_identification"][cls] = float(acc)
        print(f"  source identification inside {cls}: {acc:.3f}")

    # Reconstructions of a few test patches, for the report and the notebook.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(y["test"] == c), 3, replace=False) for c in range(4)])
    with torch.no_grad():
        rec = torch.sigmoid(model(X["test"][idx].to(device))[0]).cpu().numpy()[:, 0]
    fig, axes = plt.subplots(2, len(idx), figsize=(len(idx) * 1.3, 1.6))
    for j, i in enumerate(idx):
        axes[0, j].imshow(1 - X["test"][i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(1 - rec[j], cmap="gray", vmin=0, vmax=1)
        axes[0, j].axis("off"); axes[1, j].axis("off")
    plt.tight_layout()
    fig.savefig(out_dir / "reconstructions.png", dpi=120)

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=1)
    torch.save(model.state_dict(), out_dir / "autoencoder.pt")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
