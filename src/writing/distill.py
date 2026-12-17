"""B3: distill frozen DINOv2 into a MobileNetV3-small. No label is used.

  teacher  sees the clean page; its answer is reduced to its first PCA components, standardized
  student  sees the same page after a bad acquisition (blur, low resolution, shadow, noise, JPEG) and the usual
           cleaning, and must give the same answer, cell by cell

So the student learns to ignore the acquisition. It sees the TRAINING pages of both groups, without labels.

Run:  python -m writing.distill     (after writing.compose; writes data/writing/student.pt; continues if interrupted)
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from novelty.heatmap import CELL
from runtime import SMOKE, heavy, workers
from writing import DATA, RESULTS, SEED
from writing.compose import PAGES, SETS
from writing.features import to_grid, white_page
from writing.pages import clean_page

WEIGHTS = DATA / "student.pt"
TARGETS = DATA / "targets"
DIMS = 96  # PCA components the student learns
STEP = 16  # the student describes one cell per 16 x 16 pixels
CROP, CROPS, BATCH = 40, 4, 8  # cells per side of a crop, crops per page, pages per batch
EPOCHS = 1 if SMOKE else 40
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Net(nn.Module):
    """MobileNetV3-small, its 1/16 and 1/32 maps merged, one vector of DIMS values per cell."""

    def __init__(self, dims: int = DIMS, pretrained: bool = True) -> None:
        super().__init__()
        layers = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.fine, self.coarse = layers[:9], layers[9:12]  # 48 channels at 1/16, 96 channels at 1/32
        self.a, self.b = nn.Conv2d(48, 128, 1), nn.Conv2d(96, 128, 1)
        self.head = nn.Sequential(nn.BatchNorm2d(128), nn.Hardswish(), nn.Conv2d(128, 128, 3, padding=1, groups=128),
                                  nn.BatchNorm2d(128), nn.Hardswish(), nn.Conv2d(128, dims, 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        """gray: B x 1 x 16R x 16C, values 0-255 -> B x DIMS x R x C"""
        x = (gray.float().div(255).expand(-1, 3, -1, -1) - self.mean) / self.std
        fine = self.fine(x)
        coarse = F.interpolate(self.b(self.coarse(fine)), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.a(fine) + coarse)


def student_view(page: np.ndarray) -> np.ndarray:
    """From the teacher's input (14 px per cell) to the student's (16 px per cell)."""
    rows, cols = page.shape[0] // CELL, page.shape[1] // CELL
    return cv2.resize(page, (cols * STEP, rows * STEP), interpolation=cv2.INTER_LINEAR)


class Student:
    """Same interface as novelty.heatmap.Encoder."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.net = Net(saved["scale"].numel(), pretrained=False)
        self.net.load_state_dict(saved["net"])
        self.net.to(self.device).eval()
        self.scale = saved["scale"].to(self.device).view(1, -1, 1, 1)  # back to the units of the PCA

    @torch.inference_mode()
    def cells(self, page: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(student_view(page))[None, None].to(self.device)
        return (self.net(x) * self.scale)[0].permute(1, 2, 0).float().cpu().numpy()


# ---- the two views

def degrade(page: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A worse acquisition of the same page. Nothing moves: cells must stay aligned with the teacher's."""
    h, w = page.shape
    a = page.astype(np.float32)
    if rng.random() < 0.5:
        s = rng.uniform(0.55, 0.9)
        a = cv2.resize(cv2.resize(a, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), (w, h),
                       interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.4, 1.4))
    a = 255 - (255 - a) * rng.uniform(0.4, 1.0)  # pale ink
    if rng.random() < 0.6:  # shadow: a soft edge in a random direction
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = rng.uniform(0, 2 * np.pi)
        d = (xx / w - rng.uniform(0.2, 0.8)) * np.cos(t) + (yy / h - rng.uniform(0.2, 0.8)) * np.sin(t)
        a *= 1 - rng.uniform(0.1, 0.5) / (1 + np.exp(-np.clip(d / rng.uniform(0.02, 0.3), -30, 30)))
    a = np.clip(a + rng.normal(0, rng.uniform(0, 10), a.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, code = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 85))])
        a = cv2.imdecode(code, 0)
    return a


def names(split: str) -> list[str]:
    return [f"{s}_{split}/{i:04d}" for s, n in SETS.items() for i in range(n[split])]


def make_targets() -> np.ndarray:
    """Teacher's answers for the inked cells of every page. Returns the standard deviation of each component."""
    from novelty.heatmap import Encoder
    TARGETS.mkdir(parents=True, exist_ok=True)
    basis = TARGETS / "pca.npz"
    teacher = None

    def answer(name: str):
        nonlocal teacher
        teacher = teacher or Encoder()
        ink = clean_page(cv2.imread(str(PAGES / f"{name}.png"), 0))
        out = teacher.cells(white_page(ink))
        return out, to_grid(ink > 0.4, *out.shape[:2]) > 0.01

    if not basis.exists():
        rng, some = np.random.default_rng(SEED), []
        train = names("train")
        for i in rng.permutation(len(train))[:200]:
            out, has = answer(train[i])
            v = out[has]
            some.append(v[rng.permutation(len(v))[:400]])
        pca = PCA(DIMS, random_state=SEED).fit(np.concatenate(some))
        np.savez(basis, mean=pca.mean_, axes=pca.components_, std=np.sqrt(pca.explained_variance_),
                 kept=pca.explained_variance_ratio_.sum())
        print(f"{DIMS} components keep {pca.explained_variance_ratio_.sum():.1%} of the variance of the teacher")
    with np.load(basis) as d:
        mean, axes, std = d["mean"], d["axes"], d["std"]
    for name in names("train") + names("val"):
        file = TARGETS / f"{name.replace('/', '_')}.npz"
        if not file.exists():
            out, has = answer(name)
            part = file.with_suffix(".part.npz")
            np.savez(part, has=has, z=((out[has] - mean) @ axes.T / std).astype(np.float16))
            os.replace(part, file)
    return std


class Views(Dataset):
    def __init__(self, split: str) -> None:
        self.names, self.train, self.epoch = names(split), split == "train", 0

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        # validation pages are degraded too, always in the same way
        rng = np.random.default_rng([SEED, self.epoch, i] if self.train else [SEED + 1, i])
        page = degrade(cv2.imread(str(PAGES / f"{self.names[i]}.png"), 0), rng)
        x = student_view(white_page(clean_page(page)))
        with np.load(TARGETS / f"{self.names[i].replace('/', '_')}.npz") as d:
            has, z = d["has"], d["z"]
        full = np.zeros((*has.shape, z.shape[1]), np.float32)
        full[has] = z
        inked = np.argwhere(has)
        X, M, Z = [], [], []
        for _ in range(CROPS):
            r, c = inked[rng.integers(len(inked))] if len(inked) else (0, 0)
            r, c = (int(np.clip(v - rng.integers(CROP), 0, n - CROP)) for v, n in zip((r, c), has.shape))
            X.append(x[None, r * STEP:(r + CROP) * STEP, c * STEP:(c + CROP) * STEP])
            M.append(has[r:r + CROP, c:c + CROP])
            Z.append(full[r:r + CROP, c:c + CROP].transpose(2, 0, 1))
        return tuple(torch.from_numpy(np.stack(a)) for a in (X, M, Z))


def loader(data: Views) -> DataLoader:
    return DataLoader(data, BATCH, shuffle=data.train, num_workers=workers(0.8, most=4), drop_last=data.train,
                      pin_memory=True)


def main() -> None:
    heavy()
    if not torch.cuda.is_available() and not SMOKE:
        raise SystemExit("Distillation needs a GPU.")
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    std = make_targets()
    weight = torch.tensor(std / std.mean(), dtype=torch.float32, device=device).view(1, -1, 1, 1)
    train, val = Views("train"), Views("val")
    net = Net().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    steps = EPOCHS * max(1, len(train) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps + 1, pct_start=0.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    resume, history, first = DATA / "student_resume.pt", [], 0
    if resume.exists():
        s = torch.load(resume, map_location=device, weights_only=True)
        for part, key in ((net, "net"), (optimizer, "optimizer"), (schedule, "schedule"), (scaler, "scaler")):
            part.load_state_dict(s[key])
        first, history = s["epoch"], s["history"]
        print(f"continues after epoch {first}")

    def step(batch):
        x, has, z = (t.flatten(0, 1).to(device, non_blocking=True) for t in batch)
        with torch.autocast(device, enabled=device == "cuda"):
            p = net(x)
        error = ((p.float() - z) ** 2 * weight).mean(1)
        return (error * has).sum() / has.sum().clamp(min=1), (z ** 2 * weight).mean(1)[has].mean()

    for epoch in range(first, EPOCHS):
        t0, total, train.epoch = time.time(), 0.0, epoch
        net.train()
        batches = loader(train)
        for batch in batches:
            loss, _ = step(batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
        net.eval()
        with torch.inference_mode():
            errors = np.array([[v.item() for v in step(b)] for b in loader(val)])
        explained = 1 - errors[:, 0].mean() / errors[:, 1].mean()  # 1 = exactly the teacher, 0 = the mean vector
        history.append({"epoch": epoch + 1, "train_loss": total / max(1, len(batches)), "val_explained": float(explained)})
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {history[-1]['train_loss']:.3f}  teacher explained on validation "
              f"{explained:.1%}  ({time.time() - t0:.0f} s)", flush=True)
        part = DATA / "student_resume.part"
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "history": history}, part)
        os.replace(part, resume)
    torch.save({"net": net.state_dict(), "scale": torch.tensor(std, dtype=torch.float32)}, WEIGHTS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "distillation.json").write_text(json.dumps(
        {"parameters": sum(p.numel() for p in net.parameters()), "components": DIMS, "history": history}, indent=1))


if __name__ == "__main__":
    main()
