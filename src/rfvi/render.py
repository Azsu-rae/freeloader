"""Render printed text lines in Arabic and in Latin script (French), the same way for both.

Why both scripts: our only printed Latin source is RVL-CDIP (scanned, noisy) and we have no
printed Arabic at all. If printed Arabic existed only as clean rendered images, a classifier could
learn "rendered = Arabic". Rendering French with the same procedure keeps rendering itself from
being a clue to the script.

Text: the Arabic and French translations of desktop software installed on this machine
(/usr/share/locale/{ar,fr}/LC_MESSAGES/*.mo). They are real sentences written by people, with a
technical vocabulary not far from course material, and need no download.

Split: by translation domain (one .mo file = one program), so that sentences from one program
never fall in two splits; a sentence that occurs in several programs is kept once.

Run:  python -m rfvi.render [--per-script N]   (writes data/rendered/ and data/manifests/rendered.parquet)
"""
from __future__ import annotations

import argparse
import gettext
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from rfvi.manifests import OUT_DIR as MANIFEST_DIR, SEED, TEXT_COLUMNS

LOCALE_DIR = Path("/usr/share/locale")
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "rendered"

FONT_DIR = Path("/usr/share/fonts")
FONTS = {
    # 11 Arabic faces in 4 families: Naskh (book style), Sans, Kufi (geometric), DejaVu.
    "arabic": [
        "noto/NotoNaskhArabic-Regular.ttf", "noto/NotoNaskhArabic-Medium.ttf",
        "noto/NotoNaskhArabic-SemiBold.ttf", "noto/NotoNaskhArabic-Bold.ttf",
        "noto/NotoSansArabic-Regular.ttf", "noto/NotoSansArabic-Medium.ttf",
        "noto/NotoSansArabic-Bold.ttf",
        "noto/NotoKufiArabic-Regular.ttf", "noto/NotoKufiArabic-Bold.ttf",
        "TTF/DejaVuSans.ttf", "TTF/DejaVuSans-Bold.ttf",
    ],
    # 12 Latin faces: serif and sans, regular and bold, like course handouts and slides.
    "latin": [
        "liberation/LiberationSerif-Regular.ttf", "liberation/LiberationSerif-Bold.ttf",
        "liberation/LiberationSans-Regular.ttf", "liberation/LiberationSans-Bold.ttf",
        "gsfonts/NimbusRoman-Regular.otf", "gsfonts/C059-Roman.otf",
        "TTF/DejaVuSerif.ttf", "TTF/DejaVuSans.ttf",
        "noto/NotoSerif-Regular.ttf", "noto/NotoSerif-Bold.ttf",
        "noto/NotoSans-Regular.ttf", "gnu-free/FreeSerif.otf",
    ],
}
LOCALE_OF = {"arabic": "ar", "latin": "fr"}
SPLIT_SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}

MIN_CHARS, MAX_CHARS = 20, 90
# Anything that marks a sentence as a template or as code: such sentences are dropped, not repaired.
_TEMPLATE = re.compile(r"%|\{|\}|<|>|\$|\\|/|=|_|\w+\(\)|--|\b\w*[a-z][A-Z]\w*\b|https?:")
_SPACES = re.compile(r"\s+")
_PUNCT = set(" .,;:!?'\"()-«»’…")
_ALLOWED = {
    # Arabic letters and marks, Arabic comma, semicolon and question mark, Western and Arabic digits
    "arabic": lambda c: ("\u0621" <= c <= "\u0652") or c in "\u060c\u061b\u061f\u0640"
                        or c.isdigit() or c in _PUNCT,
    "latin": lambda c: (c.isascii() and c.isalnum()) or c in "àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ"
                       or c in _PUNCT,
}


def _clean(s: str) -> str:
    s = s.replace("&", "")  # menu accelerators
    return _SPACES.sub(" ", s).strip(" .:…-")


def _keep(s: str, script: str) -> bool:
    if not MIN_CHARS <= len(s) <= MAX_CHARS or _TEMPLATE.search(s):
        return False
    if not all(_ALLOWED[script](c) for c in s):
        return False  # direction marks, symbols, other scripts: risk of missing glyphs
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 0.7 * len(s.replace(" ", "")) and len(s.split()) >= 3


def corpus(script: str) -> pd.DataFrame:
    """One row per distinct sentence: (domain, text)."""
    rows, seen = [], set()
    for mo in sorted((LOCALE_DIR / LOCALE_OF[script] / "LC_MESSAGES").glob("*.mo")):
        try:
            with open(mo, "rb") as f:
                catalog = gettext.GNUTranslations(f)._catalog
        except Exception:  # a broken or unusual .mo file: skip it
            continue
        for value in catalog.values():
            for line in str(value).splitlines():
                s = _clean(line)
                if s not in seen and _keep(s, script):
                    seen.add(s)
                    rows.append((mo.stem, s))
    return pd.DataFrame(rows, columns=["domain", "text"])


def split_by_domain(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    """Assign whole domains to splits, so that each split gets about its share of sentences."""
    sizes = df["domain"].value_counts()
    domains = sizes.index.to_numpy()[rng.permutation(len(sizes))]
    split_of, filled = {}, {s: 0 for s in SPLIT_SHARES}
    total = len(df)
    for d in domains:  # greedy: give each domain to the split furthest below its target
        s = min(SPLIT_SHARES, key=lambda k: filled[k] / total - SPLIT_SHARES[k])
        split_of[d] = s
        filled[s] += sizes[d]
    return df["domain"].map(split_of)


def render_line(text: str, script: str, font_path: Path, size: int,
                rng: np.random.Generator) -> Image.Image:
    """Dark text on a light background, tight crop plus a random margin. 8-bit grayscale."""
    font = ImageFont.truetype(str(font_path), size, layout_engine=ImageFont.Layout.RAQM)
    kwargs = {"direction": "rtl", "language": "ar"} if script == "arabic" else {"language": "fr"}
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font, **kwargs)
    mx, my = rng.integers(4, 17), rng.integers(4, 13)
    paper, ink = int(rng.integers(215, 256)), int(rng.integers(0, 61))
    img = Image.new("L", (x1 - x0 + 2 * mx, y1 - y0 + 2 * my), paper)
    ImageDraw.Draw(img).text((mx - x0, my - y0), text, font=font, fill=ink, **kwargs)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-script", type=int, default=12000,
                        help="maximum number of lines rendered per script")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    rows = []
    for script in ["arabic", "latin"]:
        df = corpus(script)
        df["split"] = split_by_domain(df, rng)
        if len(df) > args.per_script:
            df = df.iloc[np.sort(rng.choice(len(df), args.per_script, replace=False))]
        out = OUT_DIR / script
        out.mkdir(parents=True, exist_ok=True)
        fonts = [FONT_DIR / f for f in FONTS[script]]
        for i, (domain, text, split) in enumerate(df[["domain", "text", "split"]].itertuples(index=False)):
            font = fonts[rng.integers(len(fonts))]
            size = int(rng.integers(24, 49))
            img = render_line(text, script, font, size, rng)
            path = out / f"{script[:2]}{i:06d}.png"
            img.save(path)
            rows.append({"source": "rendered", "id": path.stem, "split": split, "path": str(path),
                         "group": f"{script}:{domain}", "style": "printed", "script": script,
                         "label_quality": "exact", "text": text, "note": None,
                         "font": font.stem, "font_size": size, "w": img.width, "h": img.height})
        print(f"{script}: {len(df):,} lines rendered from {df['domain'].nunique()} domains, "
              f"split {df['split'].value_counts().to_dict()}")
    manifest = pd.DataFrame(rows)
    manifest.to_parquet(MANIFEST_DIR / "rendered.parquet", index=False)
    print(f"written to {OUT_DIR} and {MANIFEST_DIR / 'rendered.parquet'}")


if __name__ == "__main__":
    main()


__all__ = ["corpus", "render_line", "FONTS", "TEXT_COLUMNS"]
