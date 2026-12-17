"""Render the slides, then export them to one HTML file.

.venv/bin/python presentation/build.py                     whole talk, 720p
.venv/bin/python presentation/build.py Problem Shortcut    only these sections (the HTML still holds every rendered one)
.venv/bin/python presentation/build.py --final             1080p, for the defense
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deck import DECK

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "slides"
MANIM_SLIDES = [sys.executable, "-m", "manim_slides"]


def render(scene: str, quality: str) -> tuple[str, int, str]:
    # one folder of partial files per section, because sections are rendered at the same time
    cmd = [*MANIM_SLIDES, "render", "--silent", "-v", "WARNING", "--progress_bar", "none", "-q", quality, str(HERE / "deck.py"), scene]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE.parent)
    return scene, p.returncode, p.stdout + p.stderr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sections", nargs="*", choices=[[], *DECK], help="default: all")
    parser.add_argument("--final", action="store_true", help="1080p60 instead of 720p30")
    parser.add_argument("--jobs", type=int, default=4, help="sections rendered at the same time")
    args = parser.parse_args()
    os.nice(10)  # training runs come first

    failed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for scene, code, log in pool.map(lambda s: render(s, "h" if args.final else "m"), args.sections or DECK):
            print(f"{'ok     ' if code == 0 else 'FAILED '} {scene}", flush=True)
            if code:
                failed.append(scene)
                print(log[-3000:])
    if failed:
        sys.exit(f"not exported, sections that failed: {', '.join(failed)}")
    ready = [s for s in DECK if (OUT / "deck" / f"{s}.json").exists()]
    subprocess.run([*MANIM_SLIDES, "convert", "--folder", str(OUT / "deck"), "--one-file", "--offline", "-cslide_number=true",
                    *ready, str(OUT / "presentation.html")], check=True)
    # the videos are silent: say so, or browsers may hold them back behind an "Unmute video" button
    page = (OUT / "presentation.html").read_text()
    (OUT / "presentation.html").write_text(page.replace("data-background-video=", "data-background-video-muted data-background-video="))
    print(f"{len(ready)} of {len(DECK)} sections in {OUT / 'presentation.html'}")


if __name__ == "__main__":
    main()
