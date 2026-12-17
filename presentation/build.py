"""Render the slides, then export them to one HTML file.

.venv/bin/python presentation/build.py                     whole talk, 720p
.venv/bin/python presentation/build.py Problem Shortcut    only these sections (the HTML still holds every rendered one)
.venv/bin/python presentation/build.py --final             1080p, for the defense
.venv/bin/python presentation/build.py --no-examples       holes marked NOT RUN YET instead of the temporary examples
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deck import DECK
from theme import INCOMING, ROOT

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "slides"
NUMBERS = ["layout/forest.json", "layout/results.json", "writing/dinov2.json", "writing/student.json", "fusion/results.json"]
PICTURES = ["a0_output", "a1_output", "a1_without_handwriting", "a1_with_handwriting", "b1_output", "b3_output", "fusion_output"]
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
    parser.add_argument("--jobs", type=int, default=2, help="sections rendered at the same time (about 1 GB of memory each)")
    parser.add_argument("--no-examples", action="store_true", help="show holes instead of temporary examples")
    args = parser.parse_args()
    os.nice(10)
    os.environ["SLIDES_EXAMPLES"] = "0" if args.no_examples else "1"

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
    missing = [f"results/{n}" for n in NUMBERS if not (ROOT / "results" / n).exists()]
    missing += [f"incoming/{n}.png" for n in PICTURES if not (INCOMING / f"{n}.png").exists()]
    if missing:
        print(f"still {'holes' if args.no_examples else 'EXAMPLES, marked in yellow'}: " + ", ".join(missing))


if __name__ == "__main__":
    main()
