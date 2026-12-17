"""Run all the steps of APPROACH.md in order, each in its own process (its memory is freed when it ends).

A finished step is not run again. The first failure stops everything; the same command then continues from there.

  python -m pipeline --list
  python -m pipeline --smoke            every step on a few pages: is the code working? Do this first
  python -m pipeline [--save FOLDER]    the real run; results and models are copied to FOLDER after each step
  python -m pipeline --only layout.blocks,layout.evaluate      run these again, even if finished
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["writing.compose", "writing.handcrafted", "writing.features", "writing.classify",
         "layout.blocks", "layout.train clean", "layout.train hand", "layout.evaluate",
         "writing.distill", "writing.features --encoder student", "writing.classify --encoder student",
         "writing.source_check", "fusion.evaluate", "fusion.speed", "report"]
KEEP = ["results", "data/writing/models", "data/writing/student.pt", "data/layout/forest.joblib", "data/layout/runs",
        "data/fusion"]  # enough for the demo, real pages and the report


def save(folder: Path) -> None:
    for name in KEEP:
        source, target = ROOT / name, folder / name
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        elif source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated steps")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.list:
        print("\n".join(STEPS))
        return
    steps = [s.strip() for s in args.only.split(",")] if args.only else STEPS
    if unknown := [s for s in steps if s not in STEPS]:
        sys.exit(f"unknown steps: {unknown}. See --list")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"}
    if args.smoke:
        env["RFVI_SMOKE"] = "1"
    done = ROOT / "data" / ("smoke" if args.smoke else "") / "done"
    done.mkdir(parents=True, exist_ok=True)
    for step in steps:
        mark = done / step.replace(" ", "_")
        if mark.exists() and not args.only:
            print(f"== {step}: already done", flush=True)
            continue
        print(f"\n== {step}", flush=True)
        t0 = time.time()
        code = subprocess.run([sys.executable, "-m", *step.split()], cwd=ROOT, env=env).returncode
        if args.save and not args.smoke:
            save(args.save)
        if code:
            sys.exit(f"== {step} failed after {time.time() - t0:.0f} s. Fix it and run the same command again.")
        mark.write_text(f"{time.time() - t0:.0f} s\n")
        print(f"== {step}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
