"""Protect the machine: how many processes fit in memory, and which steps must not run on a small computer.

RFVI_SMOKE=1  every step runs on a handful of pages, in data/smoke/ and results/smoke/ (is the code working?)
RFVI_FORCE=1  allow the heavy steps on a machine with little memory (at your own risk)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("RFVI_SMOKE") == "1"
WORK = ROOT / "data" / "smoke" if SMOKE else ROOT / "data"  # generated files
OUT = ROOT / "results" / "smoke" if SMOKE else ROOT / "results"
MIN_RAM = 20  # GB. The 15 GB laptop froze on 2026-12-17; Kaggle has about 30


def _memory(key: str) -> float:
    """GB, from the Linux kernel; infinite when unknown."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def workers(gb_each: float = 1.0, most: int = 8) -> int:
    """Processes to start: limited by the cores, and by the memory that is free now (3 GB are left alone)."""
    cores = os.cpu_count() or 1
    cores = cores if cores <= 4 else cores // 2
    free = _memory("MemAvailable") - 3
    fit = most if free == float("inf") else int(free / gb_each)
    return max(1, min(2 if SMOKE else most, cores, fit))


def heavy() -> None:
    """Called first by every step that trains or that describes thousands of pages."""
    total = _memory("MemTotal")
    if total < MIN_RAM and os.environ.get("RFVI_FORCE") != "1":
        sys.exit(f"This step is made for Kaggle: this machine has {total:.0f} GB of memory, {MIN_RAM} GB are needed. "
                 "See APPROACH.md, section 11. (RFVI_FORCE=1 runs it anyway.)")
