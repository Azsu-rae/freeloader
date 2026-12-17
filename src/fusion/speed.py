"""Seconds per page of each part, on CPU and on GPU, and number of parameters.

Run:  python -m fusion.speed     (after fusion.evaluate; writes results/fusion/speed.json)
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
import torch

from fusion import RESULTS
from fusion.system import Detector, System, Writer
from layout.evaluate import images
from runtime import heavy
from writing.features import make_encoder, white_page
from writing.pages import clean_page


def clock(function, inputs: list, device: str) -> float:
    function(inputs[0])  # the first call is slower
    times = []
    for a in inputs:
        t0 = time.perf_counter()
        function(a)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main() -> None:
    heavy()
    chosen = json.loads((RESULTS / "system.json").read_text())
    pages = [cv2.imread(str(f)) for f in images("mixed_test")[:10]]
    grays = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pages]
    whites = [white_page(clean_page(g)) for g in grays]
    out: dict = {"cpu_threads": os.cpu_count(), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                 "parameters": {}}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        t = {"cleaning": clock(clean_page, grays, "cpu")}
        detector = Detector(chosen["detector"], device)
        t[f"detector {chosen['detector']}"] = clock(detector, pages, device)
        out["parameters"]["detector"] = sum(p.numel() for p in detector.model.model.parameters())
        for name in ("dinov2", "student"):
            try:
                encoder = make_encoder(name, device)
            except FileNotFoundError:
                continue
            t[f"encoder {name}"] = clock(encoder.cells, whites, device)
            net = encoder.model if name == "dinov2" else encoder.net
            out["parameters"][name] = sum(p.numel() for p in net.parameters())
        t[f"writer {chosen['writer']}"] = clock(Writer(chosen["writer"], device), grays, device)
        t["whole system"] = clock(System.load(device).read, pages, device)
        if "encoder student" in t:
            t["student is faster by"] = t["encoder dinov2"] / t["encoder student"]
        out[device] = t
        print(device, {k: round(v, 4) for k, v in t.items()}, flush=True)
    (RESULTS / "speed.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
