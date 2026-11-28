"""Precompute the 10,000-pendulum recording and find the divergence time."""

import json
import time
from pathlib import Path

import numpy as np

from sims import pend_record

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

SIM_SECONDS = 26.0
L = 1.0


def main():
    t0 = time.time()
    rec = pend_record(SIM_SECONDS, fps=60, sub=16)
    print("simulated", rec.shape, f"{time.time() - t0:.1f}s")
    np.save(CACHE / "pendulums.npy", rec)
    t1, t2 = rec[:, 0].astype(np.float64), rec[:, 1].astype(np.float64)
    x2 = np.sin(t1) + np.sin(t2)
    y2 = -np.cos(t1) - np.cos(t2)
    spread = np.hypot(x2 - x2.mean(1, keepdims=True), y2 - y2.mean(1, keepdims=True)).max(1)
    np.save(CACHE / "pend_spread.npy", spread.astype(np.float32))
    def first(th):
        return float(np.argmax(spread > th) / 60.0)
    info = {"t_visible": first(0.004), "t_fringe": first(0.03), "t_burst": first(0.35), "t_full": first(1.5)}
    print(info)
    (CACHE / "pend_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
