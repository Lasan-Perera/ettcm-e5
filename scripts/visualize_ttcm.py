"""Render accumulated events / optical flow / TTCM panels (paper Figs. 4-6)
from a per-event output saved with `run_sequence.py --save out.npz`.

  python scripts/visualize_ttcm.py out.npz --window 0.05 --times 1.0 2.0 2.9
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ettcm.visualize import flow_image, save_panel, ttc_map  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--window", type=float, default=0.05, help="seconds of events per panel")
    ap.add_argument("--times", type=float, nargs="+", help="panel end times (s)")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--tau-range", type=float, nargs=2, help="colour range in s (paper: 1 10)")
    a = ap.parse_args()

    d = np.load(a.npz)
    W, H = int(d["width"]), int(d["height"])
    t = d["t"] * 1e-6
    with np.errstate(divide="ignore"):
        tau = 1.0 / d["mu"]
    times = a.times or list(np.linspace(t[0] + a.window, t[-1], 3))
    os.makedirs(a.out_dir, exist_ok=True)
    for te in times:
        sel = (t > te - a.window) & (t <= te) & (d["rho"] > 0)
        x, y = d["x"][sel], d["y"][sel]
        rgb = flow_image(x, y, d["vx"][sel], d["vy"][sel], W, H)
        tm = ttc_map(x, y, tau[sel], W, H)
        path = os.path.join(a.out_dir, f"panel_{te:.3f}s.png")
        save_panel(path, (x, y, d["p"][sel]), rgb, tm, W, H, a.tau_range,
                   title=f"t = {te:.3f} s, median TTC = {np.nanmedian(tm):.2f} s")
        print("saved", path)
