"""Export synthetic_mm scenes to the VL folder layout, so scripts/run_vl_benchmark.py
runs on them unchanged:

  <dst>/calib.txt                 fx fy cx cy d1..d5 \\n W H   (official read_calibration)
  <dst>/<scene>/events.es         DVS .es v2 (p: +1 -> 1 ON, -1 -> 0 OFF)
  <dst>/<scene>/divergence.txt    one GT divergence [1/s] per line
  <dst>/<scene>/timestamps.txt    one timestamp [us] per line

GT sign: paper mu = nu_z / Z > 0 when approaching. The official evaluator estimates
-nu_z(code) * rho = +nu_z(paper) * rho, so no flip is needed.

Which surface's mu goes into divergence.txt is --surface (default 0 = background).
The official REE divides by GT without abs, so do not export a receding surface
(mu < 0, e.g. S4 surface 2) for global REE.

The t = 0 GT line is dropped: the evaluator's arming check is `if (t == 0)`, so a
first timestamp of 0 would not arm it cleanly (C6).

  python -m ettcm.export_vl --src data_mm --dst data_mm_vl
  python scripts/run_vl_benchmark.py --data data_mm_vl --seqs S0_v1 --models translation scaling six_dof
"""
import argparse
import glob
import os

import numpy as np

try:
    from .event_stream import Events, write_es
except ImportError:                      # run as a plain script next to event_stream.py
    from event_stream import Events, write_es


def export_scene(npz_path, dst_dir, surface=0, W=346, H=260):
    ev = np.load(npz_path)
    os.makedirs(dst_dir, exist_ok=True)
    t = ev["t_us"].astype(np.int64)
    order = np.argsort(t, kind="stable")
    write_es(os.path.join(dst_dir, "events.es"),
             Events(t[order], ev["x"][order].astype(np.int32), ev["y"][order].astype(np.int32),
                    (ev["p"][order] > 0).astype(np.uint8), W, H))
    gt_t, gt_mu = ev["gt_t"], ev["gt_mu"][:, surface]
    keep = gt_t > 0
    np.savetxt(os.path.join(dst_dir, "divergence.txt"), gt_mu[keep], fmt="%.6f")
    np.savetxt(os.path.join(dst_dir, "timestamps.txt"), np.round(gt_t[keep] * 1e6).astype(np.int64), fmt="%d")
    return t.size, float(gt_mu[keep].min()), float(gt_mu[keep].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_mm")
    ap.add_argument("--dst", default="data_mm_vl")
    ap.add_argument("--surface", type=int, default=0)
    ap.add_argument("--f", type=float, default=200.0)
    ap.add_argument("--cx", type=float, default=172.5)
    ap.add_argument("--cy", type=float, default=129.5)
    ap.add_argument("--W", type=int, default=346)
    ap.add_argument("--H", type=int, default=260)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    with open(os.path.join(a.dst, "calib.txt"), "w") as fh:
        fh.write(f"{a.f} {a.f} {a.cx} {a.cy} 0 0 0 0 0\n{a.W} {a.H}\n")
    for p in sorted(glob.glob(os.path.join(a.src, "*.npz"))):
        name = os.path.splitext(os.path.basename(p))[0]
        n, lo, hi = export_scene(p, os.path.join(a.dst, name), a.surface, a.W, a.H)
        print(f"{name:12s} {n:9d} ev  GT mu[{a.surface}] {lo:.3f}..{hi:.3f}")


if __name__ == "__main__":
    main()
