"""Generate a synthetic sequence in VL layout (events.es, calib.txt,
divergence.txt, timestamps.txt).

  python scripts/make_synthetic.py --out datasets/synthetic/approach
  python scripts/make_synthetic.py --out datasets/synthetic/tilted --tilt 25 --nu 0.15 0 0.5
  python scripts/make_synthetic.py --out datasets/synthetic/driving --nu 0 0 1.5 --omega 0 0.4 0
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ettcm.synthetic import generate  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--height", type=int, default=120)
    ap.add_argument("--focal", type=float, default=150.0)
    ap.add_argument("--nu", type=float, nargs=3, default=[0.0, 0.0, 0.5],
                    help="camera velocity (m/s, paper convention, +z = approaching)")
    ap.add_argument("--omega", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="camera angular velocity (rad/s, paper convention, camera frame)")
    ap.add_argument("--z0", type=float, default=3.0, help="initial distance (m)")
    ap.add_argument("--tilt", type=float, default=0.0, help="plane tilt (deg)")
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--contrast", type=float, default=0.15)
    ap.add_argument("--noise", type=float, default=0.0, help="noise events / pixel / s")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ev, gt_t, gt_mu = generate(a.out, a.width, a.height, a.focal, a.nu, a.z0, a.tilt,
                               a.duration, contrast=a.contrast, seed=a.seed,
                               noise_rate_hz=a.noise, omega=a.omega)
    print(f"{len(ev)} events, GT divergence {gt_mu[0]:.3f} -> {gt_mu[-1]:.3f} 1/s, "
          f"written to {a.out}")
