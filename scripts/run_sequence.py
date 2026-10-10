"""Global divergence on one sequence (same CLI as the official executables).

Example (VL, Table 2 settings):
  python scripts/run_sequence.py datasets/VL/2D-1/events.es datasets/VL/calib.txt \
      datasets/VL/2D-1/divergence.txt datasets/VL/2D-1/timestamps.txt \
      --model translation -s 2 -e 0.01 -m 1000 -l 1
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ettcm import (ETTCM, N_LIN, MODEL_NAMES, build_calibration, evaluate_ree,  # noqa: E402
                   load_ground_truth, prepare_events, read_es)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("events")
    ap.add_argument("calib")
    ap.add_argument("divergence")
    ap.add_argument("timestamps")
    ap.add_argument("--model", default="translation", choices=sorted(MODEL_NAMES))
    ap.add_argument("-s", "--spatial-window", type=int, default=3)
    ap.add_argument("-t", "--time-decay-first", type=float, default=10000.0)
    ap.add_argument("-e", "--weight-threshold", type=float, default=0.01)
    ap.add_argument("-m", "--motion-prior", type=float, default=1000.0)
    ap.add_argument("-l", "--lambda-prior", type=float, default=1.0)
    ap.add_argument("-w", "--width-sampling", type=float, default=1.0)
    ap.add_argument("-g", "--height-sampling", type=float, default=1.0)
    ap.add_argument("--trials", type=int, default=1, help="repeat to average runtime")
    ap.add_argument("--save", help="save per-event outputs to this .npz")
    return ap


def run(args, ev=None, calib=None, verbose=True):
    if calib is None:
        calib = build_calibration(args.calib, args.width_sampling, args.height_sampling)
    if ev is None:
        ev = read_es(args.events)
    prep = prepare_events(ev, calib, args.width_sampling, args.height_sampling)
    t_gt, mu_gt = load_ground_truth(args.divergence, args.timestamps)

    def make():
        return ETTCM(calib, args.model, args.spatial_window, args.weight_threshold,
                     args.motion_prior, args.lambda_prior, args.time_decay_first)

    make().process(prep, 0, min(len(prep), 2000))  # JIT warm-up (not timed)
    runtimes = []
    for _ in range(max(1, args.trials)):
        est = make()
        out = est.process(prep)
        runtimes.append(out.runtime_s)
    n_lin = int(N_LIN[MODEL_NAMES[args.model]])
    mu = out.divergence(n_lin)
    ree, errs, est_mu, used_t = evaluate_ree(prep.t, mu, out.rho, out.decay, t_gt, mu_gt)
    us_per_event = 1e6 * float(np.mean(runtimes)) / max(1, len(prep))
    if verbose:
        print(f"events: {len(prep)}  |  REE: {ree:.2f} %  |  runtime: {us_per_event:.2f} us/event"
              f"  |  GT points used: {errs.size}")
    if args.save:
        np.savez_compressed(args.save, t=prep.t, x=prep.x, y=prep.y, p=prep.p, theta=out.theta,
                            rho=out.rho, vx=out.vx, vy=out.vy, decay=out.decay, mu=mu,
                            gt_t=used_t, gt_est=est_mu, gt_err=errs,
                            width=calib.width, height=calib.height)
    return ree, us_per_event, len(prep)


if __name__ == "__main__":
    run(build_parser().parse_args())
