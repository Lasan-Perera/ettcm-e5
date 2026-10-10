"""Reproduce paper Table 2 (and supplementary Table 6 with --sampling).

Expects the VL data as distributed by the authors (figshare, VL.zip):
  datasets/VL/calib.txt
  datasets/VL/<seq>/events.es | divergence.txt | timestamps.txt
with <seq> in 2D-1 ... 2D-7, 3D.

  python scripts/run_vl_benchmark.py --data datasets/VL              # Table 2
  python scripts/run_vl_benchmark.py --data datasets/VL --partial    # odd seqs only
  python scripts/run_vl_benchmark.py --data datasets/VL --sampling 2 3 4   # Table 6
"""

import argparse
import csv
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from ettcm import build_calibration, read_es  # noqa: E402
from run_sequence import run  # noqa: E402

ALL_SEQS = ["2D-1", "2D-2", "2D-3", "2D-4", "2D-5", "2D-6", "2D-7", "3D"]
PARTIAL_SEQS = ["2D-1", "2D-3", "2D-5", "2D-7", "3D"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="datasets/VL")
    ap.add_argument("--models", nargs="+", default=["scaling", "translation", "six_dof"])
    ap.add_argument("--windows", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--sampling", nargs="+", type=float, default=[1.0])
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--seqs", nargs="+")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--csv", default="results_vl.csv")
    a = ap.parse_args()

    seqs = a.seqs or (PARTIAL_SEQS if a.partial else ALL_SEQS)
    calib_path = os.path.join(a.data, "calib.txt")
    events = {q: read_es(os.path.join(a.data, q, "events.es")) for q in seqs}
    rows = []
    for r in a.sampling:
        calib = build_calibration(calib_path, r, r)
        for model in a.models:
            for s in a.windows:
                print(f"\n== model={model}  s={s}  sampling={r:g}")
                rees, rts = [], []
                for q in seqs:
                    args = SimpleNamespace(
                        events=None, calib=calib_path,
                        divergence=os.path.join(a.data, q, "divergence.txt"),
                        timestamps=os.path.join(a.data, q, "timestamps.txt"),
                        model=model, spatial_window=s, time_decay_first=10000.0,
                        weight_threshold=0.01, motion_prior=1000.0, lambda_prior=1.0,
                        width_sampling=r, height_sampling=r, trials=a.trials, save=None)
                    print(f"  {q:5s} ", end="")
                    ree, us, n = run(args, ev=events[q], calib=calib)
                    rees.append(ree)
                    rts.append(us)
                    rows.append({"sampling": r, "model": model, "s": s, "seq": q,
                                 "REE": round(ree, 2), "us_per_event": round(us, 3), "events": n})
                print(f"  Avg   REE {sum(rees) / len(rees):.2f} %   runtime {sum(rts) / len(rts):.2f} us/event")
                rows.append({"sampling": r, "model": model, "s": s, "seq": "Avg",
                             "REE": round(sum(rees) / len(rees), 2),
                             "us_per_event": round(sum(rts) / len(rts), 3), "events": ""})
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {a.csv}")


if __name__ == "__main__":
    main()
