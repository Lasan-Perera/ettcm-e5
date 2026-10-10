"""Regenerate the C++ reference fixtures used by tests/test_driving.py.

Needs the `cpp_ref` binary built from tools/cpp_ref (official headers only):

    cmake -S tools/cpp_ref -B build_cpp_ref && cmake --build build_cpp_ref -j
    python tools/cpp_ref/make_fixtures.py --bin build_cpp_ref/cpp_ref

Writes
  tests/fixtures/cpp_motion_models.npz   b_matrix / jacobian / lambda column of
                                         every official motion model on random
                                         (p, f, rho, dt, theta) samples
  tests/fixtures/cpp_driving_trace.npz   a small forward + yaw synthetic stream
                                         and the per-event outputs of the
                                         official GlobalMotionInverseDepth<Driving>
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from ettcm.calibration import read_calibration_file  # noqa: E402
from ettcm.event_stream import read_es  # noqa: E402
from ettcm.synthetic import generate  # noqa: E402

MODELS = {"scaling": 1, "driving": 2, "translation": 3, "six_dof": 6, "param_six_dof": 6}
N_SAMPLES = 64

# Small forward + yaw sequence (Driving-model motion), paper convention.
TRACE_SEQ = dict(width=80, height=60, f=75.0, nu=(0.0, 0.0, 1.5), omega=(0.0, 0.4, 0.0),
                 z0=3.0, duration=0.5, contrast=0.35, seed=5)
TRACE_ARGS = dict(s=2, e=0.01, m=1000.0, l=1.0, t=10000)


def read_trace(path):
    raw = open(path, "rb").read()
    nv = int(np.frombuffer(raw[:4], np.uint32)[0])
    dt = np.dtype([("t", "<u8"), ("x", "<u2"), ("y", "<u2"), ("theta", "<f4", (nv,)),
                   ("vx", "<f4"), ("vy", "<f4"), ("rho", "<f4"), ("decay", "<f4")])
    return np.frombuffer(raw[4:], dt)


def motion_models(binary, tmp):
    rng = np.random.default_rng(2026)
    out = {}
    for name, nv in MODELS.items():
        n = N_SAMPLES
        inp = np.column_stack([
            rng.uniform(-200, 200, n), rng.uniform(-150, 150, n),      # p0, p1
            rng.uniform(150, 400, n), rng.uniform(150, 400, n),        # f0, f1
            rng.uniform(0.1, 3.0, n), rng.uniform(1e-4, 5e-2, n),      # rho, dt
            rng.normal(size=(n, nv))]).astype(np.float32)              # theta
        fi, fo = os.path.join(tmp, name + ".in"), os.path.join(tmp, name + ".out")
        np.savetxt(fi, inp, fmt="%.9g")
        subprocess.run([binary, "mm", name, fi, fo], check=True)
        out[name + "_in"] = inp
        out[name + "_out"] = np.loadtxt(fo, dtype=np.float64, ndmin=2)
    return out


def driving_trace(binary, tmp):
    d = os.path.join(tmp, "seq")
    seq = dict(TRACE_SEQ)
    generate(d, seq.pop("width"), seq.pop("height"), seq.pop("f"), seq.pop("nu"),
             seq.pop("z0"), duration=seq.pop("duration"), contrast=seq.pop("contrast"),
             seed=seq.pop("seed"), omega=seq.pop("omega"))
    a = TRACE_ARGS
    bin_path = os.path.join(tmp, "trace.bin")
    subprocess.run([binary, "trace", "driving", os.path.join(d, "events.es"),
                    os.path.join(d, "calib.txt"), bin_path, str(a["s"]), str(a["e"]),
                    str(a["m"]), str(a["l"]), str(a["t"])], check=True)
    tr = read_trace(bin_path)
    ev = read_es(os.path.join(d, "events.es"))
    K, dist, w, h = read_calibration_file(os.path.join(d, "calib.txt"))
    return dict(
        ev_t=ev.t, ev_x=ev.x.astype(np.uint16), ev_y=ev.y.astype(np.uint16),
        ev_p=ev.p, width=w, height=h, K=K, dist=dist,
        gt_mu=np.loadtxt(os.path.join(d, "divergence.txt")),
        gt_t=np.loadtxt(os.path.join(d, "timestamps.txt")).astype(np.int64),
        args=np.array([a["s"], a["e"], a["m"], a["l"], a["t"]], np.float64),
        cpp_t=tr["t"], cpp_theta=tr["theta"], cpp_rho=tr["rho"], cpp_vx=tr["vx"],
        cpp_vy=tr["vy"], cpp_decay=tr["decay"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build_cpp_ref", "cpp_ref"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "fixtures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(os.path.join(a.out, "cpp_motion_models.npz"),
                            **motion_models(a.bin, tmp))
        np.savez_compressed(os.path.join(a.out, "cpp_driving_trace.npz"),
                            **driving_trace(a.bin, tmp))
    print("fixtures written to", a.out)


if __name__ == "__main__":
    main()
