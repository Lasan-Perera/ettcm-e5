"""R1 -- Driving motion model (theta = [nu_z, omega_y]) vs the official C++.

Fixtures in tests/fixtures/ come from tools/cpp_ref (official headers only);
regenerate with tools/cpp_ref/make_fixtures.py.  Run:  python -m pytest -q tests
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ettcm import (ETTCM, build_calibration, evaluate_ree, load_ground_truth,  # noqa: E402
                   prepare_events)
from ettcm.calibration import write_calibration_file  # noqa: E402
from ettcm.event_stream import Events, read_es  # noqa: E402
from ettcm.motion_models import (DRIVING, N_LIN, N_VARS, SCALING, SIX_DOF,  # noqa: E402
                                 TRANSLATION, apply_scale_gauge, fill_b, fill_b_param,
                                 fill_jac_six_dof, jacobian)

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
F0, F1 = 300.0, 290.0
IDS = {"scaling": SCALING, "driving": DRIVING, "translation": TRANSLATION,
       "six_dof": SIX_DOF, "param_six_dof": SIX_DOF}


def _mm():
    return np.load(os.path.join(FIX, "cpp_motion_models.npz"))


def _split(row, nv, n_blocks):
    """C++ row -> list of 2 x nv blocks, then the remainder."""
    blocks = [row[2 * nv * i: 2 * nv * (i + 1)].reshape(2, nv) for i in range(n_blocks)]
    return blocks, row[2 * nv * n_blocks:]


# ----------------------------------------------------------------- B matrices

@pytest.mark.parametrize("name", list(IDS))
def test_b_matrix_matches_cpp(name):
    """fill_b / fill_b_param == official b_matrix(p, f) and b_matrix(p, f, rho)."""
    d = _mm()
    model = IDS[name]
    nv = int(N_VARS[model])
    for x, row in zip(d[name + "_in"].astype(np.float64), d[name + "_out"]):
        p0, p1, f0, f1, rho = x[:5]
        (b1, b_rho, _, _), rest = _split(row, nv, 4)
        B = np.zeros((2, nv))
        fill_b(model, p0, p1, f0, f1, 1.0, B)
        assert np.allclose(B, b1, rtol=1e-5, atol=1e-4), name
        fill_b(model, p0, p1, f0, f1, rho, B)
        assert np.allclose(B, b_rho, rtol=1e-5, atol=1e-4), name
        if name == "param_six_dof":
            bp1, bp_rho = rest[2:].reshape(2, 2, nv)
            fill_b_param(p0, p1, f0, f1, 1.0, B)
            assert np.allclose(B, bp1, rtol=1e-5, atol=1e-4)
            fill_b_param(p0, p1, f0, f1, rho, B)
            assert np.allclose(B, bp_rho, rtol=1e-5, atol=1e-4)


def test_driving_b_matches_projection():
    """Driving B (code sign) == exact image velocity of a 3D point for
    nu = (0, 0, nu_z), omega = (0, omega_y, 0); exact even with f0 != f1."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        P = rng.uniform([-1, -1, 1], [1, 1, 4])
        nu_z, w_y = rng.normal(), rng.normal() * 0.5
        dP = -np.array([0.0, 0.0, nu_z]) - np.cross([0.0, w_y, 0.0], P)
        X, Y, Z = P
        v_true = np.array([F0 * (dP[0] * Z - X * dP[2]) / Z ** 2,
                           F1 * (dP[1] * Z - Y * dP[2]) / Z ** 2])
        B = np.zeros((2, 2))
        fill_b(DRIVING, F0 * X / Z, F1 * Y / Z, F0, F1, 1.0 / Z, B)
        assert np.allclose(B @ [-nu_z, -w_y], v_true, atol=1e-9)


# ----------------------------------------------------------------- Jacobians

@pytest.mark.parametrize("name", ["scaling", "driving", "translation"])
def test_jacobian_and_lambda_column_match_cpp(name):
    """J[:, :N] == official jacobian(dt, p, f, rho); J[:, N] == the lambda
    column of GlobalMotionInverseDepth (jac.leftCols<NV>() * motion_vars.head<NV>())."""
    d = _mm()
    model = IDS[name]
    nv = int(N_VARS[model])
    for x, row in zip(d[name + "_in"].astype(np.float64), d[name + "_out"]):
        p0, p1, f0, f1, rho, dt = x[:6]
        theta = x[6:]
        (_, _, j1, j_rho), lam = _split(row, nv, 4)
        J = jacobian(model, dt, p0, p1, f0, f1, rho, theta)
        assert np.allclose(J[:, :nv], j_rho, rtol=1e-5, atol=1e-6), name
        assert np.allclose(J[:, nv], lam, rtol=1e-4, atol=1e-5), name
        assert np.allclose(jacobian(model, dt, p0, p1, f0, f1, 1.0, theta)[:, :nv], j1,
                           rtol=1e-5, atol=1e-6), name


@pytest.mark.parametrize("name", ["six_dof", "param_six_dof"])
def test_six_dof_jacobians_match_cpp(name):
    d = _mm()
    for x, row in zip(d[name + "_in"].astype(np.float64), d[name + "_out"]):
        p0, p1, f0, f1, rho, dt = x[:6]
        (_, _, j1, j_rho), _ = _split(row, 6, 4)
        B = np.zeros((2, 6))
        if name == "six_dof":
            fill_b(SIX_DOF, p0, p1, f0, f1, rho, B)
        else:
            fill_jac_six_dof(p0, p1, f0, f1, rho, B)
        assert np.allclose(-dt * B, j_rho, rtol=1e-5, atol=1e-6), name
        fill_b(SIX_DOF, p0, p1, f0, f1, 1.0, B)
        assert np.allclose(-dt * B, j1, rtol=1e-5, atol=1e-6), name


def test_driving_jacobian_finite_difference():
    """J == d r / d [nu_z, omega_y, lambda] with r = dx - dt B(p, e^lambda) theta."""
    rng = np.random.default_rng(12)

    def residual(th, lam, dt, p, dx):
        B = np.zeros((2, 2))
        fill_b(DRIVING, p[0], p[1], F0, F1, np.exp(lam), B)
        return dx - dt * B @ th

    for _ in range(10):
        th, lam = rng.normal(size=2), rng.normal() * 0.5
        dt, p, dx = 0.01, rng.uniform(-150, 150, 2), rng.normal(size=2)
        J = jacobian(DRIVING, dt, p[0], p[1], F0, F1, np.exp(lam), th)
        h = 1e-6
        for k in range(3):
            tp, lp = th.copy(), lam
            if k < 2:
                tp[k] += h
            else:
                lp += h
            num = (residual(tp, lp, dt, p, dx) - residual(th, lam, dt, p, dx)) / h
            assert np.allclose(num, J[:, k], rtol=1e-4, atol=1e-6), k


# ----------------------------------------------------------------- scale gauge

def test_driving_residual_is_scale_invariant():
    """Why a gauge is needed: (rho, nu_z) -> (k rho, nu_z / k) leaves B theta
    unchanged, so the data alone cannot fix |nu_z|."""
    B1, B2 = np.zeros((2, 2)), np.zeros((2, 2))
    fill_b(DRIVING, 40.0, -25.0, F0, F1, 0.8, B1)
    fill_b(DRIVING, 40.0, -25.0, F0, F1, 0.8 * 3.7, B2)
    assert np.allclose(B1 @ [-0.6, 0.2], B2 @ [-0.6 / 3.7, 0.2])


def test_scale_gauge():
    n_lin = int(N_LIN[DRIVING])
    for nz in [0.3, -2.5, 1e-7, -1.0]:
        th = np.array([nz, 0.42, -0.3])            # [nu_z, omega_y, lambda]
        apply_scale_gauge(DRIVING, n_lin, th)
        assert th[0] == np.sign(nz) and th[1] == 0.42 and th[2] == -0.3
    th = np.array([0.0, 0.42, -0.3])               # nu_z = 0 stays 0 (start-up)
    apply_scale_gauge(DRIVING, n_lin, th)
    assert th[0] == 0.0
    th = np.array([0.3, 0.4, 0.0, 9.0])            # translation: clamp only
    apply_scale_gauge(TRANSLATION, 3, th)
    assert np.allclose(th, [0.3, 0.4, 0.0, 9.0])
    th = np.array([1.2, 1.6, 0.0, 9.0])
    apply_scale_gauge(TRANSLATION, 3, th)
    assert np.allclose(th, [0.6, 0.8, 0.0, 9.0])


# ----------------------------------------------------------------- estimator

def test_driving_estimator_matches_cpp_trace(tmp_path):
    """Per-event outputs of ETTCM(model='driving') vs official
    GlobalMotionInverseDepth<Driving> on the same events (fixture).
    Gaps come from float32 + the official fast exp vs float64 + exact exp."""
    d = np.load(os.path.join(FIX, "cpp_driving_trace.npz"))
    calib_path = str(tmp_path / "calib.txt")
    write_calibration_file(calib_path, d["K"], d["dist"], int(d["width"]), int(d["height"]))
    calib = build_calibration(calib_path)
    ev = Events(d["ev_t"], d["ev_x"].astype(np.int32), d["ev_y"].astype(np.int32),
                d["ev_p"], int(d["width"]), int(d["height"]))
    prep = prepare_events(ev, calib)
    s, e, m, lam, t0 = d["args"]
    out = ETTCM(calib, "driving", int(s), e, m, lam, t0).process(prep)

    assert np.array_equal(prep.t, d["cpp_t"].astype(np.int64))
    assert np.allclose(out.decay, d["cpp_decay"], atol=1e-6)
    # |nu_z| = 1 gauge: identical nu_z (0 before the first update, then +-1)
    assert np.array_equal(out.theta[:, 0], d["cpp_theta"][:, 0].astype(np.float64))
    n = 1000
    assert np.allclose(out.theta[:n, 1], d["cpp_theta"][:n, 1], atol=1e-3)
    assert np.allclose(out.rho[:n], d["cpp_rho"][:n], atol=2e-2)
    v_cpp = np.hypot(d["cpp_vx"][:n], d["cpp_vy"][:n])
    v_py = np.hypot(out.vx[:n], out.vy[:n])
    assert np.allclose(v_py, v_cpp, rtol=3e-2, atol=0.1)
    half = len(prep) // 2
    assert abs(out.theta[half:, 1].mean() - d["cpp_theta"][half:, 1].mean()) < 0.01
    # same global divergence -> same REE (official protocol)
    ree = {}
    for k, (th, rho, dec) in {"py": (out.theta, out.rho, out.decay),
                              "cpp": (d["cpp_theta"].astype(np.float64),
                                      d["cpp_rho"].astype(np.float64),
                                      d["cpp_decay"].astype(np.float64))}.items():
        ree[k] = evaluate_ree(prep.t, -rho * th[:, 0], rho, dec, d["gt_t"], d["gt_mu"])[0]
    assert abs(ree["py"] - ree["cpp"]) < 2.0, ree


def test_driving_end_to_end_yaw(tmp_path):
    """Forward + yaw synthetic scene.
    (a) Official start (theta = 0): nu_z is fixed to +-1 by the first update and
        never changes sign afterwards (the motion prior, 1000, keeps every
        Gauss-Newton step << 2) -- the sign is decided by start-up noise.
    (b) Started on the approaching branch (nu_z = -1, code sign): divergence
        and yaw rate are recovered."""
    from ettcm.synthetic import generate
    dd = str(tmp_path)
    w_y = 0.4                                            # rad/s, paper sign
    generate(dd, width=96, height=72, f=90.0, nu=(0.0, 0.0, 1.5), z0=3.0,
             duration=0.8, gt_period=0.1, seed=3, omega=(0.0, w_y, 0.0))
    calib = build_calibration(os.path.join(dd, "calib.txt"))
    prep = prepare_events(read_es(os.path.join(dd, "events.es")), calib)
    t_gt, mu_gt = load_ground_truth(os.path.join(dd, "divergence.txt"),
                                    os.path.join(dd, "timestamps.txt"))

    out = ETTCM(calib, "driving", 2).process(prep)
    nz = out.theta[:, 0]
    assert set(np.unique(nz)) <= {-1.0, 0.0, 1.0}
    nz = nz[nz != 0.0]
    assert nz.size > 0 and np.all(nz == nz[0]), "nu_z sign must stay locked"

    est = ETTCM(calib, "driving", 2)
    est.theta[0] = -1.0                                  # approaching (code sign)
    out = est.process(prep)
    assert np.all(out.theta[:, 0] == -1.0)
    ree, errs, mu_hat, _ = evaluate_ree(prep.t, out.divergence(1), out.rho, out.decay,
                                        t_gt, mu_gt)
    assert errs.size >= 5 and np.all(mu_hat > 0)
    assert ree < 30.0, ree
    w_code = out.theta[len(out.theta) // 2:, 1].mean()   # code sign = -paper
    assert abs(w_code + w_y) < 0.12, w_code
