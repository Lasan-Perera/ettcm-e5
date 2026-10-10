"""Unit + end-to-end tests.  Run:  python -m pytest -q tests"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ettcm import (ETTCM, build_calibration, evaluate_ree, load_ground_truth,  # noqa: E402
                   prepare_events)
from ettcm.event_stream import Events, read_es, write_es  # noqa: E402
from ettcm.global_decay import ACTIVITY, make_decay_state, update_decay  # noqa: E402
from ettcm.motion_models import (SCALING, SIX_DOF, TRANSLATION, fill_b,  # noqa: E402
                                 fill_b_param, fill_jac_six_dof)

F0, F1 = 300.0, 290.0


def _projected_flow(P, nu_paper, w_paper, f0, f1):
    """Ground-truth image velocity of 3D point P (camera frame) for a camera
    moving with linear nu and angular w:  dP/dt = -nu - w x P."""
    dP = -nu_paper - np.cross(w_paper, P)
    X, Y, Z = P
    return np.array([f0 * (dP[0] * Z - X * dP[2]) / Z ** 2,
                     f1 * (dP[1] * Z - Y * dP[2]) / Z ** 2])


def test_event_stream_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    n = 5000
    t = np.cumsum(rng.integers(0, 400, n)).astype(np.int64)  # includes overflows
    ev = Events(t, rng.integers(0, 1280, n).astype(np.int32),
                rng.integers(0, 720, n).astype(np.int32),
                rng.integers(0, 2, n).astype(np.uint8), 1280, 720)
    path = tmp_path / "x.es"
    write_es(path, ev)
    back = read_es(path)
    assert (back.width, back.height) == (1280, 720)
    for a in "txyp":
        assert np.array_equal(getattr(back, a), getattr(ev, a))


def test_six_dof_b_matches_projection():
    """Code convention: theta_code = -(nu, w)_paper."""
    rng = np.random.default_rng(2)
    for _ in range(20):
        P = rng.uniform([-1, -1, 1], [1, 1, 4])
        nu, w = rng.normal(size=3), rng.normal(size=3) * 0.3
        p0, p1 = F0 * P[0] / P[2], F1 * P[1] / P[2]
        B = np.zeros((2, 6))
        fill_b(SIX_DOF, p0, p1, F0, F1, 1.0 / P[2], B)
        v_code = B @ np.concatenate([-nu, -w])
        assert np.allclose(v_code, _projected_flow(P, nu, w, F0, F1), atol=1e-9)


def test_parameterized_six_dof_equivalent():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p0, p1, rho = rng.uniform(-200, 200), rng.uniform(-150, 150), rng.uniform(0.2, 2)
        nu, w = rng.normal(size=3), rng.normal(size=3)
        B, Bp = np.zeros((2, 6)), np.zeros((2, 6))
        fill_b(SIX_DOF, p0, p1, F0, F1, rho, B)
        fill_b_param(p0, p1, F0, F1, rho, Bp)
        theta = np.concatenate([nu, w])
        theta_p = np.array([rho * nu[0] + w[1], rho * nu[1] - w[0], nu[2], *w])
        assert np.allclose(B @ theta, Bp @ theta_p)


def _residual(model, theta, lam, dt, pj, dx):
    nv = 1 if model == SCALING else 3
    B = np.zeros((2, nv))
    fill_b(model, pj[0], pj[1], F0, F1, np.exp(lam), B)
    return dx - dt * B @ theta


def test_jacobian_finite_difference_translation_scaling():
    """J used in the estimator equals d r / d [theta, lambda] for these models."""
    rng = np.random.default_rng(4)
    for model, nv in [(SCALING, 1), (TRANSLATION, 3)]:
        theta, lam = rng.normal(size=nv) * 0.5, 0.3
        dt, pj, dx = 0.01, rng.uniform(-100, 100, 2), rng.normal(size=2)
        B = np.zeros((2, nv))
        fill_b(model, pj[0], pj[1], F0, F1, np.exp(lam), B)
        J = np.zeros((2, nv + 1))
        J[:, :nv] = -dt * B
        J[:, nv] = J[:, :nv] @ theta          # n_lin == n_vars for these models
        h = 1e-6
        for k in range(nv + 1):
            tp, lp = theta.copy(), lam
            if k < nv:
                tp[k] += h
            else:
                lp += h
            num = (_residual(model, tp, lp, dt, pj, dx) - _residual(model, theta, lam, dt, pj, dx)) / h
            assert np.allclose(num, J[:, k], atol=1e-5), (model, k)


def test_six_dof_official_jacobian_quirk_documented():
    """The official 6-DOF Jacobian differs from the exact one (rotation cols).
    This test pins the quirk so any 'fix' (extension E1) is deliberate."""
    p0, p1, rho = 50.0, -30.0, 0.7
    Bj, Bp = np.zeros((2, 6)), np.zeros((2, 6))
    fill_jac_six_dof(p0, p1, F0, F1, rho, Bj)
    fill_b_param(p0, p1, F0, F1, rho, Bp)
    diff = Bj - Bp
    assert np.isclose(diff[0, 4], F0) and np.isclose(diff[1, 3], -F1)
    diff[0, 4] = diff[1, 3] = 0.0
    assert np.allclose(diff, 0.0)


def test_global_decay_activity_tracks_sqrt_rate():
    """At a constant rate R (events/s) the activity a converges to ~ sqrt(R)."""
    s = make_decay_state()
    R = 200_000.0
    for i in range(1, 400_000):
        update_decay(s, i * 1e6 / R)
    assert abs(s[ACTIVITY] - np.sqrt(R)) / np.sqrt(R) < 0.02


def test_end_to_end_synthetic(tmp_path):
    from ettcm.synthetic import generate
    d = str(tmp_path)
    generate(d, width=128, height=96, f=120.0, nu=(0.0, 0.0, 1.5), z0=3.0,
             duration=0.8, gt_period=0.1, seed=3)
    calib = build_calibration(os.path.join(d, "calib.txt"))
    prep = prepare_events(read_es(os.path.join(d, "events.es")), calib)
    t_gt, mu_gt = load_ground_truth(os.path.join(d, "divergence.txt"),
                                    os.path.join(d, "timestamps.txt"))
    out = ETTCM(calib, "translation", 2).process(prep)
    ree, errs, est, _ = evaluate_ree(prep.t, out.divergence(3), out.rho, out.decay, t_gt, mu_gt)
    assert errs.size >= 5
    assert np.all(est > 0), "approaching scene must give positive divergence"
    assert ree < 30.0, ree
