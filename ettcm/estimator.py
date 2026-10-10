"""ETTCM core: incremental joint estimation of global motion and per-event
inverse depth (paper Sec. 3.2-3.6; official `global_motion_inverse_depth.hpp`).

One event e_i = (t_i, x_i, p_i) is processed as follows
--------------------------------------------------------
1. Global decay: update the event activity a(t)                    (Eq. 11)
2. Predict where e_i "came from": shift the window centre back along the
   current flow direction by s pixels (unit flow from theta, rho = 1).
3. Neighbourhood = (2s+1)^2 window of the SAME polarity surface of active
   events (SAE: last timestamp per pixel). Refresh each neighbour weight
   w_j = 1 / (1 + a (t_i - t_j)).
4. Initialise rho_i = weighted mean of the neighbours' inverse depths
   (1 if none). Parameterise lambda = log(rho) so rho > 0.        (Sec. 3.5-3.6)
5. Up to 2 Gauss-Newton iterations on gamma = [theta, lambda]:
     transported neighbour  x'_j = x_j + dt_ij * B(p_j, rho_i) theta   (Eq. 10)
     residual               r_ij = x_i - x'_j
     weight                 W_ij = w_j * exp(-0.5 |r_ij|^2)  (Gaussian Potential, Eq. 7)
     update  (Psi + L) d = -psi + L (gamma_prev - gamma)    (Eq. 8 + priors l_theta, l_rho)
   then clamp |nu| <= 1 (scale gauge, Sec. 3.6).
6. Store rho_i in the inverse-depth map, compute flow v_i = B(p_i, rho_i) theta,
   write t_i into the SAE.  Per-event TTC: tau_i = 1 / (-rho_i * nu_z)  (Eq. 1).

Paper-vs-code details reproduced here (all from the official code):
  * separate SAE per polarity (ON events only see ON neighbours);
  * window centre shifted back along the predicted flow (not in the paper);
  * the inverse-depth initialisation ignores the weight threshold;
  * 2 iterations max, stop early if |delta| < 1e-4;
  * l_theta = 1000 (VL, `-m`) and l_rho = 1 (`-l`) are diagonal prior weights.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .calibration import Calibration
from .global_decay import ACTIVITY, make_decay_state, update_decay
from .leaky_sampling import leaky_sample
from .motion_models import (N_LIN, N_VARS, SIX_DOF, DRIVING, MODEL_NAMES,
                            fill_b, fill_b_param, fill_jac_six_dof)


@dataclass
class PreparedEvents:
    """Events after down-sampling and rectification, ready for the estimator."""

    t: np.ndarray    # int64 microseconds
    x: np.ndarray    # int32 grid column (sensor pixel, after sampling)
    y: np.ndarray    # int32 grid row
    xr: np.ndarray   # float64 rectified column
    yr: np.ndarray   # float64 rectified row
    p: np.ndarray    # uint8 polarity

    def __len__(self):
        return self.t.shape[0]


@dataclass
class EstimatorOutput:
    """Per-event outputs (same order as the PreparedEvents processed)."""

    theta: np.ndarray   # (n, n_vars) global motion after this event
    rho: np.ndarray     # (n,) inverse depth of this event (0 = not estimated)
    vx: np.ndarray      # (n,) optical flow, pixels / second
    vy: np.ndarray
    decay: np.ndarray   # (n,) global decay factor of this event
    runtime_s: float    # wall time of the kernel

    def divergence(self, n_lin):
        """Per-event divergence mu_i = -rho_i * nu_z (1/s); TTC = 1/mu."""
        return -self.rho * self.theta[:, n_lin - 1]


def _round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def prepare_events(events, calib: Calibration, width_sampling=1.0, height_sampling=1.0):
    """Leaky down-sampling + rectification lookup + in-bounds check."""
    keep, xs, ys = leaky_sample(events, width_sampling, height_sampling)
    inside = (xs >= 0) & (xs < calib.width) & (ys >= 0) & (ys < calib.height)
    keep &= inside
    t = events.t[keep]
    xs, ys, p = xs[keep], ys[keep], events.p[keep]
    xr = calib.rect_map[ys, xs, 0]
    yr = calib.rect_map[ys, xs, 1]
    xi, yi = _round_half_away(xr), _round_half_away(yr)
    ok = (xi >= 0) & (xi < calib.width) & (yi >= 0) & (yi < calib.height)
    return PreparedEvents(t[ok].astype(np.int64), xs[ok].astype(np.int32),
                          ys[ok].astype(np.int32), xr[ok].astype(np.float64),
                          yr[ok].astype(np.float64), p[ok].astype(np.uint8))


@njit(cache=True)
def _solve_gauss(A, b, out):
    """Fallback: Gaussian elimination with partial pivoting (no LAPACK/scipy)."""
    n = b.shape[0]
    M = A.copy()
    v = b.copy()
    for c in range(n):
        piv = c
        for r in range(c + 1, n):
            if abs(M[r, c]) > abs(M[piv, c]):
                piv = r
        if M[piv, c] == 0.0:
            out[:] = 0.0
            return
        if piv != c:
            for k in range(n):
                M[c, k], M[piv, k] = M[piv, k], M[c, k]
            v[c], v[piv] = v[piv], v[c]
        for r in range(c + 1, n):
            f = M[r, c] / M[c, c]
            for k in range(c, n):
                M[r, k] -= f * M[c, k]
            v[r] -= f * v[c]
    for i in range(n - 1, -1, -1):
        acc = v[i]
        for k in range(i + 1, n):
            acc -= M[i, k] * out[k]
        out[i] = acc / M[i, i]


@njit(cache=True)
def _solve_spd(A, b, L, out):
    """Solve A out = b for small symmetric positive-definite A (Cholesky).
    Pure numba loops: no LAPACK, so scipy is not needed."""
    n = b.shape[0]
    for i in range(n):
        for j in range(i + 1):
            acc = A[i, j]
            for k in range(j):
                acc -= L[i, k] * L[j, k]
            if i == j:
                if acc <= 0.0:
                    _solve_gauss(A, b, out)
                    return
                L[i, i] = math.sqrt(acc)
            else:
                L[i, j] = acc / L[j, j]
    for i in range(n):            # forward: L z = b
        acc = b[i]
        for k in range(i):
            acc -= L[i, k] * out[k]
        out[i] = acc / L[i, i]
    for i in range(n - 1, -1, -1):  # backward: L^T x = z
        acc = out[i]
        for k in range(i + 1, n):
            acc -= L[k, i] * out[k]
        out[i] = acc / L[i, i]


@njit(cache=True)
def _run(model, n_vars, n_lin, s, w_thresh, d_min, n_iter, fx, fy, cx, cy,
         rect_map, ctx_t, ctx_w, inv_depth, theta, prior, decay_state,
         t_us, xo, yo, xr, yr, pol,
         out_theta, out_rho, out_vx, out_vy, out_decay):
    H, W = inv_depth.shape
    nm = n_vars + 1
    six = model == SIX_DOF
    B = np.zeros((2, n_vars))
    Bj = np.zeros((2, n_vars))
    J = np.zeros((2, nm))
    num = np.zeros(nm)
    den = np.zeros((nm, nm))
    Lc = np.zeros((nm, nm))
    delta = np.zeros(nm)
    theta0 = np.zeros(nm)
    v3 = np.zeros(3)

    for e in range(t_us.shape[0]):
        # ---- 1. global decay ------------------------------------------------
        out_decay[e] = update_decay(decay_state, np.float64(t_us[e]))
        activity = decay_state[ACTIVITY]
        ts = 1e-6 * t_us[e]
        c = pol[e]
        ex = xo[e]
        ey = yo[e]
        px = xr[e] - cx
        py = yr[e] - cy

        # ---- 2. predicted flow direction (rho = 1) -> shifted window -------
        if six:
            fill_b_param(px, py, fx, fy, 1.0, B)
        else:
            fill_b(model, px, py, fx, fy, 1.0, B)
        dvx = 0.0
        dvy = 0.0
        for k in range(n_vars):
            dvx += B[0, k] * theta[k]
            dvy += B[1, k] * theta[k]
        nrm = math.sqrt(dvx * dvx + dvy * dvy)
        if nrm > 0.0:
            dvx /= nrm
            dvy /= nrm
        # C++ does uint16 arithmetic here: emulate the wrap-around.
        qx = ex - int(s * dvx)
        qy = ey - int(s * dvy)
        if qx < 0:
            qx += 65536
        if qy < 0:
            qy += 65536
        x_min = max(qx - s, 0)
        x_max = min(qx + s, W - 1)
        y_min = max(qy - s, 0)
        y_max = min(qy + s, H - 1)

        rho = 0.0
        if x_max >= x_min and y_max >= y_min:
            # ---- 3-4. refresh weights, initialise inverse depth -------------
            rs = 0.0
            ws = 0.0
            for yy in range(y_min, y_max + 1):
                for xx in range(x_min, x_max + 1):
                    tc = ctx_t[c, yy, xx]
                    if tc >= 0.0:
                        w = 1.0 / ((ts - tc) * activity + 1.0)
                        ctx_w[c, yy, xx] = w
                        rs += w * inv_depth[yy, xx]
                        ws += w
            rho = rs / ws if ws > 0.0 else 1.0
            theta[n_vars] = math.log(rho)
            theta0[:] = theta
            if six:
                v3[0] = (theta[0] - theta[4]) / rho
                v3[1] = (theta[1] + theta[3]) / rho
                v3[2] = theta[2]

            # ---- 5. Gauss-Newton iterations ---------------------------------
            d = d_min
            k_it = 0
            while k_it < n_iter and d >= d_min:
                wsum = 0.0
                num[:] = 0.0
                den[:, :] = 0.0
                for yy in range(y_min, y_max + 1):
                    for xx in range(x_min, x_max + 1):
                        dt = ts - ctx_t[c, yy, xx]
                        cw = ctx_w[c, yy, xx]
                        if dt > 0.0 and cw >= w_thresh:
                            mx = rect_map[yy, xx, 0]
                            my = rect_map[yy, xx, 1]
                            q0 = mx - cx
                            q1 = my - cy
                            r0 = xr[e] - mx
                            r1 = yr[e] - my
                            if six:
                                fill_jac_six_dof(q0, q1, fx, fy, rho, Bj)
                                for k in range(n_vars):
                                    J[0, k] = -dt * Bj[0, k]
                                    J[1, k] = -dt * Bj[1, k]
                                fill_b(SIX_DOF, q0, q1, fx, fy, rho, B)
                                J[0, n_vars] = B[0, 0] * v3[0] + B[0, 1] * v3[1] + B[0, 2] * v3[2]
                                J[1, n_vars] = B[1, 0] * v3[0] + B[1, 1] * v3[1] + B[1, 2] * v3[2]
                                fill_b_param(q0, q1, fx, fy, rho, B)
                                for k in range(n_vars):
                                    r0 -= dt * B[0, k] * theta[k]
                                    r1 -= dt * B[1, k] * theta[k]
                            else:
                                fill_b(model, q0, q1, fx, fy, rho, B)
                                for k in range(n_vars):
                                    J[0, k] = -dt * B[0, k]
                                    J[1, k] = -dt * B[1, k]
                                # d r / d lambda = (d r / d nu) nu   (r is linear in rho*nu)
                                j0 = 0.0
                                j1 = 0.0
                                for k in range(n_lin):
                                    j0 += J[0, k] * theta[k]
                                    j1 += J[1, k] * theta[k]
                                J[0, n_vars] = j0
                                J[1, n_vars] = j1
                                for k in range(n_vars):
                                    r0 += J[0, k] * theta[k]
                                    r1 += J[1, k] * theta[k]
                            w = cw * math.exp(-0.5 * (r0 * r0 + r1 * r1))
                            wsum += w
                            for a in range(nm):
                                num[a] -= w * (J[0, a] * r0 + J[1, a] * r1)
                                for b_ in range(nm):
                                    den[a, b_] += w * (J[0, a] * J[0, b_] + J[1, a] * J[1, b_])
                if wsum > 0.0:
                    for a in range(nm):
                        num[a] += prior[a] * (theta0[a] - theta[a])
                        den[a, a] += prior[a]
                    _solve_spd(den, num, Lc, delta)
                    for a in range(nm):
                        theta[a] += delta[a]
                    if six:
                        rho = math.exp(theta[n_vars])
                        v3[0] = (theta[0] - theta[4]) / rho
                        v3[1] = (theta[1] + theta[3]) / rho
                        v3[2] = theta[2]
                        vn = math.sqrt(v3[0] ** 2 + v3[1] ** 2 + v3[2] ** 2)
                        if vn > 1.0:
                            v3 /= vn
                            theta[0] = rho * v3[0] + theta[4]
                            theta[1] = rho * v3[1] - theta[3]
                            theta[2] = v3[2]
                    else:
                        vn = 0.0
                        for k in range(n_lin):
                            vn += theta[k] * theta[k]
                        vn = math.sqrt(vn)
                        if (model == DRIVING and vn > 0.0) or vn > 1.0:
                            for k in range(n_lin):
                                theta[k] /= vn
                        rho = math.exp(theta[n_vars])
                    dn = 0.0
                    for a in range(nm):
                        dn += delta[a] * delta[a]
                    d = math.sqrt(dn)
                else:
                    d = 0.0
                k_it += 1
            inv_depth[ey, ex] = rho

        # ---- 6. per-event flow, SAE update, outputs --------------------------
        if six:
            fill_b_param(px, py, fx, fy, rho, B)
        else:
            fill_b(model, px, py, fx, fy, rho, B)
        vx = 0.0
        vy = 0.0
        for k in range(n_vars):
            vx += B[0, k] * theta[k]
            vy += B[1, k] * theta[k]
            out_theta[e, k] = theta[k]
        ctx_t[c, ey, ex] = ts
        ctx_w[c, ey, ex] = 1.0
        out_rho[e] = rho
        out_vx[e] = vx
        out_vy[e] = vy


class ETTCM:
    """Stateful event-by-event estimator. Feed `PreparedEvents` in time order,
    in one call or in chunks (state is kept between calls)."""

    def __init__(self, calib: Calibration, model="translation", spatial_window=3,
                 weight_thresh=0.01, motion_prior=1000.0, lambda_prior=1.0,
                 t_decay_first=10000.0, d_min=1e-4, n_iter=2):
        self.calib = calib
        self.model = MODEL_NAMES[model] if isinstance(model, str) else int(model)
        self.n_vars = int(N_VARS[self.model])
        self.n_lin = int(N_LIN[self.model])
        self.s = int(spatial_window)
        self.weight_thresh = float(weight_thresh)
        self.d_min = float(d_min)
        self.n_iter = int(n_iter)
        self.t_decay_first = float(t_decay_first)
        self.prior = np.full(self.n_vars + 1, float(motion_prior))
        self.prior[-1] = float(lambda_prior)
        self.reset()

    def reset(self):
        H, W = self.calib.height, self.calib.width
        self.ctx_t = np.full((2, H, W), -1.0)     # SAE per polarity (seconds)
        self.ctx_w = np.zeros((2, H, W))          # neighbour weights
        self.inv_depth = np.ones((H, W))          # inverse-depth map (up to scale)
        self.theta = np.zeros(self.n_vars + 1)    # [motion..., lambda]
        self.decay_state = make_decay_state(self.t_decay_first)

    def process(self, ev: PreparedEvents, start=0, stop=None):
        import time
        stop = len(ev) if stop is None else stop
        n = stop - start
        out_theta = np.zeros((n, self.n_vars))
        out_rho = np.zeros(n)
        out_vx = np.zeros(n)
        out_vy = np.zeros(n)
        out_decay = np.zeros(n)
        c = self.calib
        t0 = time.perf_counter()
        _run(self.model, self.n_vars, self.n_lin, self.s, self.weight_thresh,
             self.d_min, self.n_iter, c.fx, c.fy, c.cx, c.cy, c.rect_map,
             self.ctx_t, self.ctx_w, self.inv_depth, self.theta, self.prior,
             self.decay_state, ev.t[start:stop], ev.x[start:stop], ev.y[start:stop],
             ev.xr[start:stop], ev.yr[start:stop], ev.p[start:stop],
             out_theta, out_rho, out_vx, out_vy, out_decay)
        runtime = time.perf_counter() - t0
        return EstimatorOutput(out_theta, out_rho, out_vx, out_vy, out_decay, runtime)
