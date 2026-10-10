"""Global motion models: the B matrices of paper Eq. (9).

Image velocity of a point at centered pixel p = (x - cx, y - cy) with inverse
depth rho, for camera motion theta:

    v = B(p, rho) @ theta

SIGN CONVENTION. The official code (and this file) uses  theta_code = -theta_paper
(both linear and angular). Hence, for every model,

    divergence  mu  = 1 / TTC = -rho * nu_z(code)      (nu_z = theta[N_LIN - 1])
    approaching the scene  <=>  nu_z(code) < 0  <=>  events flow outward.

Models (ids used everywhere in the package):
    SCALING     (0): theta = [nu_z]                       B = rho * [-p]
    DRIVING     (1): theta = [nu_z, omega_y]              B = [[-rho p0, f0 + p0^2/f0],
                                                               [-rho p1, p0 p1 / f0  ]]
                     (paper Sec. 4.2, sign-flipped; yaw column uses f0 only,
                      as official `Driving::b_matrix`)
    TRANSLATION (2): theta = [nu_x, nu_y, nu_z]           B = rho * [[f0,0,-p0],[0,f1,-p1]]
    SIX_DOF     (3): parameterized 6-DOF (official `ParameterizedSixDOF`):
                     theta = [a0, a1, nu_z, w_x, w_y, w_z] with
                     a0 = rho*nu_x + w_y,  a1 = rho*nu_y - w_x
                     (the parts of the rotational flow that are constant over
                     the image are merged with the translational x/y flow).

Each `fill_*` function writes a 2 x N_VARS matrix into `out` (no allocation,
so it is cheap inside the numba event loop).

JACOBIAN of the residual (non-parameterized models, `fill_jac`)
    r(theta, lambda) = dx - dt * B(p, rho) theta,     rho = exp(lambda)
Only the N_LIN linear-velocity columns of B carry rho (rotation columns do not
depend on depth), so
    dr/dtheta  = -dt * B(p, rho)                       (official `jacobian`)
    dr/dlambda = rho * dr/drho = -dt * B_lin(p, rho) nu = J[:, :N_LIN] @ nu
which is the extra column built in `GlobalMotionInverseDepth::operator()`
(`jac.col(NVars) = jac.leftCols<NV>() * motion_vars.head<NV>()`).

SCALE GAUGE (`apply_scale_gauge`, paper Sec. 3.6 / 4.2)
    rho * nu is all the data constrain: (rho, nu) -> (k rho, nu / k) leaves r
    unchanged. After every Gauss-Newton step the code fixes the gauge on the
    linear part nu = theta[:N_LIN]:
      * DRIVING:      |nu_z| = 1 whenever nu_z != 0  (nu_z -> sign(nu_z));
                      with one linear DOF the magnitude is pure gauge, so it is
                      removed completely and only the direction (sign) is kept.
      * other models: |nu| <= 1 (clamp only); nu's direction still carries
                      information when N_LIN = 3.
    lambda is NOT rescaled to compensate (as in the official code).
"""

import math

import numpy as np
from numba import njit

SCALING, DRIVING, TRANSLATION, SIX_DOF = 0, 1, 2, 3
MODEL_NAMES = {"scaling": SCALING, "driving": DRIVING,
               "translation": TRANSLATION, "six_dof": SIX_DOF}
N_VARS = np.array([1, 2, 3, 6], np.int64)  # motion parameters
N_LIN = np.array([1, 1, 3, 3], np.int64)   # how many of them are linear velocity


@njit(cache=True, inline="always")
def fill_b(model, p0, p1, f0, f1, rho, out):
    """B(p, rho): image velocity = out @ theta (official `b_matrix`).
    With rho = 1 this is the official `b_matrix(p, f)` (no inverse depth)."""
    if model == SCALING:
        out[0, 0] = -rho * p0
        out[1, 0] = -rho * p1
    elif model == DRIVING:
        out[0, 0] = -rho * p0
        out[0, 1] = f0 + p0 * p0 / f0
        out[1, 0] = -rho * p1
        out[1, 1] = p0 * p1 / f0
    elif model == TRANSLATION:
        out[0, 0] = rho * f0
        out[0, 1] = 0.0
        out[0, 2] = -rho * p0
        out[1, 0] = 0.0
        out[1, 1] = rho * f1
        out[1, 2] = -rho * p1
    else:  # full (non-parameterized) 6-DOF
        out[0, 0] = rho * f0
        out[0, 1] = 0.0
        out[0, 2] = -rho * p0
        out[0, 3] = -p0 * p1 / f1
        out[0, 4] = f0 + p0 * p0 / f0
        out[0, 5] = -p1 * f0 / f1
        out[1, 0] = 0.0
        out[1, 1] = rho * f1
        out[1, 2] = -rho * p1
        out[1, 3] = -(f1 + p1 * p1 / f1)
        out[1, 4] = p0 * p1 / f0
        out[1, 5] = p0 * f1 / f0


@njit(cache=True, inline="always")
def fill_b_param(p0, p1, f0, f1, rho, out):
    """Parameterized 6-DOF B: velocity = out @ [a0, a1, nu_z, wx, wy, wz]."""
    out[0, 0] = f0
    out[0, 1] = 0.0
    out[0, 2] = -rho * p0
    out[0, 3] = -p0 * p1 / f1
    out[0, 4] = p0 * p0 / f0
    out[0, 5] = -p1 * f0 / f1
    out[1, 0] = 0.0
    out[1, 1] = f1
    out[1, 2] = -rho * p1
    out[1, 3] = -p1 * p1 / f1
    out[1, 4] = p0 * p1 / f0
    out[1, 5] = p0 * f1 / f0


@njit(cache=True, inline="always")
def fill_jac_six_dof(p0, p1, f0, f1, rho, out):
    """Official `ParameterizedSixDOF::jacobian` WITHOUT the -dt factor.

    NOTE (code-vs-math): this is NOT d(residual)/d(theta) of the parameterized
    residual. Columns 3 and 4 keep the full rotational terms (f + p^2/f) and
    columns 0, 1 have no rho. It is reproduced as-is for fidelity; fixing it
    is extension E1 (see the E5 template)."""
    out[0, 0] = f0
    out[0, 1] = 0.0
    out[0, 2] = -rho * p0
    out[0, 3] = -p0 * p1 / f1
    out[0, 4] = f0 + p0 * p0 / f0
    out[0, 5] = -p1 * f0 / f1
    out[1, 0] = 0.0
    out[1, 1] = f1
    out[1, 2] = -rho * p1
    out[1, 3] = -(f1 + p1 * p1 / f1)
    out[1, 4] = p0 * p1 / f0
    out[1, 5] = p0 * f1 / f0


@njit(cache=True, inline="always")
def fill_jac(model, n_vars, n_lin, dt, p0, p1, f0, f1, rho, theta, B, J):
    """2 x (N_VARS + 1) Jacobian d r / d [theta, lambda] for SCALING, DRIVING,
    TRANSLATION (official `jacobian(dt, p, f, rho)` + the lambda column).
    `B` is scratch (2 x n_vars); `J` receives the result."""
    fill_b(model, p0, p1, f0, f1, rho, B)
    j0 = 0.0
    j1 = 0.0
    for k in range(n_vars):
        J[0, k] = -dt * B[0, k]
        J[1, k] = -dt * B[1, k]
    for k in range(n_lin):
        j0 += J[0, k] * theta[k]
        j1 += J[1, k] * theta[k]
    J[0, n_vars] = j0
    J[1, n_vars] = j1


@njit(cache=True, inline="always")
def apply_scale_gauge(model, n_lin, theta):
    """Fix the scale gauge on nu = theta[:n_lin] in place (see module doc).
    Returns the norm of nu before the projection."""
    vn = 0.0
    for k in range(n_lin):
        vn += theta[k] * theta[k]
    vn = math.sqrt(vn)
    if (model == DRIVING and vn > 0.0) or vn > 1.0:
        for k in range(n_lin):
            theta[k] /= vn
    return vn


def jacobian(model, dt, p0, p1, f0, f1, rho, theta):
    """Convenience (non-jitted) 2 x (N_VARS + 1) Jacobian; used in tests."""
    if model == SIX_DOF:
        raise ValueError("6-DOF uses the parameterized residual; see fill_jac_six_dof")
    nv = int(N_VARS[model])
    B = np.zeros((2, nv))
    J = np.zeros((2, nv + 1))
    fill_jac(model, nv, int(N_LIN[model]), dt, p0, p1, f0, f1, rho,
             np.asarray(theta, np.float64), B, J)
    return J


def velocity(model, p0, p1, f0, f1, rho, theta):
    """Convenience (non-jitted) image velocity for one point; used in tests."""
    nv = int(N_VARS[model])
    out = np.zeros((2, nv))
    if model == SIX_DOF:
        fill_b_param(p0, p1, f0, f1, rho, out)
    else:
        fill_b(model, p0, p1, f0, f1, rho, out)
    return out @ np.asarray(theta, np.float64)[:nv]
