"""Synthetic event data with exact ground truth, in the VL dataset layout.

Purpose: test the whole pipeline before (and alongside) the real VL data, and
later build controlled multi-motion scenes for E5.

Scene: a camera moving with constant body-frame velocity (nu, omega) (paper
convention, camera frame, nu_z > 0 = approaching) in front of a textured plane
n.P = D that is fronto-parallel (tilt = 0) or tilted about the camera x-axis.
omega = 0 (default) is pure translation; omega = (0, w_y, 0) with nu = (0, 0, nu_z)
is the Driving model's motion (forward + yaw).
Camera pose (world <- camera), constant body twist, closed form (SE(3) exp):
    R(t) = exp(t [omega]x),   c(t) = V(t) nu,
    V(t) = t I + (1 - cos th)/|w| K + (t - sin th/|w|) K^2,  K = [w/|w|]x, th = |w| t
so that a static point P (camera frame) moves as dP/dt = -nu - omega x P.
Rendering: per pixel, cast a ray, intersect the plane, read a smooth analytic
texture. Events: idealised DVS model, an event every time the log intensity at
a pixel moves by the contrast threshold C since its last event; timestamps are
linearly interpolated between rendered frames.
Ground truth: per-pixel divergence mu = nu_z / Z (Eq. 1, nu_z in the camera
frame, constant here); the global GT is its image mean, written every
`gt_period` seconds, like VL's divergence.txt.
"""

import os

import numpy as np

from .calibration import write_calibration_file
from .event_stream import Events, write_es


class Texture:
    def __init__(self, rng, n_waves=24, n_blobs=60, extent=4.0):
        k = rng.uniform(2 * np.pi / 0.25, 2 * np.pi / 0.03, n_waves)
        ang = rng.uniform(0, np.pi, n_waves)
        self.kx, self.ky = k * np.cos(ang), k * np.sin(ang)
        self.phase = rng.uniform(0, 2 * np.pi, n_waves)
        self.amp = rng.uniform(0.5, 1.0, n_waves) / n_waves * 2.5
        self.bx = rng.uniform(-extent, extent, n_blobs)
        self.by = rng.uniform(-extent, extent, n_blobs)
        self.bs = rng.uniform(0.03, 0.12, n_blobs)
        self.ba = rng.choice([-0.4, 0.4], n_blobs)

    def __call__(self, u, v):
        val = np.zeros_like(u)
        for kx, ky, ph, a in zip(self.kx, self.ky, self.phase, self.amp):
            val += a * np.sin(kx * u + ky * v + ph)
        for bx, by, bs, ba in zip(self.bx, self.by, self.bs, self.ba):
            val += ba * np.exp(-((u - bx) ** 2 + (v - by) ** 2) / (2 * bs * bs))
        return np.clip(0.5 + 0.35 * np.tanh(val), 0.05, 0.95)


def camera_pose(t, nu, omega):
    """World <- camera rotation R and centre c at time t (world = camera at t=0)."""
    w = np.linalg.norm(omega)
    if w == 0.0:
        return None, nu * t
    k = np.asarray(omega, float) / w
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    th = w * t
    R = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K
    V = t * np.eye(3) + (1.0 - np.cos(th)) / w * K + (t - np.sin(th) / w) * K @ K
    return R, V @ nu


def render(t, nu, plane_n, plane_d, tex, e1, e2, rays, omega=None):
    """Log-intensity image and depth map at time t."""
    R, c = camera_pose(t, nu, np.zeros(3) if omega is None else omega)
    if R is not None:
        rays = rays @ R.T                         # camera rays -> world directions
    lam = (plane_d - plane_n @ c) / (rays @ plane_n)   # ray length (d_z = 1 -> depth)
    pts = c[None, None, :] + lam[..., None] * rays
    u = pts @ e1
    v = pts @ e2
    return np.log(tex(u, v)), lam


def generate(out_dir, width=160, height=120, f=150.0, nu=(0.0, 0.0, 0.5),
             z0=3.0, tilt_deg=0.0, duration=3.0, frame_dt=1e-3, contrast=0.15,
             gt_period=0.1, seed=0, noise_rate_hz=0.0, omega=(0.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    nu = np.asarray(nu, float)
    omega = np.asarray(omega, float)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    tilt = np.radians(tilt_deg)
    plane_n = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
    plane_d = z0 * np.cos(tilt)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(plane_n, e1)
    tex = Texture(rng)
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(xs - cx) / f, (ys - cy) / f, np.ones_like(xs, float)], -1)

    L_prev, _ = render(0.0, nu, plane_n, plane_d, tex, e1, e2, rays, omega)
    L_ref = L_prev.copy()
    chunks_t, chunks_x, chunks_y, chunks_p = [], [], [], []
    gt_t, gt_mu = [], []
    next_gt = gt_period
    n_frames = int(round(duration / frame_dt))
    for i in range(1, n_frames + 1):
        t = i * frame_dt
        L, depth = render(t, nu, plane_n, plane_d, tex, e1, e2, rays, omega)
        diff = L - L_ref
        n_cross = np.floor(np.abs(diff) / contrast).astype(int)
        yy, xx = np.nonzero(n_cross)
        for k in range(1, n_cross.max() + 1 if n_cross.size else 1):
            sel = n_cross[yy, xx] >= k
            py, px = yy[sel], xx[sel]
            sgn = np.sign(diff[py, px])
            level = L_ref[py, px] + sgn * k * contrast
            span = L[py, px] - L_prev[py, px]
            frac = np.clip((level - L_prev[py, px]) / np.where(span == 0, 1e-12, span), 0, 1)
            chunks_t.append(t - frame_dt + frac * frame_dt)
            chunks_x.append(px)
            chunks_y.append(py)
            chunks_p.append((sgn > 0).astype(np.uint8))
        L_ref[yy, xx] += np.sign(diff[yy, xx]) * n_cross[yy, xx] * contrast
        L_prev = L
        if t + 1e-12 >= next_gt:
            gt_t.append(t)
            gt_mu.append(float(np.mean(nu[2] / depth)))
            next_gt += gt_period

    t_all = np.concatenate(chunks_t)
    x_all = np.concatenate(chunks_x)
    y_all = np.concatenate(chunks_y)
    p_all = np.concatenate(chunks_p)
    if noise_rate_hz > 0:  # uniform background-activity noise
        n_noise = rng.poisson(noise_rate_hz * duration * width * height)
        t_all = np.concatenate([t_all, rng.uniform(0, duration, n_noise)])
        x_all = np.concatenate([x_all, rng.integers(0, width, n_noise)])
        y_all = np.concatenate([y_all, rng.integers(0, height, n_noise)])
        p_all = np.concatenate([p_all, rng.integers(0, 2, n_noise).astype(np.uint8)])
    t_us = np.round(t_all * 1e6).astype(np.int64)
    order = np.argsort(t_us, kind="stable")
    ev = Events(t_us[order], x_all[order].astype(np.int32), y_all[order].astype(np.int32),
                p_all[order], width, height)
    write_es(os.path.join(out_dir, "events.es"), ev)
    write_calibration_file(os.path.join(out_dir, "calib.txt"), K, np.zeros(5), width, height)
    np.savetxt(os.path.join(out_dir, "divergence.txt"), np.array(gt_mu), fmt="%.8f")
    np.savetxt(os.path.join(out_dir, "timestamps.txt"),
               np.round(np.array(gt_t) * 1e6).astype(np.int64), fmt="%d")
    return ev, np.array(gt_t), np.array(gt_mu)
