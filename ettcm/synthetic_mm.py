"""Multi-motion synthetic event generator (P1 of ETTCM -> E5).

Scene: K fronto-parallel textured planes (index 0 = infinite background,
1.. = finite objects) seen by a translating pinhole event camera.

Conventions (paper, NOT official code -- see C1: theta_code = -theta_paper):
  camera frame x right, y down, z forward.
  nu_rel,k = nu_cam - V_k   (camera velocity relative to surface k)
  point on surface k:  P(t) = P(0) - nu_rel,k * t   ->  Z_k(t) = Z0 - nu_rel_z * t
  flow (Eq. 9, translation):  v = (1/Z) [ -f nu_x + (x-cx) nu_z ,  -f nu_y + (y-cy) nu_z ]
  divergence  mu_k = nu_rel_z / Z_k(t) = 1/tau_k        (Eq. 1)

Events: ESIM-style. log I rendered every sub-step (<= max_px_step px of motion),
linear interpolation of log I in time, one event per crossing of +-C.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


# ----------------------------------------------------------------------------- scene

@dataclass
class Camera:
    W: int = 346
    H: int = 260
    f: float = 200.0
    cx: float = 172.5
    cy: float = 129.5
    nu: tuple = (0.0, 0.0, 1.0)      # camera velocity [m/s], camera frame


@dataclass
class Surface:
    Z0: float                        # depth at t=0 [m]
    V: tuple = (0.0, 0.0, 0.0)       # surface velocity [m/s], camera frame
    extent: tuple | None = None      # (X0, X1, Y0, Y1) in surface coords [m]; None = infinite
    seed: int = 0
    texture_px: float = 8.0          # dominant texture wavelength in pixels at t=0
    n_waves: int = 24
    contrast: float = 0.5            # std of log I (natural-scene-like)
    # filled by Scene
    _k: np.ndarray = field(default=None, repr=False)
    _phi: np.ndarray = field(default=None, repr=False)

    def build_texture(self, f: float):
        """Band-limited random texture: sum of plane waves, |k| in [0.7,1.4]/lambda."""
        rng = np.random.default_rng(self.seed)
        lam = self.texture_px * self.Z0 / f                 # wavelength [m]
        mag = rng.uniform(0.7, 1.4, self.n_waves) / lam      # cycles / m
        ang = rng.uniform(0, np.pi, self.n_waves)
        self._k = np.stack([mag * np.cos(ang), mag * np.sin(ang)], 1)
        self._phi = rng.uniform(0, 2 * np.pi, self.n_waves)

    def logI(self, Xs, Ys):
        # phase in float64 (large coords x large k), cos in float32 for speed
        arg = 2 * np.pi * (Xs[..., None] * self._k[:, 0] + Ys[..., None] * self._k[:, 1]) + self._phi
        arg = np.mod(arg, 2 * np.pi).astype(np.float32)
        return self.contrast * np.sqrt(2.0 / self.n_waves) * np.cos(arg).sum(-1, dtype=np.float64)


class Scene:
    def __init__(self, cam: Camera, surfaces: list[Surface]):
        self.cam, self.surfaces = cam, surfaces
        ys, xs = np.mgrid[0:cam.H, 0:cam.W].astype(np.float64)
        self.xn, self.yn = (xs - cam.cx) / cam.f, (ys - cam.cy) / cam.f   # normalised ray
        self.nu_rel = [np.asarray(cam.nu, float) - np.asarray(s.V, float) for s in surfaces]
        for s in surfaces:
            s.build_texture(cam.f)

    # -- analytic GT ----------------------------------------------------------
    def Z(self, k, t):
        return self.surfaces[k].Z0 - self.nu_rel[k][2] * t

    def mu(self, k, t):
        return self.nu_rel[k][2] / self.Z(k, t)

    def flow(self, k, x, y, t):
        """Analytic image velocity [px/s] of surface k at pixel (x, y), time t (Eq. 9)."""
        c, n, Z = self.cam, self.nu_rel[k], self.Z(k, t)
        return np.stack([(-c.f * n[0] + (x - c.cx) * n[2]) / Z,
                         (-c.f * n[1] + (y - c.cy) * n[2]) / Z], -1)

    def max_px_speed(self, t):
        c = self.cam
        cx = np.array([0, c.W - 1, 0, c.W - 1], float)
        cy = np.array([0, 0, c.H - 1, c.H - 1], float)
        return max(np.linalg.norm(self.flow(k, cx, cy, t), axis=1).max()
                   for k in range(len(self.surfaces)))

    # -- rendering --------------------------------------------------------------
    def render(self, t):
        """z-buffered log-intensity image and label map at time t."""
        H, W = self.cam.H, self.cam.W
        zbuf = np.full((H, W), np.inf)
        L = np.zeros((H, W))
        lab = np.full((H, W), -1, np.int8)
        for k, s in enumerate(self.surfaces):
            Z = self.Z(k, t)
            if Z <= 0:
                continue
            n = self.nu_rel[k]
            Xs = self.xn * Z + n[0] * t        # surface coords of the point seen by the ray
            Ys = self.yn * Z + n[1] * t
            m = Z < zbuf
            if s.extent is not None:
                X0, X1, Y0, Y1 = s.extent
                m &= (Xs >= X0) & (Xs <= X1) & (Ys >= Y0) & (Ys <= Y1)
            if not m.any():
                continue
            zbuf[m] = Z
            L[m] = s.logI(Xs[m], Ys[m])
            lab[m] = k
        return L, lab

    def check_validity(self, T):
        """Raise if any surface reaches the camera or the texture aliases within [0, T]."""
        for k, s in enumerate(self.surfaces):
            for t in (0.0, T):
                Z = self.Z(k, t)
                if Z < 0.2:
                    raise ValueError(f"surface {k}: Z={Z:.3f} m at t={t} (too close / behind)")
                fmax = np.linalg.norm(s._k, axis=1).max() * Z / self.cam.f   # cycles / px
                if fmax > 0.35:
                    raise ValueError(f"surface {k}: texture {fmax:.2f} cyc/px at t={t} (aliasing)")


def _boundary(lab):
    """True where any 8-neighbour has a different label."""
    p = np.pad(lab, 1, mode="edge")
    b = np.zeros(lab.shape, bool)
    H, W = lab.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                b |= p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] != lab
    return b


# ----------------------------------------------------------------------------- events

def simulate(scene: Scene, T: float, C: float = 0.2, max_px_step: float = 0.25,
             dt_max: float = 1e-3, gt_dt: float = 0.01, mask_dt: float = 0.05):
    """Generate events and ground truth over [0, T] seconds.

    Returns dict:
      t [s], x, y, p (+-1), label (surface id), boundary (bool),
      mu_gt [1/s], flow_gt [px/s] (N, 2) per event,
      gt_t, gt_mu (n_gt, K),
      mask_t, masks (n_mask, H, W) label images, mask_frac (n_mask, K), t_us.
    """
    scene.check_validity(T)
    K = len(scene.surfaces)
    t0 = 0.0
    L0, lab0 = scene.render(0.0)
    b0 = _boundary(lab0)
    ref = L0.copy()
    out = {k: [] for k in ("t", "x", "y", "p", "label", "boundary")}
    gt_t = np.arange(0.0, T + 1e-12, gt_dt)
    mask_t = np.arange(0.0, T + 1e-12, mask_dt)
    masks, mi = [], 0

    while t0 < T:
        dt = min(dt_max, max_px_step / max(scene.max_px_speed(t0), 1e-9), T - t0)
        t1 = t0 + dt
        L1, lab1 = scene.render(t1)
        b1 = _boundary(lab1)

        d = L1 - ref
        n = np.floor(np.abs(d) / C).astype(np.int64)
        iy, ix = np.nonzero(n)
        if iy.size:
            nn = n[iy, ix]
            s = np.sign(d[iy, ix])
            # crossing index k = 1..n for each pixel, levels ref + s*k*C
            rep = np.repeat(np.arange(iy.size), nn)
            kk = np.arange(rep.size) - np.repeat(np.cumsum(nn) - nn, nn) + 1
            ey, ex, es = iy[rep], ix[rep], s[rep]
            level = ref[ey, ex] + es * kk * C
            Lp, Ln = L0[ey, ex], L1[ey, ex]
            frac = np.clip((level - Lp) / (Ln - Lp), 0.0, 1.0)
            out["t"].append(t0 + frac * dt)
            out["x"].append(ex.astype(np.int16))
            out["y"].append(ey.astype(np.int16))
            out["p"].append(es.astype(np.int8))
            out["label"].append(lab1[ey, ex])
            out["boundary"].append(b0[ey, ex] | b1[ey, ex] | (lab0[ey, ex] != lab1[ey, ex]))
            ref[iy, ix] += s * nn * C

        while mi < mask_t.size and mask_t[mi] <= t1 + 1e-12:
            masks.append(lab1 if abs(mask_t[mi] - t1) < abs(mask_t[mi] - t0) else lab0)
            mi += 1
        t0, L0, lab0, b0 = t1, L1, lab1, b1

    ev = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    order = np.argsort(ev["t"], kind="stable")
    ev = {k: v[order] for k, v in ev.items()}

    # per-event analytic GT from the surface that generated the event
    mu_gt = np.full(ev["t"].size, np.nan)
    flow_gt = np.full((ev["t"].size, 2), np.nan)
    for k in range(K):
        m = ev["label"] == k
        mu_gt[m] = scene.mu(k, ev["t"][m])
        flow_gt[m] = scene.flow(k, ev["x"][m].astype(float), ev["y"][m].astype(float), ev["t"][m])
    ev["mu_gt"], ev["flow_gt"] = mu_gt, flow_gt

    # per-object time series
    ev["gt_t"] = gt_t
    ev["gt_mu"] = np.stack([scene.mu(k, gt_t) for k in range(K)], 1)
    ev["mask_t"] = mask_t[:len(masks)]
    ev["masks"] = np.stack(masks).astype(np.int8)
    npx = scene.cam.W * scene.cam.H
    ev["mask_frac"] = np.stack([(ev["masks"] == k).reshape(len(masks), -1).sum(1) / npx
                                for k in range(K)], 1)
    ev["t_us"] = np.round(ev["t"] * 1e6).astype(np.int64)
    return ev


def save(ev: dict, path_prefix: str, scene: Scene):
    """<prefix>.npz with everything; <prefix>_gt_obj<k>.csv  (t [s], mu [1/s]) per surface."""
    np.savez_compressed(path_prefix + ".npz", **ev)
    for k in range(ev["gt_mu"].shape[1]):
        np.savetxt(f"{path_prefix}_gt_obj{k}.csv", np.c_[ev["gt_t"], ev["gt_mu"][:, k]],
                   delimiter=",", header="t_s,mu_per_s", comments="", fmt="%.6f")


# ----------------------------------------------------------------------------- scenarios

def _object(cam: Camera, Z0, V, frac, centre_px, seed):
    """Square object covering `frac` of the image at t=0, centred at pixel centre_px."""
    side_m = np.sqrt(frac * cam.W * cam.H) * Z0 / cam.f
    Xc = (centre_px[0] - cam.cx) * Z0 / cam.f
    Yc = (centre_px[1] - cam.cy) * Z0 / cam.f
    return Surface(Z0=Z0, V=V, seed=seed,
                   extent=(Xc - side_m / 2, Xc + side_m / 2, Yc - side_m / 2, Yc + side_m / 2))


def make_scenario(name: str, frac: float = 0.15, speed: float = 1.0, cam: Camera | None = None):
    """Scenarios (camera nu = speed*(0,0,1) m/s, background Z0 = 6 m -> tau_bg(0) = 6/speed s).
    `speed` scales camera and object velocities together (pixel speed ~ speed; keep T*speed <= 0.6).

    S0    background only                                 (regression)
    S1    static object, Z0=3                            -> depth discontinuity only
    Spar  object approaching along camera axis, V=(0,0,-1) -> nu_rel || nu_cam  (control)
    S2    object approaching diagonally, V=(0.8,0,-1)    -> nu_rel not || nu_cam (main case)
    S3    object crossing laterally, V=(1,0,0)           -> same mu as static, wrong flow
    S4    S2 object + receding object V=(0,0,1.5)        -> opposite sign of mu
    """
    cam = cam or Camera(nu=(0.0, 0.0, 1.0 * speed))
    bg = Surface(Z0=6.0, seed=1)
    sp = lambda v: tuple(speed * c for c in v)
    W, H = cam.W, cam.H
    objs = {
        "S0": [],
        "S1": [_object(cam, 3.0, sp((0, 0, 0)), frac, (W / 2, H / 2), 2)],
        "Spar": [_object(cam, 3.0, sp((0, 0, -1.0)), frac, (W / 2, H / 2), 2)],
        "S2": [_object(cam, 3.0, sp((0.8, 0, -1.0)), frac, (0.30 * W, H / 2), 2)],
        "S3": [_object(cam, 3.0, sp((1.0, 0, 0)), frac, (0.30 * W, H / 2), 2)],
        "S4": [_object(cam, 3.0, sp((0.8, 0, -1.0)), frac / 2, (0.30 * W, 0.40 * H), 2),
               _object(cam, 2.0, sp((0, 0, 1.5)), frac / 2, (0.72 * W, 0.60 * H), 3)],
    }[name]
    return Scene(cam, [bg] + objs)


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["S0", "S1", "Spar", "S2", "S3", "S4"])
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.05, 0.15, 0.30])
    ap.add_argument("--speeds", nargs="+", type=float, default=[1.0])
    ap.add_argument("--T", type=float, default=0.6)
    ap.add_argument("--C", type=float, default=0.2)
    ap.add_argument("--out", default="data_mm")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.scenarios:
      for spd in a.speeds:
        for fr in ([0.0] if name == "S0" else a.fracs):
            sc = make_scenario(name, fr, spd)
            ev = simulate(sc, a.T / spd, C=a.C)
            tag = (f"{name}" if name == "S0" else f"{name}_f{int(fr * 100):02d}") + f"_v{spd:g}"
            save(ev, os.path.join(a.out, tag), sc)
            ev_share = [np.mean(ev["label"] == k) for k in range(len(sc.surfaces))]
            print(f"{tag:10s} {ev['t'].size:9d} ev  event share per surface "
                  f"{np.round(ev_share, 3)}  mu(0) {np.round(ev['gt_mu'][0], 3)}")
