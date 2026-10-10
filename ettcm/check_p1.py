"""P1 sanity checks for synthetic_mm (exact tests, no estimator in the loop).

1. Static scene (camera and objects still) -> zero events.
2. Renderer: brightness constancy along the analytic motion.
   Track surface points exactly from t to t+dt; L must be unchanged (|dL| << C),
   and the linear flow (Eq. 9) must match the exact displacement.
3. Event step: at any pixel, consecutive events j, j+1 of the same surface satisfy
   L(x, t_{j+1}) - L(x, t_j) = p_{j+1} * C  (L analytic). Error << C.
   2 + 3 together validate render -> events -> flow_gt.
4. Object pixel fraction at t=0 matches the requested fraction.
5. Object FOE where theory says: x = cx + f*nu_x/nu_z.

Note: a patch-wise contrast-maximisation flow check was tried and dropped:
on dense band-limited texture it underestimates |v| (best scale 0.2-0.8 of GT)
even though tests 2 and 3 show the data is exact. It validates CM, not the data.
"""
import numpy as np
from ettcm.synthetic_mm import Camera, Scene, Surface, simulate, make_scenario

SCN = ["S0", "S1", "Spar", "S2", "S3", "S4"]


def L_surface(sc, k, x, y, t):
    """Analytic log-intensity of surface k seen at pixel (x, y), time t."""
    c, n, Z = sc.cam, sc.nu_rel[k], sc.Z(k, t)
    return sc.surfaces[k].logI((x - c.cx) / c.f * Z + n[0] * t, (y - c.cy) / c.f * Z + n[1] * t)


def check_render(sc, k, rng, t0=0.2, dt=0.01, n=2000):
    c, nu = sc.cam, sc.nu_rel[k]
    L0, lab0 = sc.render(t0)
    L1, _ = sc.render(t0 + dt)
    ys, xs = np.nonzero(lab0 == k)
    j = rng.choice(xs.size, min(n, xs.size), replace=False)
    x, y = xs[j] + 0.0, ys[j] + 0.0
    Z0, Z1 = sc.Z(k, t0), sc.Z(k, t0 + dt)
    X = (x - c.cx) / c.f * Z0 + nu[0] * t0
    Y = (y - c.cy) / c.f * Z0 + nu[1] * t0
    x1 = c.cx + c.f * (X - nu[0] * (t0 + dt)) / Z1
    y1 = c.cy + c.f * (Y - nu[1] * (t0 + dt)) / Z1
    # sample the RENDERED frame at t0+dt (cubic); skip points that left surface k
    from scipy.ndimage import map_coordinates
    _, lab1 = sc.render(t0 + dt)
    xi, yi = np.clip(np.round(x1).astype(int), 0, c.W - 1), np.clip(np.round(y1).astype(int), 0, c.H - 1)
    keep = lab1[yi, xi] == k
    dL = np.abs(map_coordinates(L1, [y1[keep], x1[keep]], order=3) - L0[ys[j], xs[j]][keep])
    v = sc.flow(k, x, y, t0)
    lin = np.hypot(x + v[:, 0] * dt - x1, y + v[:, 1] * dt - y1)
    disp = np.hypot(x1 - x, y1 - y)
    return np.median(dL), np.median(lin / np.maximum(disp, 1e-9))


def check_events(sc, ev, k, C, rng, n=20000):
    pid = ev["y"].astype(np.int64) * sc.cam.W + ev["x"]
    o = np.lexsort((ev["t"], pid))
    P, T, X, Y = pid[o], ev["t"][o], ev["x"][o] + 0.0, ev["y"][o] + 0.0
    p, lab, bnd = ev["p"][o], ev["label"][o], ev["boundary"][o]
    ok = (P[1:] == P[:-1]) & (lab[1:] == k) & (lab[:-1] == k) & ~bnd[1:] & ~bnd[:-1]
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return np.nan, np.nan, 0
    idx = rng.choice(idx, min(n, idx.size), replace=False)
    err = np.abs(L_surface(sc, k, X[idx + 1], Y[idx + 1], T[idx + 1])
                 - L_surface(sc, k, X[idx], Y[idx], T[idx]) - p[idx + 1] * C)
    return np.median(err), np.percentile(err, 99), idx.size


def main(T=0.3, C=0.2):
    rng = np.random.default_rng(0)
    cam = Camera()
    ok = True

    ev = simulate(Scene(Camera(nu=(0, 0, 0)), [Surface(6.0, seed=1),
                  Surface(3.0, extent=(-0.3, 0.3, -0.3, 0.3), seed=2)]), 0.1, C=C)
    print(f"[1] static scene events: {ev['t'].size}  -> {'OK' if ev['t'].size == 0 else 'FAIL'}")
    ok &= ev["t"].size == 0

    print(f"[2,3] per surface (C={C}); summary stats over T={T} s")
    print(f"    {'scn':5s} {'k':>2s} {'events':>9s} {'ev share':>8s} {'bnd %':>5s} {'med |v|':>7s} "
          f"{'mu(0)':>6s} | {'rend |dL|':>9s} {'lin/disp':>8s} | {'ev med|e|':>9s} {'ev p99|e|':>9s}")
    for name in SCN:
        sc = make_scenario(name, 0.15)
        ev = simulate(sc, T, C=C)
        for k in range(len(sc.surfaces)):
            m = ev["label"] == k
            dL, lin = check_render(sc, k, rng)
            em, e99, _ = check_events(sc, ev, k, C, rng)
            sp = np.median(np.linalg.norm(ev["flow_gt"][m], axis=1))
            print(f"    {name:5s} {k:2d} {m.sum():9d} {m.mean():8.3f} {100 * ev['boundary'][m].mean():5.1f} "
                  f"{sp:7.1f} {sc.mu(k, 0.0):6.3f} | {dL:9.1e} {lin:8.1e} | {em:9.1e} {e99:9.1e}")
            ok &= dL < 1e-2 * C and lin < 0.02 and e99 < 0.05 * C

    for fr in (0.05, 0.15, 0.30):
        ev = simulate(make_scenario("S1", fr), 0.005, C=C)
        got = ev["mask_frac"][0, 1]
        print(f"[4] requested frac {fr:.2f} -> mask frac at t=0 {got:.3f}")
        ok &= abs(got - fr) < 0.01

    sc = make_scenario("S2")
    n = sc.nu_rel[1]
    foe = cam.cx + cam.f * n[0] / n[2]
    v = sc.flow(1, np.array([foe]), np.array([cam.cy]), 0.0)[0]
    print(f"[5] S2 object FOE x = {foe:.1f} px (bg FOE {cam.cx}), flow there {v}")
    ok &= np.allclose(v, 0, atol=1e-9)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
