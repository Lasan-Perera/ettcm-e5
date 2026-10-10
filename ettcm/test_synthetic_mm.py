"""Fast pytest guards for synthetic_mm (full checks: python check_p1.py)."""
import numpy as np
from ettcm.synthetic_mm import Camera, Scene, Surface, simulate, make_scenario
from ettcm.check_p1 import check_events, check_render


def test_static_scene_no_events():
    sc = Scene(Camera(nu=(0, 0, 0)), [Surface(6.0, seed=1), Surface(3.0, extent=(-.3, .3, -.3, .3), seed=2)])
    assert simulate(sc, 0.05)["t"].size == 0


def test_event_crossings_exact_S2():
    sc = make_scenario("S2", 0.15)
    ev = simulate(sc, 0.08)
    rng = np.random.default_rng(0)
    for k in range(2):
        _, e99, n = check_events(sc, ev, k, 0.2, rng, n=5000)
        assert n > 1000 and e99 < 0.01


def test_render_brightness_constancy():
    sc = make_scenario("S2", 0.15)
    dL, lin = check_render(sc, 1, np.random.default_rng(0), t0=0.05)
    assert dL < 2e-3 and lin < 0.02


def test_gt_definition():
    sc = make_scenario("S4", 0.15)
    assert np.isclose(sc.mu(0, 0), 1 / 6) and np.isclose(sc.mu(1, 0), 2 / 3) and np.isclose(sc.mu(2, 0), -0.25)


def test_mask_fraction():
    ev = simulate(make_scenario("S1", 0.15), 0.003)
    assert abs(ev["mask_frac"][0, 1] - 0.15) < 0.01
