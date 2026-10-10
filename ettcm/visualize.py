"""Images like paper Figs. 4-6: accumulated events, per-event flow, TTCM."""

import numpy as np


def accumulate_events(x, y, p, width, height):
    img = np.full((height, width), 0.5)
    np.add.at(img, (y, x), np.where(p > 0, 0.1, -0.1))
    return np.clip(img, 0.0, 1.0)


def flow_image(x, y, vx, vy, width, height, max_mag=None):
    """Colour-wheel flow image (hue = direction, value = magnitude); last event wins."""
    import matplotlib.colors as mcolors
    hsv = np.zeros((height, width, 3))
    mag = np.hypot(vx, vy)
    max_mag = max_mag or (np.percentile(mag, 95) + 1e-9)
    hsv[y, x, 0] = (np.arctan2(vy, vx) + np.pi) / (2 * np.pi)
    hsv[y, x, 1] = 1.0
    hsv[y, x, 2] = np.clip(mag / max_mag, 0.0, 1.0)
    return mcolors.hsv_to_rgb(hsv)


def ttc_map(x, y, tau, width, height):
    """Per-pixel TTC map (last event wins); NaN where no estimate."""
    m = np.full((height, width), np.nan)
    ok = np.isfinite(tau) & (tau > 0)
    m[y[ok], x[ok]] = tau[ok]
    return m


def save_panel(path, events_xyp, flow_rgb, ttcm, width, height, tau_range=None,
               title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    x, y, p = events_xyp
    if tau_range is None:  # paper uses 1-10 s; default to the data's 5-95 % range
        v = ttcm[np.isfinite(ttcm)]
        lo, hi = (np.percentile(v, [5, 95]) if v.size else (1.0, 10.0))
        tau_range = (max(lo, 1e-3), max(hi, lo * 1.5))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].imshow(accumulate_events(x, y, p, width, height), cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Accumulated events")
    ax[1].imshow(flow_rgb)
    ax[1].set_title("Optical flow")
    bg = np.zeros((height, width))
    ax[2].imshow(bg, cmap="gray", vmin=0, vmax=1)
    im = ax[2].imshow(ttcm, cmap="jet_r", norm=LogNorm(*tau_range))
    ax[2].set_title("TTCM (s)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
