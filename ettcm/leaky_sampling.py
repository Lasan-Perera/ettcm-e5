"""Spatial down-sampling by a leaky-firing counter (official `leaky_sampling.hpp`).

Each down-sampled cell (x // wf, y // hf), per polarity, counts incoming events.
When the count reaches  wf * hf  the cell fires one event and subtracts wf * hf.
With wf = hf = 1 every event passes unchanged (the default, used for Table 2).
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _leaky_sample(x, y, p, width, height, wf, hf, factor):
    keep = np.zeros(x.shape[0], np.bool_)
    xs = np.empty(x.shape[0], np.int32)
    ys = np.empty(x.shape[0], np.int32)
    counter = np.zeros((2, height, width), np.float64)
    for i in range(x.shape[0]):
        cx = np.int32(x[i] / wf)   # truncation, as uint16 conversion in C++
        cy = np.int32(y[i] / hf)
        xs[i] = cx
        ys[i] = cy
        c = p[i]
        counter[c, cy, cx] += 1.0
        if counter[c, cy, cx] >= factor:
            counter[c, cy, cx] -= factor
            keep[i] = True
    return keep, xs, ys


def leaky_sample(events, width_sampling=1.0, height_sampling=1.0):
    """Return (keep_mask, x_sampled, y_sampled) for an `Events` container."""
    width = int(np.ceil(events.width / width_sampling))
    height = int(np.ceil(events.height / height_sampling))
    if width_sampling == 1.0 and height_sampling == 1.0:
        return (np.ones(len(events), np.bool_), events.x.astype(np.int32),
                events.y.astype(np.int32))
    return _leaky_sample(events.x, events.y, events.p, width, height,
                         float(width_sampling), float(height_sampling),
                         float(width_sampling * height_sampling))
