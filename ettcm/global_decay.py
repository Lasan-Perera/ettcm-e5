"""Global event-activity decay (paper Sec. 3.5, Eq. 11; ref. [31], CVPR 2023).

The estimator needs to know "how old is old" for a past event. Instead of a
fixed time window, it tracks the global event activity a(t) and weighs a past
event at time t_j by

    w_j(t) = 1 / (1 + a(t) * (t - t_j))                          (Eq. 11)

a(t) is the n_decay variable below: a hyperbolically-decayed event count,
updated per event (t in microseconds, a in events per second):

    decay   = 1 / (1e-6 * (t - t_prev) * a + 1)
    a       = decay * a + 1
    t_decay = decay * t_decay + (t - t_prev)       (bookkeeping, gives the rate)

State vector layout (float64[5]):  [t_prev_us, decay, a, t_decay_us, rate]
"""

import numpy as np
from numba import njit

T_PREV, DECAY, ACTIVITY, T_DECAY, RATE = 0, 1, 2, 3, 4


def make_decay_state(t_decay_first=10000.0):
    s = np.zeros(5, np.float64)
    s[DECAY] = 1.0
    s[T_DECAY] = t_decay_first
    return s


@njit(cache=True, inline="always")
def update_decay(state, t_us):
    """Update the global decay with one event; returns this event's `decay`."""
    decay = 1.0
    dt = t_us - state[T_PREV] if t_us > state[T_PREV] else 0.0
    if dt > 0.0:
        decay = 1.0 / (1e-6 * dt * state[ACTIVITY] + 1.0)
        state[ACTIVITY] *= decay
        state[T_DECAY] = decay * state[T_DECAY] + dt
        state[T_PREV] = t_us
    state[ACTIVITY] += 1.0
    state[RATE] = state[ACTIVITY] / state[T_DECAY]
    state[DECAY] = decay
    return decay
