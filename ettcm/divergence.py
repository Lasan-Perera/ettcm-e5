"""Global divergence from per-event estimates + REE evaluation (paper Sec. 4.1,
Table 2; official `src/global_divergence.hpp`).

Global divergence = decay-weighted running mean of per-event divergences:
    num <- decay_i * num + mu_i ,   den <- decay_i * den + 1 ,   mu_hat = num / den
with mu_i = -rho_i * nu_z (only events whose rho_i > 0 were estimated).

REE at each ground-truth timestamp (paper Eq. 12):
    REE = 100 * mean_k |mu_hat(t_k) - mu_gt(t_k)| / mu_gt(t_k)
Evaluation protocol of the official code: the first GT line only arms the
evaluator; afterwards, the first estimated event with t >= t_k is used for t_k,
at most one GT line is consumed per event, and the run stops at the last line.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def global_divergence(mu, rho, decay):
    """Running global divergence after every event (NaN before the first)."""
    n = mu.shape[0]
    out = np.full(n, np.nan)
    num = 0.0
    den = 0.0
    for i in range(n):
        if rho[i] > 0.0:
            num = decay[i] * num + mu[i]
            den = decay[i] * den + 1.0
        if den > 0.0:
            out[i] = num / den
    return out


@njit(cache=True)
def _evaluate(t_ev, mu, rho, decay, t_gt, mu_gt):
    num = 0.0
    den = 0.0
    k = 0                 # next GT line to read
    t_next = 0.0          # 0 = "not armed" (as in the official code)
    gt_next = 0.0
    n_gt = t_gt.shape[0]
    errs = np.zeros(n_gt)
    est = np.zeros(n_gt)
    used_t = np.zeros(n_gt)
    m = 0
    for i in range(t_ev.shape[0]):
        if rho[i] <= 0.0:
            continue
        num = decay[i] * num + mu[i]
        den = decay[i] * den + 1.0
        if t_next == 0.0:
            if k >= n_gt:
                break
            gt_next = mu_gt[k]
            t_next = t_gt[k]
            k += 1
        elif t_next <= t_ev[i]:
            div = num / den
            errs[m] = abs(div - gt_next) / gt_next
            est[m] = div
            used_t[m] = t_next
            m += 1
            if k >= n_gt:
                break
            gt_next = mu_gt[k]
            t_next = t_gt[k]
            k += 1
    return errs[:m], est[:m], used_t[:m]


def load_ground_truth(divergence_path, timestamps_path):
    def tokens(path):  # whitespace-separated values, as the C++ `fin >> v`
        with open(path) as f:
            return np.array([float(v) for v in f.read().split()], np.float64)

    mu_gt = tokens(divergence_path)
    t_gt = tokens(timestamps_path)
    n = min(mu_gt.size, t_gt.size)
    return t_gt[:n], mu_gt[:n]


def evaluate_ree(t_events_us, mu, rho, decay, t_gt_us, mu_gt):
    """Returns (REE %, per-timestamp relative errors, estimates, timestamps)."""
    errs, est, used_t = _evaluate(np.asarray(t_events_us, np.float64), mu, rho, decay,
                                  np.asarray(t_gt_us, np.float64),
                                  np.asarray(mu_gt, np.float64))
    ree = 100.0 * errs.mean() if errs.size else float("nan")
    return ree, errs, est, used_t
