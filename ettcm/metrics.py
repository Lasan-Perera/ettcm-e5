"""Evaluation metrics of the paper (Eqs. 12-15).

Flow metrics compare per-event flow estimates m_hat with ground truth m_gt,
both displacements over one GT frame interval:  m = dt_frame * v   (Eq. 13).
"""

import numpy as np


def ree(mu_hat, mu_gt):
    """Relative error of divergence in %, Eq. (12)."""
    mu_hat, mu_gt = np.asarray(mu_hat, float), np.asarray(mu_gt, float)
    return 100.0 * np.abs(mu_hat - mu_gt) / np.abs(mu_gt)


def flow_metrics(m_hat, m_gt, eps=1e-9):
    """m_hat, m_gt: (N, 2) displacements in pixels per GT frame.

    Returns dict with AEE (px), Out (% of AEE > 3 px), AREE (%), AAE (deg)."""
    m_hat = np.asarray(m_hat, float)
    m_gt = np.asarray(m_gt, float)
    err = np.linalg.norm(m_hat - m_gt, axis=1)                     # Eq. 13
    gt_norm = np.linalg.norm(m_gt, axis=1)
    hat_norm = np.linalg.norm(m_hat, axis=1)
    valid = gt_norm > eps
    aree = 100.0 * np.mean(err[valid] / gt_norm[valid])            # Eq. 14
    cos = np.sum(m_hat * m_gt, axis=1)[valid] / np.maximum(hat_norm[valid] * gt_norm[valid], eps)
    aae = np.degrees(np.mean(np.arccos(np.clip(cos, -1.0, 1.0))))   # Eq. 15
    return {"AEE": float(err.mean()), "Out": float(100.0 * np.mean(err > 3.0)),
            "AREE": float(aree), "AAE": float(aae), "N": int(err.size)}


def ttcm_aree(mu_hat, mu_gt, eps=1e-9):
    """AREE (%) between per-pixel divergence estimates and GT divergence."""
    mu_hat, mu_gt = np.asarray(mu_hat, float), np.asarray(mu_gt, float)
    valid = np.abs(mu_gt) > eps
    return float(100.0 * np.mean(np.abs(mu_hat[valid] - mu_gt[valid]) / np.abs(mu_gt[valid])))


def gt_divergence_map(depth, nu_z_paper):
    """GT divergence map from a depth map and the camera's forward velocity
    (paper Eq. 1):  mu = nu_z / Z.  `nu_z_paper` > 0 means approaching."""
    depth = np.asarray(depth, float)
    out = np.full(depth.shape, np.nan)
    ok = np.isfinite(depth) & (depth > 0)
    out[ok] = nu_z_paper / depth[ok]
    return out
