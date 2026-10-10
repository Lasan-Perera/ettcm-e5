"""Camera calibration and event rectification (undistortion).

calib.txt format (same as the official code):
    fx fy cx cy d1 d2 d3 d4 d5
    width height
d1..d5 are OpenCV plumb-bob coefficients (k1 k2 p1 p2 k3).

What we build
-------------
Events arrive at *distorted* integer pixels. The estimator needs *undistorted*
(rectified) float coordinates, because Eq. (9) of the paper assumes a pinhole
camera. Since the sensor grid is fixed, we precompute a lookup table once:

    rect_map[y, x] = undistorted (x', y') of distorted pixel (x, y)

expressed in the pixel frame of a new pinhole matrix K_new
(cv2.getOptimalNewCameraMatrix with alpha = 0, as in the official code).

Spatial down-sampling (paper Table 6 / supplementary): with factors (wf, hf)
the grid becomes ceil(W/wf) x ceil(H/hf) and rows 0/1 of K are divided by wf/hf.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Calibration:
    width: int            # rectified grid width  (after sampling)
    height: int           # rectified grid height (after sampling)
    K: np.ndarray         # 3x3 pinhole matrix of the rectified frame
    K_original: np.ndarray
    dist: np.ndarray      # 5 distortion coefficients
    rect_map: np.ndarray  # (height, width, 2) float64: undistorted (x, y)

    @property
    def fx(self):
        return float(self.K[0, 0])

    @property
    def fy(self):
        return float(self.K[1, 1])

    @property
    def cx(self):
        return float(self.K[0, 2])

    @property
    def cy(self):
        return float(self.K[1, 2])


def read_calibration_file(path):
    with open(path) as f:  # whitespace-separated tokens, any line layout
        values = np.array([float(v) for v in f.read().split()], np.float64)
    if values.size < 11:
        raise ValueError(f"{path}: expected 11 numbers (fx fy cx cy d1..d5 w h)")
    fx, fy, cx, cy = values[:4]
    dist = values[4:9].copy()
    width, height = int(values[9]), int(values[10])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, dist, width, height


def write_calibration_file(path, K, dist, width, height):
    with open(path, "w") as f:
        f.write(f"{K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]} "
                + " ".join(str(float(d)) for d in dist) + "\n")
        f.write(f"{int(width)} {int(height)}\n")


def build_calibration(path, width_sampling=1.0, height_sampling=1.0, alpha=0.0):
    """Read calib.txt and precompute the distorted->undistorted lookup table."""
    if width_sampling < 1 or height_sampling < 1:
        raise ValueError("sampling factors must be >= 1")
    K0, dist, w0, h0 = read_calibration_file(path)
    width = math.ceil(w0 / width_sampling)
    height = math.ceil(h0 / height_sampling)

    K_s = K0.copy()
    K_s[0, :] /= width_sampling
    K_s[1, :] /= height_sampling

    if np.allclose(dist, 0.0):
        K_new = K_s.copy()
    else:
        K_new, _ = cv2.getOptimalNewCameraMatrix(K_s, dist, (width, height), alpha,
                                                 (width, height))
    rect_map = _inverse_rectification_map(K_s, dist, K_new, width, height)
    return Calibration(width, height, K_new.astype(np.float64), K0, dist, rect_map)


def _inverse_rectification_map(K, dist, K_new, width, height):
    """For every distorted pixel, its undistorted position in K_new pixels."""
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64),
                         np.arange(height, dtype=np.float64))
    if np.allclose(dist, 0.0) and np.allclose(K, K_new):
        return np.stack([xs, ys], axis=-1)
    pts = np.stack([xs.ravel(), ys.ravel()], axis=-1).reshape(-1, 1, 2)
    # Iterative undistortion; equivalent to cv2.initInverseRectificationMap
    # used by the official code (R = identity, P = K_new).
    und = cv2.undistortPointsIter(
        pts, K, dist, None, K_new,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-8))
    return und.reshape(height, width, 2).astype(np.float64)
