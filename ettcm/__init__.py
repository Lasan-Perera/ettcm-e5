"""ETTCM — from-scratch Python reimplementation of
"Time-to-Contact Map by Joint Estimation of Up-to-Scale Inverse Depth and
Global Motion using a Single Event Camera" (Nunes, Perrinet, Ieng, ICCV 2023).

Pipeline:  event_stream -> leaky_sampling -> calibration (rectify)
           -> estimator (global_decay + motion_models)  -> divergence / metrics
"""

from .calibration import Calibration, build_calibration
from .divergence import evaluate_ree, global_divergence, load_ground_truth
from .estimator import ETTCM, EstimatorOutput, PreparedEvents, prepare_events
from .event_stream import Events, read_es, write_es
from .motion_models import MODEL_NAMES, N_LIN, N_VARS

__all__ = ["Calibration", "build_calibration", "evaluate_ree", "global_divergence",
           "load_ground_truth", "ETTCM", "EstimatorOutput", "PreparedEvents",
           "prepare_events", "Events", "read_es", "write_es", "MODEL_NAMES",
           "N_LIN", "N_VARS"]
