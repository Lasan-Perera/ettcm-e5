# ETTCM — from-scratch Python reimplementation

Reimplementation of *Time-to-Contact Map by Joint Estimation of Up-to-Scale Inverse Depth
and Global Motion using a Single Event Camera* (Nunes, Perrinet, Ieng — ICCV 2023).
Written from the paper and checked line by line against the official C++ logic
(`neuromorphic-paris/ETTCM`). No official code is imported or copied.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests                              # 7 tests, ~15 s
```

## Data

VL dataset, preprocessed by the authors (104 MB):
`https://figshare.com/ndownloader/files/44987794` → unzip to `datasets/VL/`
(`calib.txt` + `2D-1 … 2D-7, 3D` folders, each with `events.es`, `divergence.txt`, `timestamps.txt`).

## Run

```bash
# one sequence (same flags as the official executables)
python scripts/run_sequence.py datasets/VL/2D-1/events.es datasets/VL/calib.txt \
    datasets/VL/2D-1/divergence.txt datasets/VL/2D-1/timestamps.txt \
    --model translation -s 2 -e 0.01 -m 1000 -l 1 --save out_2D-1.npz

# paper Table 2 (all models x s in {2,3} x 8 sequences) -> results_vl.csv
python scripts/run_vl_benchmark.py --data datasets/VL
# supplementary Table 6 (spatial down-sampling 2,3,4)
python scripts/run_vl_benchmark.py --data datasets/VL --partial --sampling 2 3 4

# figures like paper Figs. 4-6 (accumulated events | flow | TTCM)
python scripts/visualize_ttcm.py out_2D-1.npz --times 5 10 14

# synthetic sequence with exact ground truth (VL file layout)
python scripts/make_synthetic.py --out datasets/synthetic/fast --width 320 --height 240 \
    --focal 300 --nu 0 0 1.5 --z0 3 --duration 1.4
```

## File map (pipeline order)

| File | Role | Paper |
|---|---|---|
| `ettcm/event_stream.py` | read/write `.es` (DVS, ATIS) | — |
| `ettcm/leaky_sampling.py` | spatial down-sampling | Supp. Tab. 6 |
| `ettcm/calibration.py` | `calib.txt`, undistortion lookup table | — |
| `ettcm/global_decay.py` | event activity a(t), weights | Eq. 11 |
| `ettcm/motion_models.py` | B matrices: scaling, driving, translation, 6-DOF | Eq. 9, Sec. 4.2 |
| `ettcm/estimator.py` | per-event Gauss-Newton on [θ, log ρ] | Eqs. 6-10, Sec. 3.5-3.6 |
| `ettcm/divergence.py` | global divergence + REE protocol | Eq. 12, Tab. 2 |
| `ettcm/metrics.py` | REE, AEE, Out, AREE, AAE, GT divergence map | Eqs. 12-15 |
| `ettcm/visualize.py` | flow / TTCM images | Figs. 4-6 |
| `ettcm/synthetic.py` | synthetic events with exact GT | — |

## Validation against the official C++ (built from the repo, same inputs)

REE (%) on synthetic sequences, `-e 0.01 -m 1000 -l 1`:

| Sequence | Model | s | Official | This |
|---|---|---|---|---|
| fast (320×240, μ 0.53→1.67 s⁻¹) | scaling | 2 | 11.74 | 11.44 |
| | translation | 2 | 11.74 | 11.44 |
| | 6-DOF | 2 | 10.80 | 11.03 |
| | translation | 3 | 15.77 | 15.62 |
| | 6-DOF | 3 | 12.93 | 13.00 |
| fast, down-sampled ×2 | translation | 2 | 8.13 | 8.30 |
| slow (160×120, μ 0.17→0.33 s⁻¹) | translation | 2 | 14.12 | 14.03 |
| | scaling | 2 | 144.8 | 142.5 |
| | 6-DOF | 2 | 18.05 | 12.29 |

Residual gaps come from float32 (C++) vs float64 (here); 6-DOF is the most sensitive.
Runtime: 1.6–8 µs/event (numba) vs 0.8–2.4 µs (paper, C++).

Finding: on the slow sequence the **scaling** model converges to the wrong sign of ν_z
in both implementations (low pixel speed → method failure mode, not a port bug).

## Sign convention

The code's θ is the negative of the paper's (ν, ω). Divergence μ = 1/TTC = −ρ·ν_z(code);
approaching ⇔ μ > 0. `tests/test_ettcm.py` checks B against 3D projection.
