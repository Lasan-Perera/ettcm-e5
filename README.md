# ETTCM — from-scratch Python reimplementation

Reimplementation of *Time-to-Contact Map by Joint Estimation of Up-to-Scale Inverse Depth
and Global Motion using a Single Event Camera* (Nunes, Perrinet, Ieng — ICCV 2023).
Written from the paper and checked line by line against the official C++ logic
(`neuromorphic-paris/ETTCM`). No official code is imported or copied.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests                              # 23 tests, ~30 s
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
# forward + yaw (Driving-model motion)
python scripts/make_synthetic.py --out datasets/synthetic/driving --width 128 --height 96 \
    --focal 120 --nu 0 0 1.5 --omega 0 0.4 0 --z0 3 --duration 0.8 --seed 3
```

## File map (pipeline order)

| File | Role | Paper |
|---|---|---|
| `ettcm/event_stream.py` | read/write `.es` (DVS, ATIS) | — |
| `ettcm/leaky_sampling.py` | spatial down-sampling | Supp. Tab. 6 |
| `ettcm/calibration.py` | `calib.txt`, undistortion lookup table | — |
| `ettcm/global_decay.py` | event activity a(t), weights | Eq. 11 |
| `ettcm/motion_models.py` | B matrices, Jacobian + λ column, scale gauge (\|ν_z\|=1 for Driving) | Eq. 9, Sec. 3.6, 4.2 |
| `ettcm/estimator.py` | per-event Gauss-Newton on [θ, log ρ] | Eqs. 6-10, Sec. 3.5-3.6 |
| `ettcm/divergence.py` | global divergence + REE protocol | Eq. 12, Tab. 2 |
| `ettcm/metrics.py` | REE, AEE, Out, AREE, AAE, GT divergence map | Eqs. 12-15 |
| `ettcm/visualize.py` | flow / TTCM images | Figs. 4-6 |
| `ettcm/synthetic.py` | synthetic events with exact GT (translation + optional rotation) | — |
| `tools/cpp_ref/` | C++ harness on the official headers → `tests/fixtures/` | — |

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

### Driving model (R1)

The official repo has no Driving executable; `tools/cpp_ref` builds one
(`global_divergence_driving`) plus `cpp_ref`, which dumps B / Jacobian / λ column
for every model and per-event traces of `GlobalMotionInverseDepth<Driving>`.

```bash
cmake -S tools/cpp_ref -B build_cpp_ref && cmake --build build_cpp_ref -j
python tools/cpp_ref/make_fixtures.py --bin build_cpp_ref/cpp_ref   # refresh fixtures
```

Synthetic forward + yaw (128×96, ν_z 1.5 m/s, ω_y 0.4 rad/s, 513k events), `-s 2`:

| | Official | This |
|---|---|---|
| REE (%) | 219.56 | 218.91 |
| ν_z per event | +1 | +1 (identical on all events) |
| ω_y (code sign), last 20 % | −0.179 | −0.177 |

Finding (both implementations): with θ = 0 at start, the first Gauss-Newton step
fixes sign(ν_z) and the |ν_z| = 1 gauge + motion prior (1000) make every later step
≪ 2, so the sign never changes. It is decided by start-up noise; here it lands on
the receding branch (μ < 0, REE ≈ 200 %). Started on the approaching branch
(`est.theta[0] = -1`), the same port gives REE 16.5 % and ω_y = −0.44 (truth −0.4).

Finding: on the slow sequence the **scaling** model converges to the wrong sign of ν_z
in both implementations (low pixel speed → method failure mode, not a port bug).

## Sign convention

The code's θ is the negative of the paper's (ν, ω). Divergence μ = 1/TTC = −ρ·ν_z(code);
approaching ⇔ μ > 0. `tests/test_ettcm.py` checks B against 3D projection.
