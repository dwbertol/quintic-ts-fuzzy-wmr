# Quintic Trajectories and T-S Fuzzy Control for Mobile Robots

Minimal, headless Python package to reproduce all trajectory benchmarks,
LMI gain syntheses, closed-loop planar kinematic and 3D MuJoCo simulations,
tables (Tables I-III), and figures (Figs. 1-4) of the paper:

> *Quintic Trajectories and T-S Fuzzy Control for Mobile Robots*

The compiled paper is included at the repository root as [`main.pdf`](main.pdf).

## Structure

```text
.
|-- main.pdf                       # Compiled paper PDF
|-- reproduce.py                   # Single CLI entry point (Tables I-III & Figs. 1-4)
|-- README.md
`-- code/
    |-- requirements.txt           # Minimal runtime dependencies (no GUI)
    |-- models/
    |   `-- turtlebot4_headless.xml # Physics-only MuJoCo model of TurtleBot 4 (3.945 kg)
    `-- ts_control/
        |-- trajectory.py          # Cubic baseline & minimax quintic Bezier planner
        |-- controllers.py         # All 8 T-S PDC controllers + double-integrator AW
        |-- embedded_gains.py      # Pre-synthesized LMI gain matrices
        |-- lmi_design.py          # CVXPY/CLARABEL LMI synthesis & decay-rate bisection
        |-- simulation.py          # Planar kinematic and 3D MuJoCo simulators & metrics
        `-- figures.py             # Publication-quality PDF figure generators
```

## Quick Start

Install dependencies (tested with Python 3.12, NumPy 2.1, SciPy 1.18,
Matplotlib 3.11, CVXPY 1.9, MuJoCo 4.1):

```bash
pip install -r code/requirements.txt
```

Reproduce Tables I-III and generate Figs. 1-4 into `code/outputs/` using the
pre-synthesized LMI gains (~15 s):

```bash
python reproduce.py
```

Re-synthesize all 8 controller gain sets from scratch with CVXPY/CLARABEL
before running the full benchmark:

```bash
python reproduce.py --synthesize
```

Additional CLI options:

```bash
python reproduce.py --tables-only                     # Print Tables I-III only
python reproduce.py --figures-only                    # Generate Figs. 1-4 only
python reproduce.py --output-dir path/to/figs         # Custom figure output folder
python reproduce.py --save-json code/outputs/res.json # Save all metrics as JSON
```

## Controllers Implemented

| Paper Name | Frame | Feed-Forward | Rules | Gain Shape | Anti-Windup |
|------------|-------|--------------|------:|------------|-------------|
| `Guechi`   | Body  | Yes          | 16    | `2 x 3`    | Output clamp |
| `Guechi-I` | Body  | Yes          | 16    | `2 x 5`    | Static `E_aw` |
| `FF-4`     | Global| Yes          | 4     | `2 x 2`    | Output clamp |
| `Aug-1`    | Global| No           | 8     | `2 x 4`    | Single-integrator AW |
| `Aug-2R`   | Global| No           | 4     | `2 x 6`    | Double-integrator AW |
| `Aug-2C`   | Global| No           | 8     | `2 x 6`    | Double-integrator AW |
| `Aug-2IR`  | Global| No           | 4     | `2 x 8`    | Double-integrator AW + integral freeze |
| `Aug-2IC`  | Global| No           | 8     | `2 x 8`    | Double-integrator AW + integral freeze |

Table III also reports the high-gain augmented tuning unlocked by anti-windup
(`mu = 100`, `tau = 0.05 s`), and Fig. 4 plots `FF-4` and `Guechi` (`mu = 10`)
against those `mu = 100` AW second-order responses.

## Notes on Headless Physics Model

`code/models/turtlebot4_headless.xml` preserves every body, mass, inertia
tensor, wheel hinge joint, collision primitive, friction coefficient, actuator
limit, and integrator setting of the official TurtleBot 4 URDF conversion while
omitting zero-mass visual STL meshes (`contype=0`, `conaffinity=0`), keeping
the repository lightweight with bit-for-bit identical physics trajectories.
