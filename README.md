# MetaMat3D
This repository contains program written on Python 3 to calculate the properties of finite metamaterial samples, which takes into account the discrete structure of metamaterials based on capacitively loaded ring resonators.

## Root directory

Firstly, it's highly recommended to create virtual environment and then install all packages from `requirements.txt`. Usually it could be done in shell by
```sh
python3 -m venv METAvenv
python3 -m pip install -r requirements.txt
```
Some iterative solvers and theie usage (in `scipy` for example) are hugely depended from version to version, so configuring might be necessary.

The `refactor` branch ships **three implementations of the same physical model**:

| Implementation | Location | Purpose |
|---|---|---|
| **Legacy** | `Code/` | original script-based NumPy/SciPy version, kept for reproducibility, compatibility tests and benchmarks |
| **NumPy package** | `src/metamaterial/` | current version: validated, typed, configurable API |
| **PyTorch port** | `src/pytorch_version/` | same API plus `device=` (CPU / CUDA) for large systems and GPUs |

## Contents

- [Features](#features)
- [Quick start (NumPy)](#quick-start-numpy)
- [Quick start (PyTorch, CPU/GPU)](#quick-start-pytorch-cpugpu)
- [Legacy version (Code/)](#legacy-version-code)
- [Project structure](#project-structure)
- [Interaction models](#interaction-models)
- [Solvers](#solvers)
- [Results and visualization](#results-and-visualization)
- [Tests](#tests)
- [Benchmarks](#benchmarks)
- [Physics and references](#physics-and-references)
- [License](#license)

## Features

- **Three interaction models**: quasistatic, full retardation, approximate retardation
  (recurrent multipole expansion with exact near-field treatment).
- **Two solvers**: straight (dense matrix) and fast iterative
  (GMRES + matrix–vector product via the three-level Toeplitz structure and FFT).
- **Geometry**: `Nx × Ny × Nz` box of cells; ring orientations `z` / `y` / `x` (any combination,
  e.g. `'zyx'`); cell type `border` / `open` / `center`; packings `rectangle`, `ellipse`, `cylinder_z`.
- **Excitation**: plane wave with amplitude `H_0`, field direction `H_direction` and wave vector
  `k_direction` (`H ⊥ k` is enforced); the phase `exp(i k·r)` is included in non-quasistatic models.
- **Observables**: currents in every ring at every frequency, magnetic moment, polarizability,
  extinction cross-section; results saved under `DATA/<name>/`.
- **Interactive 3D geometry visualization** with Plotly (`plot_geometry`).
- **Compatibility tests** legacy ↔ NumPy ↔ PyTorch and **benchmarks** of time, memory and accuracy.

## Quick start (NumPy)

Full calculation with results saved to disk — `calculate(config)`:

```python
import numpy as np
from src.metamaterial.config import SimulationConfig
from src.metamaterial.calculation import calculate

L, C, R = 13.459e-9, 470e-10, 0.002          # H, F, Ohm
omega_0 = 1 / np.sqrt(L * C)

config = SimulationConfig(
    name="demo_quasistatic",
    R=R, L=L, C=C,
    radius=4.935e-3, width=0.0,              # mean ring radius and strip width, m
    Dx=Dy=Dz=15e-3,                          # cell periods, m (D > 2*(radius + width/2))
    orientations="zyx", type="border",       # three orientations, boundary layers included
    Nx=5, Ny=5, Nz=5, packing="rectangle",
    interaction_model="quasistatic",         # quasistatic | full_retarded | approx_retarded
    Rt=1.0,                                  # used only by approx_retarded (in unit cells)
    H_0=1.0, H_direction=(0, 0, 1), k_direction=(1, 0, 0),   # H ⊥ k
    omegas=np.linspace(0.9 * omega_0, 1.1 * omega_0, 20),    # strictly increasing grid
    solver="fast",                           # straight | fast
    save_currents=True, save_polarizability=True, save_extinction_cross_section=True,
)
calculate(config)      # results: DATA/demo_quasistatic/
```

Low-level access (no disk output):

```python
from src.metamaterial.geometry import build_geometry
from src.metamaterial.solvers import straight, fast

geometry = build_geometry(config)   # centers (N, 3) in integer coords 2x/Dx, orientations (N,)
I = fast.solve_system(config, geometry, use_preconditioner=False)  # complex128, (N, n_omegas)
I_ref = straight.solve_system(config, geometry)                    # dense reference solution
```

## Quick start (PyTorch, CPU/GPU)

The API mirrors the NumPy package and adds a `device` argument.

```python
import numpy as np
from src.pytorch_version.config import SimulationConfig
from src.pytorch_version.calculation import calculate
from src.pytorch_version.geometry import build_geometry
from src.pytorch_version.solvers import fast, straight

config = SimulationConfig(
    name="demo_torch", R=0.002, L=13.459e-9, C=470e-10,
    radius=4.935e-3, width=0.0, Dx=Dy=Dz=15e-3,
    orientations="zyx", type="border", Nx=8, Ny=8, Nz=8, packing="rectangle",
    interaction_model="full_retarded",
    H_0=1.0, H_direction=(0, 0, 1), k_direction=(1, 0, 0),
    omegas=np.linspace(3.5e7, 4.4e7, 20), solver="fast",
)

calculate(config, device="cuda")    # or device="cpu"; results in DATA/demo_torch/

geometry = build_geometry(config, device="cuda")
I = fast.solve_system(config, geometry, device="cuda", use_preconditioner=True)
```

The Torch `fast` solver uses a pure-Torch restarted GMRES (`rtol=1e-14`) with optional Jacobi
(diagonal) preconditioning, so the whole solve stays on the GPU. A complete example with plots
is in `pytorch_example.ipynb`.

## Legacy version (`Code/`)

The original version driven by a parameter dictionary. Kept for reproducing old calculations,
compatibility tests and benchmarks; prefer the packaged APIs above for new work.

```python
import sys; sys.path.insert(0, "Code")
from Parameters import Params                 # all simulation parameters, documented inline
from Geometry import to3D
from Calc import save, open_model

Params["Solver_type"] = "Fast"                # 'Fast' (GMRES+FFT) | 'Straight' (dense)
Params["Solver_name"] = "lgmres"              # for Fast: 'lgmres' | 'gmres'
Params["Scattering"]  = "Mie_False"           # 'Mie_False' — quasistatic, 'Mie_True' — retarded
Params["Type"] = "border"; Params["Orientations"] = "zyx"
Params["N"], Params["Shape"] = to3D(5, 5, 5, Params["Orientations"], Params["Type"])

save("DATA_border", Params)                   # solve + save Currents.npz / Params.json
data = open_model("DATA_border", Params)      # load results back
```

## Project structure

```
MetaMat3D/
├── Code/                        # legacy version (NumPy/SciPy)
│   ├── Parameters.py            # simulation parameter dictionary
│   ├── Ring_Class.py            # ring class: Z, M, sigma
│   ├── Geometry.py              # to3D, Rectangle/Ellipse/Cylinder packings
│   ├── Impedance_matrix.py      # quasistatic Mnm / Matrix
│   ├── Retr_matrix.py           # retardation: adaptive double integrals
│   ├── Retr_matrix_patched.py   # fixed orientations/normalization (uses the new integrator)
│   ├── Asymp_matrix.py          # far-field asymptotics
│   ├── Straight_Method.py       # dense solver + effective_mu / chi
│   ├── Fast_Method.py           # GMRES + FFT-Toeplitz
│   ├── Calc.py                  # save / open_model, console runs
│   └── *.ipynb                  # visualization, shape comparison, time asymptotics
├── src/
│   ├── metamaterial/            # current NumPy package
│   │   ├── config/              # SimulationConfig (dataclass + validation)
│   │   ├── geometry/            # build_geometry, Geometry, packings
│   │   ├── physics/             # ring, excitation (build_rhs), coupling:
│   │   │   └── coupling/        #   quasistatic / full_retarded / approx_retarded,
│   │   │                        #   operator: mutual_inductance(_matrix), build_fft_operator
│   │   ├── solvers/             # straight, fast, preconditioners
│   │   ├── calculation/         # calculate(): solve + save into DATA/
│   │   ├── results/             # mag_moment, polarizability, extinction
│   │   └── visualization/       # plot_geometry (Plotly)
│   └── pytorch_version/         # PyTorch port of the same structure (device: CPU/CUDA)
├── tests/                       # pytest: geometry, operators, old/new/torch compatibility
├── benchmarks_legacy_vs_new/    # Code/ versus src/metamaterial/
├── benchmarks_torch/            # NumPy versus PyTorch CPU/GPU
├── test.ipynb                   # calculation example (NumPy)
├── pytorch_example.ipynb        # calculation example on CPU/GPU
├── mutual_inductance.ipynb      # accuracy/speed of the coupling integrators
├── requirements.txt             # only the packages actually used by the project
└── LICENSE                      # MIT
```

## Interaction models

Selected via `interaction_model`:

| Model | Legacy | Method | Frequency dependence |
|---|---|---|---|
| `quasistatic` | `Mie_False` | elliptic integrals `K`/`E`, adaptive `quad` | none — the matrix is built once |
| `full_retarded` | `Mie_True` | double integral over both rings with `exp(ikR)/R`: new — vectorized 128×128 trapezoid rule, legacy — adaptive `quad` | yes — rebuilt at every frequency |
| `approx_retarded` | — | recurrent multipole expansion (Chebyshev modes + barycentric interpolation); exact `full_retarded` in the near zone (`< Rt` cells in NumPy, one cell in PyTorch) | yes |

Mutual inductance is memoized by displacement/orientation (`lru_cache` in the new code, a
dictionary in the legacy code), so only unique ring pairs are actually integrated.

## Solvers

| Solver | Method | Cost | Use case |
|---|---|---|---|
| `straight` | dense `N×N` matrix, `scipy.linalg.solve(assume_a="sym")` / `torch.linalg.solve` | `O(N²)` memory, `O(N³)` time per frequency | reference solutions, small/medium systems |
| `fast` | GMRES + matvec through the three-level Toeplitz structure and FFT | `O(N log N)` per matvec, `O(N)` memory | large systems |

Details:

- Ring counts for an `N×N×N` cube with all three orientations:
  `border` → `3N²(N+1)`, `center` → `3N³`, `open` → `3N²(N−1)`.
  Example: `N=15`, `border` → 10 800 rings → a dense complex matrix alone is ≈1.9 GB.

## Results and visualization

`calculate(config)` writes into `DATA/<name>/`:

| File | Content |
|---|---|
| `config.json` | the full simulation configuration |
| `currents.npy` | complex currents, shape `(N_rings, n_omegas)` |
| `polarizability.npy` | polarizability per frequency |
| `extinction_cross_section.npy` | extinction cross-section per frequency |

Post-processing functions (`src/metamaterial/results`): `mag_moment(currents, radius, normals)`,
`polarizability(currents, radius, normals, H_0, H_direction)`,
`extinction(currents, radius, Dx, Dy, Dz, normals, centers, H_0, H_direction, k_direction, omega)`.

Interactive 3D geometry check:

```python
from src.metamaterial.visualization import plot_geometry
fig = plot_geometry(geometry, config)   # plotly.graph_objects.Figure
fig.show()
```

## Tests

Run from the repository root:

```sh
python -m pytest tests/
```

The suite covers geometry and packings, excitation, coupling operators, matrix compatibility
between legacy and new implementations, fast-vs-straight agreement, preconditioners, and the
PyTorch pipeline/solver compatibility. The `test_pytorch_*` files require `torch`; the legacy
comparison tests require Python ≥ 3.11.

## Benchmarks

### Legacy vs current NumPy — `benchmarks_legacy_vs_new/`

```sh
python benchmarks_legacy_vs_new/benchmark.py
python benchmarks_legacy_vs_new/benchmark.py --sizes 2 3 --frequencies 2 --repeats 3
python benchmarks_legacy_vs_new/benchmark.py --models quasistatic --methods fast
python benchmarks_legacy_vs_new/plot_results.py     # PNG plots into plots/
```

Compares `quasistatic`/`full_retarded` × `straight`/`fast` for both implementations. Each case
runs in a fresh process; records solve time, peak working-set delta and relative L2 error.
Legacy `Mie_True` uses `Retr_matrix_patched.py`. **Note:** the memory metric uses the Windows
`PeakWorkingSetSize` API, so this benchmark is Windows-only.

### NumPy vs PyTorch CPU/GPU — `benchmarks_torch/`

```sh
python benchmarks_torch/benchmark_quasistatic.py --sizes 2 3 4 5 --frequencies 10 --repeats 3
python benchmarks_torch/benchmark_full_retarded.py --solvers fast
python benchmarks_torch/benchmark_approx_retarded.py
python benchmarks_torch/benchmark_start.py          # all three models
```

Options: `--sizes`, `--frequencies`, `--repeats`, `--solvers {fast,straight,both}`, `--csv`.
Backends: NumPy CPU, PyTorch CPU and PyTorch CUDA (when available). The CSV reports per-case
time, speedup relative to NumPy and relative error; geometry equality between backends is
asserted. Analysis notebook: `benchmarks_torch/benchmark_results.ipynb`. For `approx_retarded`
the harness injects `Rt` into the NumPy FFT operator, working around the `fast.py` bug listed
below.

## Physics and references

- M. Lapine, R. C. McPhedran, C. G. Poulton, *Slow convergence to effective medium in finite
  discrete metamaterials*, **Phys. Rev. B 93, 235156 (2016)** — effective-medium limit and the
  `effective_mu` / `chi` formulas implemented in `Code/Straight_Method.py`.
- M. Lapine, L. Jelinek, R. Marqués, M. J. Freire, *Exact modelling method for discrete finite
  metamaterial lens* — MRI lens experiment used for validation.

## License

MIT — see [LICENSE](LICENSE).