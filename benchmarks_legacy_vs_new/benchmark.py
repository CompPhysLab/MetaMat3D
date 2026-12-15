"""Benchmark legacy Code solvers against the current NumPy implementation."""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
_ROOT = Path(__file__).resolve().parents[1]
_CODE = _ROOT / "Code"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from Code import Fast_Method as legacy_fast
from Code import Retr_matrix_patched
from Code import Straight_Method as legacy_straight
from Code.Geometry import Rectangle_packing, to3D
from Code.Parameters import Params as LEGACY_PARAMS
from src.metamaterial.config import SimulationConfig
from src.metamaterial.geometry import build_geometry
from src.metamaterial.solvers import fast as new_fast
from src.metamaterial.solvers import straight as new_straight


_MODELS = {
    "quasistatic": ("Mie_False", "quasistatic"),
    "full_retarded": ("Mie_True", "full_retarded"),
}
_METHODS = ("fast", "straight")
_CSV_FIELDS = (
    "model",
    "method",
    "size",
    "rings",
    "frequencies",
    "implementation",
    "status",
    "seconds",
    "peak_working_set_delta_bytes",
    "relative_error_vs_legacy",
)


def _disable_progress() -> None:
    legacy_fast.tqdm = lambda values, **_: values
    legacy_straight.tqdm = lambda values, **_: values
    Retr_matrix_patched.tqdm = lambda values, **_: values
    new_fast.tqdm = lambda values, **_: values
    new_straight.tqdm = lambda values, **_: values


def _use_patched_retarded_operator() -> None:
    legacy_fast.Mnms["Mie_True"] = Retr_matrix_patched.Mnm
    legacy_straight.Matrixes["Mie_True"] = Retr_matrix_patched.Matrix


def _legacy_params(
    model: str,
    size: int,
    omegas: np.ndarray,
) -> dict[str, Any]:
    params = copy.deepcopy(LEGACY_PARAMS)
    params.update(
        {
            "L": 1e-9,
            "C": 1e-12,
            "R": 0.2,
            "Radius": 0.5e-3,
            "W": 0.1e-3,
            "Dx": 3e-3,
            "Dy": 3e-3,
            "Dz": 3e-3,
            "Orientations": "zyx",
            "Packing": "Rectangle",
            "Solver_type": "Fast",
            "Solver_name": "gmres",
            "Scattering": _MODELS[model][0],
            "Omega": [float(omegas[0]), float(omegas[-1]), len(omegas)],
            "Tol": 1e-10,
            "Type": "center",
            "IsSlices": False,
            "Slices": {},
            "MemLim": 1024**4,
        }
    )
    params["N"], params["Shape"] = to3D(
        size, size, size, params["Orientations"], params["Type"]
    )
    params["Numbers"] = {
        orientation: size**3 for orientation in params["Orientations"]
    }
    params["P_0z"] = (
        np.pi
        * params["Radius"] ** 2
        / params["H_0z"]
        / params["Dz"]
        / params["Dy"]
        / params["Dx"]
    )
    return params


def _new_config(
    model: str,
    method: str,
    size: int,
    omegas: np.ndarray,
) -> SimulationConfig:
    return SimulationConfig(
        name=f"legacy_vs_new_{model}_{method}_{size}",
        R=0.2,
        L=1e-9,
        C=1e-12,
        radius=0.5e-3,
        width=0.1e-3,
        Dx=3e-3,
        Dy=3e-3,
        Dz=3e-3,
        orientations="zyx",
        type="center",
        Nx=size,
        Ny=size,
        Nz=size,
        packing="rectangle",
        interaction_model=_MODELS[model][1],
        Rt=1.0,
        H_0=1.0,
        H_direction=(0.0, 0.0, 1.0),
        k_direction=(1.0, 0.0, 0.0),
        omegas=omegas,
        solver=method,
        save_currents=False,
        save_polarizability=False,
        save_extinction_cross_section=False,
    )


def _legacy_rhs(
    params: dict[str, Any],
    rings: dict[str, list[Any]],
) -> Callable[[float], dict[str, np.ndarray]]:
    def calculate(omega: float) -> dict[str, np.ndarray]:
        result = {}
        for orientation in params["Orientations"]:
            count = params["N"][orientation]["nz"] * params["N"][orientation]["ny"] * params["N"][orientation]["nx"]
            if orientation == "z":
                if params["Scattering"] == "Mie_False":
                    phase = np.ones(count, dtype=np.complex128)
                else:
                    z_coordinates = np.asarray(
                        [
                            ring.z
                            for ring in np.asarray(
                                rings[orientation], dtype=object
                            ).ravel()
                        ],
                        dtype=np.float64,
                    )
                    phase = np.exp(1j * omega / 3e8 * z_coordinates)
                result[orientation] = list(
                    params["Mu_0"]
                    * np.pi
                    * params["Radius"] ** 2
                    * params["H_0z"]
                    * phase
                )
            else:
                result[orientation] = list(
                    np.zeros(count, dtype=np.complex128)
                )
        return result

    return calculate


def _legacy_solve(
    model: str,
    method: str,
    size: int,
    omegas: np.ndarray,
) -> tuple[np.ndarray, int]:
    params = _legacy_params(model, size, omegas)
    rings = Rectangle_packing(params, Fill=False)
    solver = legacy_fast.solvesystem if method == "fast" else legacy_straight.solvesystem
    result = solver(
        omegas,
        params,
        rings,
        _legacy_rhs(params, rings),
        find="Voltage",
        tol=1e-10,
    )
    currents = np.asarray(result["Currents"], dtype=np.complex128).T
    return currents, sum(ring_group.size for ring_group in rings.values())


def _new_solve(
    model: str,
    method: str,
    size: int,
    omegas: np.ndarray,
) -> tuple[np.ndarray, int]:
    config = _new_config(model, method, size, omegas)
    geometry = build_geometry(config)
    solver = new_fast if method == "fast" else new_straight
    if method == "fast":
        currents = solver.solve_system(
            config,
            geometry,
            use_preconditioner=True,
        )
    else:
        currents = solver.solve_system(config, geometry)
    return np.asarray(currents), len(geometry.orientations)


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _working_set_memory() -> tuple[int, int]:
    counters = _ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCountersEx),
        ctypes.wintypes.DWORD,
    )
    psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    result = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not result:
        error = ctypes.get_last_error()
        raise OSError(error, "GetProcessMemoryInfo failed")
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def _measure(
    solve: Callable[[], tuple[np.ndarray, int]],
) -> tuple[float, int, np.ndarray, int]:
    gc.collect()
    baseline, _ = _working_set_memory()
    start = time.perf_counter()
    currents, rings = solve()
    elapsed = time.perf_counter() - start
    _, peak = _working_set_memory()
    return elapsed, max(0, peak - baseline), currents, rings


def _relative_error(actual: np.ndarray, reference: np.ndarray) -> float:
    denominator = max(
        float(np.linalg.norm(reference)),
        np.finfo(np.float64).tiny,
    )
    return float(np.linalg.norm(actual - reference) / denominator)


def _row(
    *,
    model: str,
    method: str,
    size: int,
    rings: int,
    frequencies: int,
    implementation: str,
    status: str,
    seconds: float | str,
    peak_working_set_delta_bytes: int | str,
    error: float | str,
) -> dict[str, Any]:
    return {
        "model": model,
        "method": method,
        "size": size,
        "rings": rings,
        "frequencies": frequencies,
        "implementation": implementation,
        "status": status,
        "seconds": seconds,
        "peak_working_set_delta_bytes": peak_working_set_delta_bytes,
        "relative_error_vs_legacy": error,
    }


def _run_in_worker(args: argparse.Namespace) -> None:
    _disable_progress()
    _use_patched_retarded_operator()
    omegas = 2.0 * np.pi * np.linspace(
        1e8, 1.9e8, args.frequencies
    )
    if args.implementation == "legacy_Code":
        solve = lambda: _legacy_solve(
            args.model, args.method, args.size, omegas
        )
    else:
        solve = lambda: _new_solve(
            args.model, args.method, args.size, omegas
        )
    seconds, memory, currents, rings = _measure(solve)
    print(
        "BENCHMARK_RESULT="
        + json.dumps(
            {
                "seconds": seconds,
                "peak_working_set_delta_bytes": memory,
                "rings": rings,
                "solution": [
                    [float(value.real), float(value.imag)]
                    for value in currents.ravel()
                ],
                "solution_shape": list(currents.shape),
            }
        )
    )


def _run_worker_case(
    *,
    model: str,
    method: str,
    size: int,
    frequencies: int,
    implementation: str,
) -> tuple[float, int, np.ndarray, int]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        model,
        "--method",
        method,
        "--size",
        str(size),
        "--frequencies",
        str(frequencies),
        "--implementation",
        implementation,
    ]
    completed = subprocess.run(
        command,
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    marker = "BENCHMARK_RESULT="
    result_line = next(
        line for line in reversed(completed.stdout.splitlines())
        if line.startswith(marker)
    )
    result = json.loads(result_line[len(marker):])
    return (
        float(result["seconds"]),
        int(result["peak_working_set_delta_bytes"]),
        np.asarray(
            [
                complex(real, imag)
                for real, imag in result["solution"]
            ],
            dtype=np.complex128,
        ).reshape(result["solution_shape"]),
        int(result["rings"]),
    )


def run_benchmark(args: argparse.Namespace) -> None:
    omegas = 2.0 * np.pi * np.linspace(1e8, 1.9e8, args.frequencies)
    results: dict[tuple[int, str, str], np.ndarray] = {}
    args.csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Sizes: {', '.join(map(str, args.sizes))}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Methods: {', '.join(args.methods)}")
    print(f"Frequencies: {args.frequencies}; repeats: {args.repeats}")
    print(f"CSV: {args.csv.resolve()}")

    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        file.flush()

        for model in args.models:
            for method in args.methods:
                for size in args.sizes:
                    legacy_timings = []
                    legacy_memory = []
                    legacy_solution = None
                    rings = 0
                    for _ in range(args.repeats):
                        elapsed, memory, solution, rings = _run_worker_case(
                            model=model,
                            method=method,
                            size=size,
                            frequencies=args.frequencies,
                            implementation="legacy_Code",
                        )
                        legacy_timings.append(elapsed)
                        legacy_memory.append(memory)
                        legacy_solution = solution

                    assert legacy_solution is not None
                    legacy_seconds = float(np.median(legacy_timings))
                    legacy_peak_memory = max(legacy_memory)
                    results[size, model, method, "legacy"] = legacy_solution
                    writer.writerow(
                        _row(
                            model=model,
                            method=method,
                            size=size,
                            rings=rings,
                            frequencies=args.frequencies,
                            implementation="legacy_Code",
                            status="ok",
                            seconds=legacy_seconds,
                            peak_working_set_delta_bytes=legacy_peak_memory,
                            error=0.0,
                        )
                    )
                    file.flush()
                    print(
                        f"{model:14s} {method:8s} size={size} "
                        f"legacy {legacy_seconds:.3f}s "
                        f"peak working set +"
                        f"{legacy_peak_memory / 1024**2:.1f} MiB"
                    )

                    new_timings = []
                    new_memory = []
                    new_solution = None
                    for _ in range(args.repeats):
                        elapsed, memory, solution, rings = _run_worker_case(
                            model=model,
                            method=method,
                            size=size,
                            frequencies=args.frequencies,
                            implementation="new_numpy",
                        )
                        new_timings.append(elapsed)
                        new_memory.append(memory)
                        new_solution = solution

                    assert new_solution is not None
                    new_seconds = float(np.median(new_timings))
                    new_peak_memory = max(new_memory)
                    error = _relative_error(new_solution, legacy_solution)
                    results[size, model, method, "new"] = new_solution
                    writer.writerow(
                        _row(
                            model=model,
                            method=method,
                            size=size,
                            rings=rings,
                            frequencies=args.frequencies,
                            implementation="new_numpy",
                            status="ok",
                            seconds=new_seconds,
                            peak_working_set_delta_bytes=new_peak_memory,
                            error=error,
                        )
                    )
                    file.flush()
                    print(
                        f"{model:14s} {method:8s} size={size} "
                        f"new NumPy {new_seconds:.3f}s "
                        f"peak working set +"
                        f"{new_peak_memory / 1024**2:.1f} MiB "
                        f"relative error {error:.3e}"
                    )

    print(f"Benchmark complete. CSV saved to {args.csv.resolve()}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare legacy Code solvers with current NumPy solvers."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[2, 3, 4, 5],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(_MODELS),
        default=list(_MODELS),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=_METHODS,
        default=list(_METHODS),
    )
    parser.add_argument("--frequencies", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).with_name("legacy_vs_new_results.csv"),
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=tuple(_MODELS))
    parser.add_argument("--method", choices=_METHODS)
    parser.add_argument("--size", type=int)
    parser.add_argument(
        "--implementation",
        choices=("legacy_Code", "new_numpy"),
    )
    args = parser.parse_args()
    if any(size < 1 for size in args.sizes):
        parser.error("all sizes must be positive")
    if args.frequencies < 1:
        parser.error("--frequencies must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.worker:
        required = (
            args.model,
            args.method,
            args.size,
            args.implementation,
        )
        if any(value is None for value in required):
            parser.error(
                "--worker requires --model, --method, --size, "
                "and --implementation"
            )
    return args


if __name__ == "__main__":
    parsed_args = _parse_args()
    if parsed_args.worker:
        _run_in_worker(parsed_args)
    else:
        run_benchmark(parsed_args)
