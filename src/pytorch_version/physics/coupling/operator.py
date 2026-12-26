"""Torch implementations of dense and FFT mutual-inductance operators."""

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import torch

from src.metamaterial.physics.coupling import (
    approx_retarded as numpy_approx_retarded,
    operator as numpy_coupling_operator,
)

from . import approx_retarded

Tensor = torch.Tensor
InteractionModel = Literal["quasistatic", "full_retarded", "approx_retarded"]
Orientation = Literal["x", "y", "z"]

MU_0 = 4.0 * torch.pi * 1e-7
C = 3e8
GAMMA = 0.7 #gamma-factor
_QUADRATURE_POINTS = 128
_PAIR_BATCH_SIZE = 64


def _transform_displacement(
    displacement: Tensor,
    orientation1: Orientation,
    orientation2: Orientation,
) -> tuple[bool, Tensor]:
    dx, dy, dz = displacement.unbind(dim=-1)
    if orientation1 == orientation2:
        if orientation1 == "z":
            coordinates = (dx, dy, dz)
        elif orientation1 == "y":
            coordinates = (dx, -dz, dy)
        else:
            coordinates = (-dz, dy, dx)
        return True, torch.stack(coordinates, dim=-1)

    transforms = {
        ("z", "y"): (dx, dy, dz),
        ("z", "x"): (dy, dx, dz),
        ("y", "z"): (dx, dz, dy),
        ("y", "x"): (-dz, dx, dy),
        ("x", "z"): (dy, dz, dx),
        ("x", "y"): (dz, dy, dx),
    }
    return False, torch.stack(transforms[orientation1, orientation2], dim=-1)


def _pair_integral(
    displacement: Tensor,
    radius1: float,
    radius2: float,
    *,
    parallel: bool,
    quasistatic: bool,
    omega: float,
) -> Tensor:
    """Vectorized periodic trapezoid integration for a batch of ring pairs."""
    device = displacement.device
    dtype = torch.float64
    dx, dy, dz = displacement.to(dtype=dtype).unbind(dim=-1)
    phi = (
        2.0
        * torch.pi
        * torch.arange(_QUADRATURE_POINTS, dtype=dtype, device=device)
        / _QUADRATURE_POINTS
    )
    phi1 = phi[None, :, None]
    phi2 = phi[None, None, :]
    dx, dy, dz = (value[:, None, None] for value in (dx, dy, dz))
    r1 = torch.as_tensor(radius1, dtype=dtype, device=device)
    r2 = torch.as_tensor(radius2, dtype=dtype, device=device)

    if parallel:
        a = (
            dz**2 + dx**2 + dy**2
            + 2.0 * r2 * (dx * torch.cos(phi2) + dy * torch.sin(phi2))
            + r1**2 + r2**2
        )
        b = -2.0 * r1 * (dx + r2 * torch.cos(phi2))
        c = -2.0 * r1 * (dy + r2 * torch.sin(phi2))
        distance_squared = a + b * torch.cos(phi1) + c * torch.sin(phi1)
        projection = torch.cos(phi2 - phi1)
    else:
        a = (
            dz**2 + dx**2 + dy**2
            - 2.0 * r2 * (dx * torch.sin(phi2) + dz * torch.cos(phi2))
            + r1**2 + r2**2
        )
        b = -2.0 * dy * r1
        c = 2.0 * r1 * (r2 * torch.sin(phi2) - dx)
        distance_squared = a + b * torch.cos(phi1) + c * torch.sin(phi1)
        projection = torch.cos(phi1) * torch.cos(phi2)

    distance = torch.sqrt(
        torch.clamp(distance_squared, min=torch.finfo(dtype).tiny)
    )
    phase = omega / C * distance
    kernel = projection * torch.polar(torch.ones_like(phase), phase) / distance
    return (
        kernel.sum(dim=(-2, -1))
        * torch.pi
        * r1
        * r2
        / (_QUADRATURE_POINTS**2)
    )


def _mutual_for_pairs(
    displacement: Tensor,
    orientation1: Orientation,
    orientation2: Orientation,
    *,
    radius1: float,
    radius2: float,
    width: float,
    model: InteractionModel,
    omega: float | None, Rt: float | None
) -> Tensor:
    zero_displacement = torch.all(displacement == 0, dim=-1)
    safe_displacement = torch.where(
        zero_displacement[:, None],
        torch.tensor(
            [4.0 * max(radius1, radius2), 0.0, 0.0],
            dtype=torch.float64,
            device=displacement.device,
        ),
        displacement,
    )
    parallel, local_displacement = _transform_displacement(
        safe_displacement, orientation1, orientation2
    )
    if model not in ("quasistatic", "full_retarded", "approx_retarded"):
        raise ValueError(f"Unsupported interaction model: {model!r}")
    if model != "quasistatic" and omega is None:
        raise ValueError(f"omega is required for the {model} model")
    angular_frequency = 0.0 if model == "quasistatic" else float(omega)

    if width:
        half_width = width * GAMMA / 2.0
        radii1 = (radius1 - half_width, radius1 + half_width)
        radii2 = (radius2 - half_width, radius2 + half_width)
        radius_pairs = tuple(product(radii1, radii2))
        radius_weight = 0.25
    else:
        radius_pairs = ((radius1, radius2),)
        radius_weight = 1.0

    if model != "approx_retarded":
        results = [
            _pair_integral(
                local_displacement,
                current_radius1,
                current_radius2,
                parallel=parallel,
                quasistatic=model == "quasistatic",
                omega=angular_frequency,
            )
            for current_radius1, current_radius2 in radius_pairs
        ]
        value = torch.stack(results).mean(dim=0)
    else:
        distance_squared = torch.sum(local_displacement**2, dim=-1)
        near = distance_squared < (15e-3*Rt) ** 2
        near_indices = torch.nonzero(near, as_tuple=False).flatten()
        far_indices = torch.nonzero(~near, as_tuple=False).flatten()
        value = torch.zeros(
            local_displacement.shape[0],
            dtype=torch.complex128,
            device=local_displacement.device,
        )
        for current_radius1, current_radius2 in radius_pairs:
            if near_indices.numel():
                value[near_indices] += radius_weight * _pair_integral(
                    local_displacement[near_indices],
                    current_radius1,
                    current_radius2,
                    parallel=parallel,
                    quasistatic=False,
                    omega=angular_frequency,
                )
            if far_indices.numel():
                far_displacement = local_displacement[far_indices]
                approximation = (
                    approx_retarded.L_parallel
                    if parallel
                    else approx_retarded.L_orthogonal
                )
                value[far_indices] += radius_weight * approximation(
                    angular_frequency,
                    far_displacement[:, 0],
                    far_displacement[:, 1],
                    far_displacement[:, 2],
                    current_radius1,
                    current_radius2,
                    device=local_displacement.device,
                )

    value = value.to(torch.complex128)
    #value = value * MU_0
    return torch.where(zero_displacement, torch.zeros_like(value), value)


def mutual_inductance(
    *,
    displacement: tuple[float, float, float] | Tensor,
    r1: float,
    r2: float,
    width: float,
    orientation1: Orientation,
    orientation2: Orientation,
    model: InteractionModel = "quasistatic",
    omega: float | None = None, Rt: float | None,
    device: torch.device | str | None = None,
) -> Tensor:
    """Calculate mutual inductance for one pair of rings."""
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    delta = torch.as_tensor(displacement, dtype=torch.float64, device=target_device)
    if not torch.count_nonzero(delta).item():
        return torch.zeros((), dtype=torch.complex128, device=target_device)

    return _mutual_for_pairs(
        delta.unsqueeze(0),
        orientation1,
        orientation2,
        radius1=r1,
        radius2=r2,
        width=width,
        model=model,
        omega=omega, Rt=Rt
    )[0]


def mutual_inductance_matrix(
    centers: Tensor,
    spacings: tuple[float, float, float] | Tensor,
    orientations: tuple[Orientation, ...] | list[Orientation],
    *,
    radius: float,
    width: float,
    model: InteractionModel = "quasistatic",
    omega: float | None = None, Rt: float | None = None
) -> Tensor:
    """Build the symmetric dense mutual-inductance matrix."""
    device = centers.device
    n_rings = centers.shape[0]
    matrix = torch.zeros(
        (n_rings, n_rings), dtype=torch.complex128, device=device
    )
    if n_rings < 2:
        return matrix

    scales = torch.as_tensor(spacings, dtype=torch.float64, device=device) / 2.0
    physical_centers = centers.to(torch.float64) * scales
    rows, cols = torch.triu_indices(n_rings, n_rings, offset=1, device=device)
    displacements = physical_centers[cols] - physical_centers[rows]

    orientation_ids = torch.tensor(
        [{"x": 0, "y": 1, "z": 2}[axis] for axis in orientations],
        dtype=torch.int64,
        device=device,
    )
    axis_ids = {"x": 0, "y": 1, "z": 2}
    pairs = sorted(set(product(set(orientations), repeat=2)))
    if model == "approx_retarded":
        if omega is None:
            raise ValueError("omega is required for the approx_retarded model")
        pair_keys = []
        pair_indices = []
        for orientation1, orientation2 in pairs:
            mask = (
                (orientation_ids[rows] == axis_ids[orientation1])
                & (orientation_ids[cols] == axis_ids[orientation2])
            )
            selected = torch.nonzero(mask, as_tuple=False).flatten()
            if not selected.numel():
                continue
            parallel, local_displacements = _transform_displacement(
                displacements[selected], orientation1, orientation2
            )
            pair_keys.append(
                torch.cat(
                    (
                        torch.full(
                            (local_displacements.shape[0], 1),
                            parallel,
                            dtype=torch.int8,
                            device=device,
                        ),
                        local_displacements,
                    ),
                    dim=1,
                )
            )
            pair_indices.append(selected)

        keys = torch.cat(pair_keys, dim=0)
        unique_keys, inverse = torch.unique(
            keys, dim=0, return_inverse=True
        )
        unique_values = torch.empty(
            unique_keys.shape[0],
            dtype=torch.complex128,
            device=device,
        )
        local_displacements = unique_keys[:, 1:]
        distance_squared = torch.sum(local_displacements**2, dim=1)
        near_mask = distance_squared < (Rt*15e-3) ** 2
        parallel_mask = unique_keys[:, 0].bool()
        for is_parallel, orientation2 in (
            (True, "z"),
            (False, "y"),
        ):
            indices = torch.nonzero(
                (parallel_mask == is_parallel) & near_mask,
                as_tuple=False,
            ).flatten()
            if not indices.numel():
                continue
            unique_values[indices] = torch.cat(
                [
                    _mutual_for_pairs(
                        unique_keys[batch, 1:],
                        "z",
                        orientation2,
                        radius1=radius,
                        radius2=radius,
                        width=width,
                        model=model,
                        omega=omega, Rt=Rt
                    )
                    for batch in indices.split(_PAIR_BATCH_SIZE)
                ]
            )

        far_indices = torch.nonzero(~near_mask, as_tuple=False).flatten()
        if far_indices.numel():
            far_values = np.zeros(
                far_indices.numel(),
                dtype=np.complex128,
            )
            if width:
                half_width = width * GAMMA / 2.0
                radius_pairs = tuple(
                    product(
                        (
                            radius - half_width,
                            radius + half_width,
                        ),
                        (
                            radius - half_width,
                            radius + half_width,
                        ),
                    )
                )
                radius_weight = 0.25
            else:
                radius_pairs = ((radius, radius),)
                radius_weight = 1.0

            far_displacements = local_displacements[
                far_indices
            ].detach().cpu().numpy()
            far_parallel = parallel_mask[far_indices].detach().cpu().numpy()
            frequency = float(omega)
            k = frequency / C
            distance = np.linalg.norm(far_displacements, axis=1)
            db = np.linalg.norm(far_displacements[:, :2], axis=1)
            theta = np.arctan2(db, far_displacements[:, 2])
            phi = np.arctan2(
                far_displacements[:, 1],
                far_displacements[:, 0],
            )

            for current_radius1, current_radius2 in radius_pairs:
                for is_parallel in (True, False):
                    group = far_parallel == is_parallel
                    if not np.any(group):
                        continue
                    group_distance = distance[group]
                    group_theta = theta[group]
                    group_phi = phi[group]
                    group_values = np.zeros(
                        group_distance.shape,
                        dtype=np.complex128,
                    )
                    phase = np.exp(1j * k * group_distance)
                    if is_parallel:
                        interpolators = (
                            numpy_approx_retarded._get_recurrent_interps_par(
                                current_radius1,
                                current_radius2,
                                k,
                                3,
                            )
                        )
                        for n in range(1, 4):
                            group_values += (
                                interpolators[n](group_theta)
                                / group_distance**n
                            )
                    else:
                        interpolators = (
                            numpy_approx_retarded._get_recurrent_interps_ort(
                                current_radius1,
                                current_radius2,
                                k,
                                3,
                                5,
                            )
                        )
                        for n in range(1, 4):
                            group_values += (
                                numpy_approx_retarded.Ln_at_point(
                                    interpolators,
                                    5,
                                    group_theta,
                                    group_phi,
                                    n,
                                )
                                / group_distance**n
                            )
                    far_values[group] += (
                        radius_weight * group_values * phase
                    )
            unique_values[far_indices] = torch.as_tensor(
                far_values,
                dtype=torch.complex128,
                device=device,
            )

        selected = torch.cat(pair_indices)
        values = unique_values[inverse]
        pair_rows, pair_cols = rows[selected], cols[selected]
        matrix[pair_rows, pair_cols] = values
        matrix[pair_cols, pair_rows] = values
        return matrix

    for orientation1, orientation2 in pairs:
        mask = (
            (orientation_ids[rows] == axis_ids[orientation1])
            & (orientation_ids[cols] == axis_ids[orientation2])
        )
        selected = torch.nonzero(mask, as_tuple=False).flatten()
        if not selected.numel():
            continue
        values = torch.cat(
            [
                _mutual_for_pairs(
                    displacements[batch],
                    orientation1,
                    orientation2,
                    radius1=radius,
                    radius2=radius,
                    width=width,
                    model=model,
                    omega=omega, Rt=Rt
                )
                for batch in selected.split(_PAIR_BATCH_SIZE)
            ]
        )
        pair_rows, pair_cols = rows[selected], cols[selected]
        matrix[pair_rows, pair_cols] = values
        matrix[pair_cols, pair_rows] = values

    return matrix

_canon_kernel_cache: dict[tuple, tuple[Tensor, Tensor]] = {}

@dataclass(frozen=True)
class _GridSpec:
    shape: tuple[int, int, int]
    start: tuple[int, int, int]


@dataclass(frozen=True)
class _FFTKernel:
    target_shape: tuple[int, int, int]
    source_shape: tuple[int, int, int]
    fft_shape: tuple[int, int, int]
    spectrum: Tensor


class TorchLinearOperator:
    def __init__(self, size: int, device: torch.device):
        self.shape = (size, size)
        self.device = device
        self.dtype = torch.complex128
        self._matvec = None
        
    def set_matvec(self, matvec) -> None:
        self._matvec = matvec

    def __matmul__(self, vector: Tensor) -> Tensor:
        if self._matvec is None:
            raise RuntimeError("operator matvec has not been initialized")
        return self._matvec(vector)


def _grid_spec(
    orientation: Orientation,
    counts: tuple[int, int, int],
    meta_atom_type: str,
) -> _GridSpec:
    normal_axis = "xyz".index(orientation)
    shape = []
    start = []
    for axis, count in enumerate(counts):
        if axis != normal_axis or meta_atom_type == "center":
            shape.append(count)
            start.append(1)
        elif meta_atom_type == "border":
            shape.append(count + 1)
            start.append(0)
        elif meta_atom_type == "open":
            shape.append(max(count - 1, 0))
            start.append(2)
        else:
            shape.append(count)
            start.append(1)
    return _GridSpec(tuple(shape), tuple(start))


def _fft_size(length: int) -> int:
    return 1 << (length - 1).bit_length()

def _orientation_frame(target: Orientation, source: Orientation) -> tuple[tuple[int, int, int], ...]:
    _, transformed = _transform_displacement(torch.eye(3, dtype=torch.float64), target, source)
    return tuple(tuple(row) for row in transformed.t().to(torch.int64).tolist())

def _permuted_view(array: Tensor, perm: tuple[int, int, int],
                   flips: tuple[bool, bool, bool]) -> Tensor:
    flip_dims = [b for b, f in enumerate(flips) if f]
    if flip_dims:
        array = torch.flip(array, dims=flip_dims)
    inverse = tuple(sorted(range(3), key=lambda a: perm[a]))
    return array.permute(inverse)

def _kernel_real_array(
    target: Orientation, source: Orientation,
    target_spec: _GridSpec, source_spec: _GridSpec, *,
    spacings: tuple[float, float, float], radius: float, width: float,
    model: InteractionModel, omega: float | None, Rt: float | None,
    device: torch.device,
) -> tuple[Tensor, tuple[int, int, int]]:
    target_shape = target_spec.shape
    source_shape = source_spec.shape
    kernel_shape = tuple(target_shape[a] + source_shape[a] - 1 for a in range(3))
    delta_axes = [
        2 * (source_shape[a] - 1 - torch.arange(kernel_shape[a], device=device))
        + source_spec.start[a] - target_spec.start[a]
        for a in range(3)
    ]
    delta_grid = torch.stack(torch.meshgrid(*delta_axes, indexing="ij"), dim=-1)
    scale = torch.tensor(spacings, dtype=torch.float64, device=device) / 2.0
    displacements = delta_grid.reshape(-1, 3).to(torch.float64) * scale
    if model == "approx_retarded":
        if omega is None:
            raise ValueError("omega is required for the approx_retarded model")
        parallel, local_displacements = _transform_displacement(displacements, target, source)
        distance_squared = torch.sum(local_displacements**2, dim=1)
        near_mask = distance_squared < (Rt * 15e-3) ** 2
        parallel_mask = torch.full(
            (local_displacements.shape[0],), parallel, dtype=torch.bool, device=device
        )
        kernel_values = torch.empty(
            local_displacements.shape[0], dtype=torch.complex128, device=device
        )
        for is_parallel, orientation2 in ((True, "z"), (False, "y")):
            indices = torch.nonzero(
                (parallel_mask == is_parallel) & near_mask, as_tuple=False
            ).flatten()
            if not indices.numel():
                continue
            kernel_values[indices] = torch.cat(
                [
                    _mutual_for_pairs(
                        local_displacements[batch], "z", orientation2,
                        radius1=radius, radius2=radius, width=width,
                        model=model, omega=omega, Rt=Rt,
                    )
                    for batch in indices.split(_PAIR_BATCH_SIZE)
                ]
            )
        far_indices = torch.nonzero(~near_mask, as_tuple=False).flatten()
        if far_indices.numel():
            numpy_displacements = local_displacements[far_indices].detach().cpu().numpy()
            numpy_parallel = parallel_mask[far_indices].detach().cpu().numpy()
            far_values = np.asarray(
                [
                    0.0j
                    if np.all(displacement == 0)
                    else numpy_coupling_operator._cached_mutual_inductance(
                        model, float(omega), *displacement,
                        radius, radius, bool(is_parallel), width, 1.0,
                    )
                    for displacement, is_parallel in zip(numpy_displacements, numpy_parallel)
                ],
                dtype=np.complex128,
            )
            kernel_values[far_indices] = torch.as_tensor(
                far_values, dtype=torch.complex128, device=device
            )
        kernel = kernel_values.reshape(kernel_shape)
    else:
        kernel_parts = [
            _mutual_for_pairs(
                batch, target, source,
                radius1=radius, radius2=radius, width=width,
                model=model, omega=omega, Rt=Rt,
            )
            for batch in displacements.split(_PAIR_BATCH_SIZE)
        ]
        kernel = torch.cat(kernel_parts).reshape(kernel_shape)
    return kernel, kernel_shape

def _build_fft_kernel(
    target: Orientation, source: Orientation,
    target_spec: _GridSpec, source_spec: _GridSpec, *,
    spacings: tuple[float, float, float], radius: float, width: float,
    model: InteractionModel, omega: float | None, Rt: float | None,
    device: torch.device,
) -> _FFTKernel:
    spacings = tuple(float(v) for v in spacings)
    frame = _orientation_frame(target, source)
    ct, cs = ("z", "z") if target == source else ("z", "y")
    perm, flips = [], []
    cts, css, ctt, cst, csp = [], [], [], [], []
    for b in range(3):                                   # canonical axis b <- pair axis a
        a = next(a for a in range(3) if frame[b][a] != 0)
        perm.append(a)
        flips.append(frame[b][a] < 0)
        cts.append(target_spec.shape[a]); css.append(source_spec.shape[a])
        ctt.append(target_spec.start[a]); cst.append(source_spec.start[a])
        csp.append(spacings[a])
    cts, css, ctt, cst, csp = tuple(cts), tuple(css), tuple(ctt), tuple(cst), tuple(csp)

    key = (ct, cs, cts, css, ctt, cst, csp, radius, width, model, omega, Rt, device)
    entry = _canon_kernel_cache.get(key)
    if entry is None:
        real, kshape = _kernel_real_array(
            ct, cs, _GridSpec(cts, ctt), _GridSpec(css, cst),
            spacings=csp, radius=radius, width=width, model=model,
            omega=omega, Rt=Rt, device=device,
        )
        entry = (real, torch.fft.fftn(real, s=tuple(_fft_size(n) for n in kshape)))
        _canon_kernel_cache[key] = entry
    real, canon_spec = entry
    kernel_shape = tuple(target_spec.shape[a] + source_spec.shape[a] - 1 for a in range(3))
    fft_shape = tuple(_fft_size(n) for n in kernel_shape)
    inverse = tuple(sorted(range(3), key=lambda a: perm[a]))
    if any(flips):
        spectrum = torch.fft.fftn(_permuted_view(real, tuple(perm), tuple(flips)), s=fft_shape)
    else:
        spectrum = canon_spec.permute(inverse)
    return _FFTKernel(target_spec.shape, source_spec.shape, fft_shape, spectrum)

def clear_cache() -> None:
    """Clear the torch operator's canonical-kernel cache."""
    _canon_kernel_cache.clear()

def build_fft_operator(
    centers: Tensor,
    orientations: tuple[Orientation, ...] | list[Orientation],
    *,
    counts: tuple[int, int, int],
    spacings: tuple[float, float, float],
    type: str,
    radius: float,
    width: float,
    model: InteractionModel = "quasistatic",
    omega: float | None = None, Rt: float | None=None
) -> TorchLinearOperator:
    """Build FFT convolution for mutual induction on the centers' device."""
    device = centers.device
    n_rings = centers.shape[0]
    active_orientations = tuple(axis for axis in "xyz" if axis in orientations)
    specs = {
        axis: _grid_spec(axis, counts, type) for axis in active_orientations
    }
    active_indices = {}
    for axis in active_orientations:
        active = torch.tensor(
            [i for i, current in enumerate(orientations) if current == axis],
            dtype=torch.int64,
            device=device,
        )
        origin = torch.tensor(specs[axis].start, dtype=torch.int64, device=device)
        indices = (centers[active].to(torch.int64) - origin) // 2
        active_indices[axis] = (
            active,
            tuple(indices[:, dimension] for dimension in range(3)),
        )
    _canon_kernel_cache.clear()  
    kernels = {}
    for target, source in product(active_orientations, repeat=2):
        kernels[target, source] = _build_fft_kernel(
            target,
            source,
            specs[target],
            specs[source],
            spacings=spacings,
            radius=radius,
            width=width,
            model=model,
            omega=omega, Rt=Rt,
            device=device,
        )
    _canon_kernel_cache.clear()  

    def matvec(vector: Tensor) -> Tensor:
        vector = vector.to(device=device, dtype=torch.complex128).reshape(-1)
        source_grids = {}
        for axis in active_orientations:
            active, indices = active_indices[axis]
            grid = torch.zeros(specs[axis].shape, dtype=torch.complex128, device=device)
            grid[indices] = vector[active]
            source_grids[axis] = grid

        result = torch.zeros(n_rings, dtype=torch.complex128, device=device)
        for target in active_orientations:
            accumulated = torch.zeros(
                specs[target].shape, dtype=torch.complex128, device=device
            )
            for source in active_orientations:
                kernel = kernels[target, source]
                convolution = torch.fft.ifftn(
                    torch.fft.fftn(source_grids[source], s=kernel.fft_shape)
                    * kernel.spectrum
                )
                start = tuple(size - 1 for size in kernel.source_shape)
                crop = tuple(
                    slice(start[axis], start[axis] + kernel.target_shape[axis])
                    for axis in range(3)
                )
                accumulated += convolution[crop]
            active, indices = active_indices[target]
            result[active] = accumulated[indices]
        return result

    operator = TorchLinearOperator(n_rings, device)
    operator.set_matvec(matvec)
    return operator