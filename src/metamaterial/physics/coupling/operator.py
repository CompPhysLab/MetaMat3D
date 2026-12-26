from functools import lru_cache
from typing import Literal
import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
from itertools import product
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.sparse.linalg import LinearOperator
from . import approx_retarded, full_retarded, quasistatic

mu_0 = 4 * np.pi * 1e-7
gamma = 0.7 #gamma-factor
interaction_model = Literal["quasistatic", "full_retarded", "approx_retarded"]
Orientation = Literal["x", "y", "z"]
FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
StrArray = NDArray[np.str_]
IntArray = NDArray[np.int16]

_MODELS = {
    "quasistatic": quasistatic,
    "full_retarded": full_retarded,
    "approx_retarded": approx_retarded,
}

def _transform_coordinates(dx: float,dy: float, dz: float,
                           orientation1: Orientation, orientation2: Orientation
                           ) -> tuple[bool, float, float, float]:
    """Transforms displacement into local coordinates expected by the model

    Parameters
    ----------
    dx, dy, dz : float
        Displacement coordinates in the global frame
    orientation1, orientation2 : Orientation
        Orientations of the two rings, each one of 'x', 'y', 'z'
    
    Returns
    -------
        parallel : bool
            Whether the rings have the same orientation
        x, y, z : float
            Transformed displacement coordinates

    Notes
    -----
        1. Parallel rings' coordinates convert to the coordinates of pair of rings with orientations 'z'
        2. Orthogonal rings' coordinates convert to the coordinates of pair of rings with orientations 'z' and 'y'
    """
    if orientation1 == orientation2:
        if orientation1 == "z":
            return True, dx, dy, dz
        if orientation1 == "y":
            return True, dx, -dz, dy
        return True, -dz, dy, dx

    if orientation1 == "z":
        if orientation2 == "y":
            return False, dx, dy, dz
        return False, dy, dx, dz

    if orientation1 == "y":
        if orientation2 == "z":
            return False, dx, dz, dy
        return False, -dz, dx, dy

    if orientation2 == "z":
        return False, dy, dz, dx
    return False, dz, dy, dx

def _mutual_inductance(model: interaction_model, omega: float | None,
                       x: float, y: float, z: float,
                       r1: float, r2: float, parallel: bool, width: float = 0.0, Rt: float | None = None) -> complex:
    """Calculates the mutual inductance

    Parameters
    ----------
    model : interaction_model
        Interaction model to use for the calculation
    omega : float | None
        Angular frequency (required for non-quasistatic models)
    x, y, z : float
        Local coordinates
    r1, r2 : float
        Radii of the two rings
    parallel : bool
        Whether the rings are parallel
    width : float, optional
        Width of the strip, by default 0
    Rt : float | None
        Approximation distance parameter (required for approx retarded model)

    Returns
    -------
    complex
        Mutual inductance between the two rings
    """
    module = _MODELS[model]
    function_name = "L_parallel" if parallel else "L_orthogonal"
    if model == "approx_retarded" and x**2 + y**2 + z**2 < (15*1e-3*Rt)**2:
        module = full_retarded
    function = getattr(module, function_name)
    if model == "quasistatic":
        args = (x, y, z)
    else:
        args = (omega, x, y, z)
    if width:
        w = width * gamma
        r1_values = (r1 - w / 2, r1 + w / 2)
        r2_values = (r2 - w / 2, r2 + w / 2)
        values = [
            function(*args, radius1, radius2)
            for radius1 in r1_values
            for radius2 in r2_values
        ]

        return complex(sum(values) / 4)
    return complex(function(*args, r1, r2))

def _octant_sign(parallel: bool, x: float, y: float, z: float) -> int:
    """Sign relating M(x,y,z) to M(|x|,|y|,|z|) in the canonical frame

    Parameters
    ----------
    parallel : bool
        Whether the canonical pair is ('z','z') (True) or ('z','y') (False)
    x, y, z : float
        Canonical displacement coordinates

    Returns
    -------
    int
        +1 or -1. Parallel kernels are even in every axis; the orthogonal
        kernel is even in x and odd in y and z
    """
    if parallel:
        return 1
    sign = 1
    if y < 0.0:
        sign = -sign
    if z < 0.0:
        sign = -sign
    return sign

# @lru_cache(maxsize=100_000)
# def _cached_mutual_inductance(model: interaction_model, omega: float | None,
#                               x: float, y: float, z: float,
#                               r1: float, r2: float, parallel: bool, width: float, Rt: float | None
#                               ) -> complex:
#     """Cache the resulting mutual inductance for performance with local coordinates"""
#     return _mutual_inductance(model, omega, x, y, z, r1, r2, parallel, width, Rt)

@lru_cache(maxsize=100_000)
def _cached_mutual_inductance_octant(model: interaction_model, omega: float | None,
                                     ax: float, ay: float, az: float,
                                     r1: float, r2: float, parallel: bool,
                                     width: float, Rt: float | None) -> complex:
    """Cached mutual inductance evaluated on the positive octant (ax,ay,az >= 0)"""
    return _mutual_inductance(model, omega, ax, ay, az, r1, r2, parallel, width, Rt)

def _cached_mutual_inductance(model: interaction_model, omega: float | None,
                              x: float, y: float, z: float,
                              r1: float, r2: float, parallel: bool,
                              width: float, Rt: float | None) -> complex:
    """Cached mutual inductance with reflection symmetry folded into the key"""

    sign = _octant_sign(parallel, x, y, z)
    base = _cached_mutual_inductance_octant(
        model, omega, abs(x), abs(y), abs(z), r1, r2, parallel, width, Rt
    )
    return base if sign == 1 else -base

def mutual_inductance(*, displacement: IntArray, spacings: FloatArray,
                      r1: float, r2: float, width: float,
                      orientation1: Orientation, orientation2: Orientation,
                      model: interaction_model = "quasistatic", omega: float | None = None, Rt: float | None = None) -> complex:
    """Calculates mutual inductance M12

    Parameters
    ----------
    displacement : IntArray
        Vector from the center of ring 1 to the center of ring 2
    spacings : FloatArray
        Lattice diameters, shape (3), containing Dx, Dy, Dz
    r1, r2 : float
        Radii of the two rings
    width : float
        Width of the strip
    orientation1, orientation2 : Orientation
        Orientations of the two rings, each one of 'x', 'y', 'z'
    model : interaction_model, optional
        Interaction model to use for the calculation (default: 'quasistatic')
    omega : float | None, optional
        Angular frequency; required for non-quasistatic models
    Rt : float | None
        Approximation distance parameter (required for approx retarded model)

    Returns
    -------
    complex
        Mutual inductance between the two rings
    """
    displacement = np.asarray(displacement, dtype=np.float64)
    spacings = np.asarray(spacings, dtype=np.float64)

    dx, dy, dz = displacement * spacings / 2
    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        return 0.0 + 0.0j

    parallel, x, y, z = _transform_coordinates(dx, dy, dz, orientation1, orientation2)
    mutual_inductance = _cached_mutual_inductance(model, None if omega is None else float(omega),
                                                  x, y, z, r1, r2, parallel, width, Rt)
    #return complex(mu_0 * mutual_inductance)
    return complex(mutual_inductance)

def mutual_inductance_matrix(centers: IntArray, spacings: FloatArray, orientations: StrArray, *,
                             radius: float, width: float,
                             model: interaction_model = "quasistatic", omega: float | None = None,
                             Rt: float | None = None
                             ) -> ComplexArray:
    """Builds the symmetric mutual-inductance matrix

    Parameters
    ----------
    centers : IntArray
        Ring centers, shape (N, 3)
    spacings : FloatArray
        Lattice diameters, shape (3), containing Dx, Dy, Dz
    orientations : StrArray
        Ring orientations, shape (N,), containing 'x', 'y', 'z'
    radius : float
        Common mean ring radius
    width : float
        Common width of the strip
    model : interaction_model
        Interaction model
    omega : float | None
        Angular frequency; required by non-quasistatic models
    Rt : float | None
        Approximation distance parameter (required for approx retarded model)

    Returns:
        Complex matrix of shape (N, N), with a zero diagonal
    """
    n_rings = len(centers)
    matrix = np.zeros((n_rings, n_rings), dtype=np.complex128)

    for i in range(n_rings):
        for j in range(i + 1, n_rings):
            displacement = centers[j] - centers[i]
            value = mutual_inductance(displacement=displacement, spacings = spacings,
                                      r1=radius, r2=radius, width=width,
                                      orientation1=str(orientations[i]), orientation2=str(orientations[j]),
                                      model=model, omega=omega, Rt=Rt)
            matrix[i, j] = value
            matrix[j, i] = value
    return matrix

def clear_cache() -> None:
    """Clear the operator's mutual-inductance cache"""
    _cached_mutual_inductance.cache_clear()
    _canon_kernel_cache.clear()

@dataclass(frozen=True, slots=True)
class _FFTKernel:
    target: Orientation
    source: Orientation
    target_shape: tuple[int, int, int]
    source_shape: tuple[int, int, int]
    fft_shape: tuple[int, int, int]
    spectrum: np.ndarray

_canon_kernel_cache: dict[tuple, tuple[ComplexArray, ComplexArray]] = {}

def _grid_shape_and_start(orientation: Orientation,
                          counts: tuple[int, int, int], type: str
                          ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Returns FFT-grid shape and integer-coordinate start"""

    normal_axis = "xyz".index(orientation)
    shape = []
    start = []

    for axis, count in enumerate(counts):
        if axis != normal_axis or type == "center":
            shape.append(count)
            start.append(1)

        elif type == "border":
            shape.append(count + 1)
            start.append(0)

        else:
            shape.append(max(count - 1, 0))
            start.append(2)

    return tuple(shape), tuple(start)

def _orientation_frame(target: Orientation, source: Orientation) -> np.ndarray:
    """Builds the signed-permutation matrix Q that maps pair displacements
    to local coordinates

    Parameters
    ----------
    target, source : Orientation
        Orientations of the two rings, each one of 'x', 'y', 'z'

    Returns
    -------
    frame : np.ndarray
        3x3 matrix with exactly one nonzero entry (±1) per row and per column
        Row b gives the local axis b; column a is the pair axis that feeds it
        frame[b, a] = ±1 encodes the sign of the mapping

    Notes
    -----
    This is the matrix form of ``_transform_coordinates``: for any displacement
    r = (dx, dy, dz), the local displacement is r_local = Q @ r
    """
    frame = np.empty((3, 3))
    for j in range(3):
        axis = [0.0, 0.0, 0.0]; axis[j] = 1.0
        _, x, y, z = _transform_coordinates(*axis, target, source)
        frame[:, j] = (x, y, z)
    return frame

def _permuted_view(array: ComplexArray, perm: tuple[int, int, int],
                   flips: tuple[bool, bool, bool]) -> ComplexArray:
    """Returns a view of ``array`` with local axes reversed and transposed
    to the pair's axis order"""
    slices = tuple(slice(None, None, -1) if f else slice(None) for f in flips)
    return array[slices].transpose(tuple(int(i) for i in np.argsort(perm)))

def _kernel_real_array(target, source, target_shape, source_shape, target_start, source_start, *,
                       spacings, radius, width, model, omega, Rt=None, cutoff=None):
    """Fills the real-space mutual-inductance kernel for a pair of orientations

    Parameters
    ----------
    target, source : Orientation
        'x', 'y' or 'z'
    target_shape, source_shape : tuple[int, int, int]
        FFT-grid shapes for target and source
    target_start, source_start : tuple[int, int, int]
        Integer-coordinate starts for target and source grids
    spacings : tuple[float, float, float]
        Lattice diameters, shape (3), containing Dx, Dy, Dz
    radius : float
        Mean radius of the ring
    width : float
        Width of the strip
    model : interaction_model
        Interaction model ('quasistatic', 'full_retarded', or 'approx_retarded')
    omega : float | None
        Angular frequency; required by non-quasistatic models
    Rt : float | None
        Approximation distance parameter (required by approx_retarded model)
    cutoff : float | None
        Cutoff distance for the kernel; if None, no cutoff is applied

    Returns
    -------
    kernel : ComplexArray
        Real-space kernel, shape (target_shape + source_shape - 1)
    kernel_shape : tuple[int, int, int]
        Shape of the kernel
    """
    kernel_shape = tuple(nt + ns - 1 for nt, ns in zip(target_shape, source_shape))
    delta_axes = [2 * (source_shape[a] - 1 - np.arange(kernel_shape[a]))
                  + source_start[a] - target_start[a] for a in range(3)]
    displacement = np.stack(np.meshgrid(*delta_axes, indexing="ij"), axis=-1)
    kernel = np.empty(kernel_shape, dtype=np.complex128)
    for index in np.ndindex(kernel_shape):
        delta = displacement[index]
        if cutoff is not None and np.linalg.norm(delta) > cutoff:
            kernel[index] = 0.0 + 0.0j; continue
        kernel[index] = mutual_inductance(displacement=delta, spacings=spacings,
                                          r1=radius, r2=radius, width=width,
                                          orientation1=target, orientation2=source,
                                          model=model, omega=omega, Rt=Rt)
    return kernel, kernel_shape

def _build_fft_kernel(target: Orientation, source: Orientation,
                      target_shape: tuple[int, int, int], source_shape: tuple[int, int, int],
                      target_start: tuple[int, int, int], source_start: tuple[int, int, int], *,
                      spacings: FloatArray, radius: float, width: float,
                      model: interaction_model, omega: float | None, Rt: float | None = None,
                      cutoff: float | None = None) -> _FFTKernel:
    """Builds FFT kernel for a pair of orientations with caching
    
    Parameters
    ----------
    target, source : Orientation
        'x', 'y' or 'z'
    target_shape, source_shape : tuple[int, int, int]
        FFT-grid shape
    target_start, source_start : tuple[int, int, int]
        start coordinate
    spacings : tuple[float, float, float]
        Lattice diameters, shape (3), containing Dx, Dy, Dz
    radius : float
        Radius of the ring
    width : float
        Width of the strip
    model : interaction_model
        Interaction model
    omega : float | None
        Angular frequency; required by non-quasistatic models
    Rt : float | None
        Approximation distance parameter (required for approx retarded model)
    cutoff : float | None
        Cutoff distance for the kernel; if None, no cutoff is applied

    Returns
    -------
    _FFTKernel
        FFT kernel for the pair of orientations
    """
    spacings = tuple(float(v) for v in spacings)
    frame = _orientation_frame(target, source)
    ct, cs = ("z", "z") if target == source else ("z", "y")
    perm, flips = [], []
    cts, css, ctt, cst, csp = [], [], [], [], []
    for b in range(3):
        a = int(np.flatnonzero(frame[b])[0])
        perm.append(a)
        flips.append(frame[b, a] < 0)
        cts.append(target_shape[a])
        css.append(source_shape[a])
        ctt.append(target_start[a])
        cst.append(source_start[a])
        csp.append(spacings[a])
    cts, css, ctt, cst, csp = tuple(cts), tuple(css), tuple(ctt), tuple(cst), tuple(csp)

    key = (ct, cs, cts, css, ctt, cst, csp, radius, width, model, omega, Rt, cutoff)
    entry = _canon_kernel_cache.get(key)
    if entry is None:
        real, kshape = _kernel_real_array(ct, cs, cts, css, ctt, cst, spacings=csp,
                                          radius=radius, width=width, model=model,
                                          omega=omega, Rt=Rt, cutoff=cutoff)
        entry = (real, fftn(real, s=tuple(next_fast_len(n) for n in kshape)))
        _canon_kernel_cache[key] = entry
    real, canon_spec = entry

    kernel_shape = tuple(nt + ns - 1 for nt, ns in zip(target_shape, source_shape))
    fft_shape = tuple(next_fast_len(n) for n in kernel_shape)
    if any(flips):
        spectrum = fftn(_permuted_view(real, tuple(perm), tuple(flips)), s=fft_shape)
    else:
        spectrum = canon_spec.transpose(tuple(int(i) for i in np.argsort(perm)))
    return _FFTKernel(target=target, source=source, target_shape=target_shape,
                      source_shape=source_shape, fft_shape=fft_shape, spectrum=spectrum)

def build_fft_operator(centers: IntArray, orientations: StrArray, *,
                       counts: tuple[int, int, int], spacings: tuple[float, float, float],
                       type: str, radius: float, width: float,
                       model: interaction_model = "quasistatic", omega: float | None = None,
                       Rt: float | None = None, cutoff : float | None = None) -> LinearOperator:
    """Builds a linear operator for the mutual-inductance matrix using FFT-based convolution

    Parameters
    ----------
    centers : IntArray
        Centers of the active rings, shape (N, 3)
    orientations : StrArray
        Orientations of the active rings, shape (N,)
    counts : tuple[int, int, int]
        Number of cells along each axis (Nx, Ny, Nz)
    spacings : tuple[float, float, float]
        Lattice diameters, shape (3), containing Dx, Dy, Dz
    type : str
        Type of the grid ('center', 'border', or 'open')
    radius: float
        Mean radius of the ring
    width: float
        Width of the strip
    model: interaction_model
        Interaction model
    omega: float | None
        Angular frequency; required by non-quasistatic models
    Rt : float | None
        Approximation distance parameter (required for approx retarded model)
    cutoff : float | None
        Cutoff distance for the kernel; if None, no cutoff is applied
    """
    centers = np.asarray(centers)
    orientations = np.asarray(orientations).astype("U1")
    spacings = tuple(float(v) for v in spacings)

    if model == "quasistatic" and omega is not None:
        omega = None

    unique_orientations = tuple(axis for axis in "xyz" if np.any(orientations == axis))

    grid_metadata = {axis: _grid_shape_and_start(axis, counts, type) for axis in unique_orientations}

    active_indices = {}
    for axis in unique_orientations:
        shape, start = grid_metadata[axis]
        active = np.flatnonzero(orientations == axis)
        axis_centers = centers[active].astype(np.int16, copy=False)
        relative = axis_centers - np.asarray(start, dtype=np.int16)
        indices_array = relative // 2
        indices = tuple(indices_array[:, dim] for dim in range(3))
        active_indices[axis] = (active, indices)

    _canon_kernel_cache.clear()
    kernels = {}
    for target, source in product(unique_orientations, repeat=2):
        target_shape, target_origin = grid_metadata[target]
        source_shape, source_origin = grid_metadata[source]
        kernels[target, source] = _build_fft_kernel(
            target, source,
            target_shape, source_shape,
            target_origin, source_origin,
            spacings=spacings, radius=radius, width=width,
            model=model, omega=omega, Rt=Rt, cutoff=cutoff)
    _canon_kernel_cache.clear()

    def matvec(vector: np.ndarray) -> np.ndarray:
        '''Defines the matrix-vector product for the linear operator'''
        vector = np.asarray(vector, dtype=np.complex128).reshape(-1)
        result = np.zeros(len(vector), dtype=np.complex128)
        source_grids = {}

        for axis in unique_orientations:
            shape, _ = grid_metadata[axis]
            active, indices = active_indices[axis]
            grid = np.zeros(shape, dtype=np.complex128)
            grid[indices] = vector[active]
            source_grids[axis] = grid

        for target in unique_orientations:
            target_shape, _ = grid_metadata[target]
            accumulated = np.zeros(target_shape, dtype=np.complex128)

            for source in unique_orientations:
                kernel = kernels[target, source]
                source_grid = source_grids[source]
                convolution = ifftn(
                    fftn(source_grid, s=kernel.fft_shape) * kernel.spectrum)
                start = tuple(n - 1 for n in kernel.source_shape)
                stop = tuple(start[d] + kernel.target_shape[d] for d in range(3))
                crop = tuple(slice(start[d], stop[d]) for d in range(3))
                accumulated += convolution[crop]

            active, indices = active_indices[target]
            result[active] = accumulated[indices]

        return result
    
    n = len(centers)

    return LinearOperator(shape=(n, n), matvec=matvec, dtype=np.complex128)
