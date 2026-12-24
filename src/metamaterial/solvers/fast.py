import numpy as np
import numpy.typing as npt
from tqdm import tqdm
from scipy.sparse.linalg import LinearOperator, gmres
from src.metamaterial.config import SimulationConfig
from src.metamaterial.geometry import Geometry, orientation_normals
from src.metamaterial.physics import self_inductance, build_rhs
from src.metamaterial.physics.coupling.operator import build_fft_operator
ComplexArray = npt.NDArray[np.complex128]
invmu_0 = 1/(4*np.pi)* 10**7

def solve_system(config: SimulationConfig, geometry: Geometry, *, use_preconditioner: bool = False) -> ComplexArray:
    """Solves the linear system using the FFT-based mutual-inductance operator

    Parameters
    ----------
    config : SimulationConfig
        Simulation configuration
    geometry : Geometry
        Geometry of the system

    Returns
    -------
    currents : np.ndarray
        Complex currents, shape (N, n_omegas)
    """
    omegas = np.asarray(config.omegas, dtype=np.float64)
    normals = orientation_normals(geometry.orientations)
    n_rings = len(geometry.centers)
    spacings = np.asarray([config.Dx, config.Dy, config.Dz], dtype=np.float64)
    cutoff = 2
    currents = np.zeros((n_rings, len(omegas)), dtype=np.complex128)
    import src.metamaterial.solvers.fast as _self

    x0 = None
    M = None
    if config.interaction_model == "quasistatic":
        M = build_fft_operator(geometry.centers, geometry.orientations,
                               counts=(config.Nx, config.Ny, config.Nz), spacings=spacings,
                               type=config.type, radius=config.radius, width=config.width,
                               model="quasistatic", omega=None, Rt=None)
        rhs = build_rhs(geometry.centers, spacings, normals,
                        config.radius, config.H_0, config.H_direction,
                        model="quasistatic", k_direction=None, omega=None)

    for i, omega in enumerate(tqdm(omegas)):
        M_0 = self_inductance(omega, config.R, config.L, config.C)*invmu_0
        if config.interaction_model != "quasistatic":
            M = build_fft_operator(geometry.centers, geometry.orientations,
                                   counts=(config.Nx, config.Ny, config.Nz), spacings=spacings,
                                   type=config.type, radius=config.radius, width=config.width,
                                   model=config.interaction_model, omega=float(omega), Rt=config.Rt)
            rhs = build_rhs(geometry.centers, spacings, normals,
                            config.radius, config.H_0, config.H_direction,
                            model=config.interaction_model, k_direction=config.k_direction, omega=omega)

        def matvec(vector: np.ndarray) -> np.ndarray:
            return M_0 * vector - M @ vector
        system = LinearOperator(shape=(n_rings, n_rings), matvec=matvec, dtype=np.complex128)
        preconditioner = None
        inner_iters: list[int] = []
        if use_preconditioner:
            M_a = build_fft_operator(geometry.centers, geometry.orientations,
                                     counts=(config.Nx, config.Ny, config.Nz), spacings=spacings,
                                     type=config.type, radius=config.radius, width=config.width,
                                     model=config.interaction_model, omega=float(omega), Rt=config.Rt, cutoff=cutoff)
            def nearby_matvec(vector: np.ndarray) -> np.ndarray:
                return M_0 * vector - M_a @ vector
            system_a = LinearOperator(shape=(n_rings, n_rings), matvec=nearby_matvec, dtype=np.complex128)
            def preconditioner_matvec(vector: np.ndarray) -> np.ndarray:
                x, info = gmres(system_a, vector, x0=None, rtol=1e-5, atol=0.0, callback_type="legacy")
                return x
            preconditioner = LinearOperator(shape=(n_rings, n_rings), matvec=preconditioner_matvec, dtype=np.complex128)
        solution, info = gmres(system, rhs, x0=x0, rtol=1e-5, atol=0.0, M=preconditioner, callback_type="legacy")
        if info != 0:
            print(f'f = {omega/2/np.pi/1e6} MHz did not converge')
            relres = np.linalg.norm(system @ solution - rhs)/np.linalg.norm(rhs)
            print(info)
            print(f'rel.res.: {relres}')
        currents[:, i] = solution
        x0 = solution
    return currents