from __future__ import annotations
from typing import Literal
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csc_matrix
from scipy.spatial import cKDTree
from src.metamaterial.physics.coupling.operator import mutual_inductance
FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
StrArray = NDArray[np.str_]
IntArray = NDArray[np.int16]
interaction_model = Literal["quasistatic", "full_retarded", "approx_retarded"]
Orientation = Literal["x", "y", "z"]

def build_neighbor_matrix(centers: IntArray, orientations: StrArray, M_0: complex, *,
                          spacings: FloatArray, radius: float, width: float,
                          model: interaction_model = "quasistatic",
                          omega: float | None = None,
                          cutoff_distance: float) -> csc_matrix:
    
    centers = np.asarray(centers, dtype=np.int16)
    orientations = np.asarray(orientations).astype("U1")
    spacings = np.asarray(spacings, dtype=float)
    n = len(centers)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    rows.extend(range(n))
    cols.extend(range(n))
    vals.extend([complex(M_0)] * n)
    tree = cKDTree(centers)
    pairs = tree.query_pairs(cutoff_distance, output_type="ndarray")

    for i, j in pairs:
        i = int(i); j = int(j)
        delta = centers[i] - centers[j]
        value = mutual_inductance(
            displacement=delta,
            spacings=tuple(spacings),
            r1=radius, r2=radius, width=width,
            orientation1=orientations[i],
            orientation2=orientations[j],
            model=model, omega=omega,
        )
        rows.extend((i, j))
        cols.extend((j, i))
        vals.extend((-value, -value))

    matrix = coo_matrix(
        (np.asarray(vals, dtype=np.complex128),
         (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(n, n), dtype=np.complex128,
    ).tocsc()
    matrix.sum_duplicates()
    return matrix