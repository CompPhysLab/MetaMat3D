"""Electrical response of split-ring resonators."""

from __future__ import annotations
import numpy as np

invmu_0 = 1/(4*np.pi)* 10**7

def self_inductance(omega: float, R: float, L: float, C: float) -> complex:
    """Returns the effective self-inductance M(omega)

    Parameters
    ----------
    omega : float or array-like
        Angular frequency, Must be nonzero
    R : float
        Resistance in ohms
    L : float
        Self-inductance in henries
    C : float
        Capacitance in farads

    Returns
    -------
    complex or array-like
        Effective self-inductance according to the legacy model
    """
    if np.any(np.asarray(omega) == 0):
        raise ValueError("omega must be nonzero")

    #return R / (1j * omega) - L + 1 / (omega**2 * C)
    return invmu_0 * R / (1j * omega) - invmu_0 * L + invmu_0 / (omega**2 * C)

def impedance(omega: float, R: float, L: float, C: float) -> complex:
    """Returns the complex self-impedance Z(omega)

    Parameters
    ----------
    omega : float or array-like
        Angular frequency in rad/s. Must be nonzero
    R : float
        Resistance in ohms
    L : float
        Self-inductance in henries
    C : float
        Capacitance in farads

    Returns
    -------
    complex or array-like
        Complex impedance in ohms
    """
    if np.any(np.asarray(omega) == 0):
        raise ValueError("omega must be nonzero")

    return R - 1j * omega * L + 1j / (omega * C)

def conductivity(omega: float, R: float, L: float, C: float) -> complex:
    """Returns the complex conductivity sigma(omega) = 1 / Z(omega)"""
    Z = impedance(omega, R, L, C)
    return 1 / Z