"""A collection of tests only for Negrete's solver"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from lamberthub import negrete2024

MU = 398600.4418
A = 12000.0
PERIOD = 2 * np.pi * np.sqrt(A**3 / MU)


def _state_and_time(ecc, nu):
    """Return the position, velocity and time since periapsis on a known orbit."""
    p = A * (1 - ecc**2)
    r = p / (1 + ecc * np.cos(nu)) * np.array([np.cos(nu), np.sin(nu), 0.0])
    v = np.sqrt(MU / p) * np.array([-np.sin(nu), ecc + np.cos(nu), 0.0])

    # The eccentric anomaly stays in the same turn as the true anomaly
    beta = ecc / (1 + np.sqrt(1 - ecc**2))
    E = nu - 2 * np.arctan2(beta * np.sin(nu), 1 + beta * np.cos(nu))
    return r, v, (E - ecc * np.sin(E)) * np.sqrt(A**3 / MU)


def _solve_both_paths(r1, r2, tof, M):
    return [
        negrete2024(MU, r1, r2, tof, M=M, is_low_path=is_low_path)
        for is_low_path in (True, False)
    ]


@pytest.mark.parametrize("M", [1, 2, 3])
@pytest.mark.parametrize("dtheta", [0.4, 0.69, 1.2, 2.2, 2.9, 3.4, 4.2, 5.2, 5.9])
@pytest.mark.parametrize("ecc", [0.0, 0.2, 0.4, 0.6, 0.8, 0.9])
def test_multi_revolution_recovers_known_orbit(ecc, dtheta, M):
    for nu1 in np.arange(0.1, 2 * np.pi, np.pi / 4):
        r1, v1, t1 = _state_and_time(ecc, nu1)
        r2, v2, t2 = _state_and_time(ecc, nu1 + dtheta)
        solutions = _solve_both_paths(r1, r2, t2 - t1 + M * PERIOD, M)

        # The orbit is one of the two solutions
        v1_sol, v2_sol = min(solutions, key=lambda sol: np.linalg.norm(sol[0] - v1))
        assert_allclose(v1_sol, v1, atol=1e-5)
        assert_allclose(v2_sol, v2, atol=1e-5)


def test_multi_revolution_paths_with_close_solutions():
    """The universal variables of these solutions differ by less than 0.4."""
    r1, _, t1 = _state_and_time(0.4, 0.1 + np.pi / 4)
    r2, _, t2 = _state_and_time(0.4, 0.1 + np.pi / 4 + 2.2)
    (v1_low, _), (v1_high, _) = _solve_both_paths(r1, r2, t2 - t1 + PERIOD, M=1)
    assert np.linalg.norm(v1_low - v1_high) > 1e-3


def test_multi_revolution_without_solution():
    r1, _, _ = _state_and_time(0.2, 0.5)
    r2, _, _ = _state_and_time(0.2, 2.0)
    for is_low_path in (True, False):
        with pytest.raises(ValueError, match="No feasible solution, try lower M!"):
            negrete2024(MU, r1, r2, 0.5 * PERIOD, M=1, is_low_path=is_low_path)
