"""Beam results checked against closed-form textbook formulas
(e.g. Roark's Formulas for Stress and Strain; Gere & Goodno, Mechanics of Materials)."""

import math

import numpy as np
import pytest

from beamcalc import DistributedLoad, PointLoad, rectangle, solve_beam

L, E, I = 2000.0, 207_000.0, 1.0e6  # mm, MPa, mm^4
P, w = 1000.0, 2.0  # N, N/mm


def test_simply_supported_central_point_load():
    r = solve_beam(L, E, I, point_loads=[PointLoad(P, L / 2)])
    assert r.max_moment == pytest.approx(P * L / 4, rel=1e-9)
    assert r.max_deflection == pytest.approx(P * L**3 / (48 * E * I), rel=1e-5)
    assert r.max_deflection_at == pytest.approx(L / 2)
    assert r.reactions["R_A"] == pytest.approx(P / 2)


def test_simply_supported_uniform_load():
    r = solve_beam(L, E, I, distributed_loads=[DistributedLoad(w, 0, L)])
    assert r.max_moment == pytest.approx(w * L**2 / 8, rel=1e-9)
    assert r.max_deflection == pytest.approx(5 * w * L**4 / (384 * E * I), rel=1e-5)


def test_simply_supported_offset_point_load():
    a = 1400.0
    b = L - a
    r = solve_beam(L, E, I, point_loads=[PointLoad(P, a)])
    assert r.max_moment == pytest.approx(P * a * b / L, rel=1e-9)
    expected = P * b * (L**2 - b**2) ** 1.5 / (9 * math.sqrt(3) * L * E * I)
    assert r.max_deflection == pytest.approx(expected, rel=1e-5)
    assert r.max_deflection_at == pytest.approx(math.sqrt((L**2 - b**2) / 3), abs=1.0)
    assert r.reactions["R_A"] == pytest.approx(P * b / L)
    assert r.reactions["R_B"] == pytest.approx(P * a / L)


def test_cantilever_end_point_load():
    r = solve_beam(L, E, I, support="cantilever", point_loads=[PointLoad(P, L)])
    assert r.max_moment == pytest.approx(P * L, rel=1e-9)
    assert r.max_deflection == pytest.approx(P * L**3 / (3 * E * I), rel=1e-5)
    assert r.max_deflection_at == pytest.approx(L)
    assert r.reactions["M_A"] == pytest.approx(P * L)


def test_cantilever_uniform_load():
    r = solve_beam(L, E, I, support="cantilever", distributed_loads=[DistributedLoad(w, 0, L)])
    assert r.max_moment == pytest.approx(w * L**2 / 2, rel=1e-9)
    assert r.max_deflection == pytest.approx(w * L**4 / (8 * E * I), rel=1e-5)


def test_superposition_of_loads():
    pl = [PointLoad(P, 600.0)]
    ud = [DistributedLoad(w, 500.0, 1500.0)]
    both = solve_beam(L, E, I, point_loads=pl, distributed_loads=ud)
    a = solve_beam(L, E, I, point_loads=pl)
    b = solve_beam(L, E, I, distributed_loads=ud)
    np.testing.assert_allclose(both.deflection, a.deflection + b.deflection, rtol=1e-9, atol=1e-12)


def test_equilibrium_and_moment_closes_to_zero():
    r = solve_beam(L, E, I, point_loads=[PointLoad(800, 300), PointLoad(1200, 1700)],
                   distributed_loads=[DistributedLoad(1.5, 200, 900)])
    total = 800 + 1200 + 1.5 * 700
    assert r.reactions["R_A"] + r.reactions["R_B"] == pytest.approx(total)
    assert r.moment[0] == pytest.approx(0, abs=1e-6)
    assert r.moment[-1] == pytest.approx(0, abs=1e-6)
    assert r.deflection[0] == pytest.approx(0, abs=1e-12)
    assert r.deflection[-1] == pytest.approx(0, abs=1e-9)


def test_bending_stress_uses_section_modulus():
    section = rectangle(50, 100)
    r = solve_beam(L, E, section=section, point_loads=[PointLoad(P, L / 2)])
    assert r.max_bending_stress == pytest.approx((P * L / 4) / (50 * 100**2 / 6))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(point_loads=[PointLoad(P, L + 1)]),
        dict(distributed_loads=[DistributedLoad(w, 500, 400)]),
        dict(),
    ],
)
def test_bad_loads_are_rejected(kwargs):
    with pytest.raises(ValueError):
        solve_beam(L, E, I, **kwargs)
