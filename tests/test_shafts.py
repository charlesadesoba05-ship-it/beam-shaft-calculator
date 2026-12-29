"""Shaft fatigue checked against the shaft-shoulder worked example in
Shigley's Mechanical Engineering Design, Chapter 7.

Inputs (US units in the book): d = 1.100 in, Sut = 105 kpsi, Sy = 82 kpsi,
machined surface, 99% reliability, M = 1260 lbf*in (rotating, so fully
reversed bending), T = 1100 lbf*in steady, Kt = 1.68, q = 0.85,
Kts = 1.42, qs = 0.92.

The book rounds its intermediate values to three figures, so the answers are
compared with a 1.5% tolerance.
"""

import math

import pytest

from beamcalc import endurance_limit, fatigue_notch_factor, required_diameter, shaft_fatigue
from beamcalc.shafts import size_factor

KPSI = 6.894757  # MPa per kpsi
LBF_IN = 112.984829  # N*mm per lbf*in

D = 1.100 * 25.4
SUT = 105 * KPSI
SY = 82 * KPSI
LOADS = dict(
    Ma=1260 * LBF_IN,
    Tm=1100 * LBF_IN,
    Kf=fatigue_notch_factor(1.68, 0.85),
    Kfs=fatigue_notch_factor(1.42, 0.92),
    surface="machined",
    reliability=0.99,
)

BOOK = {"goodman": 1.62, "gerber": 1.87, "asme-elliptic": 1.88, "soderberg": 1.56}


def test_marin_factors_match_book():
    e = endurance_limit(SUT, D, surface="machined", reliability=0.99)
    assert e.ka == pytest.approx(0.787, abs=0.002)
    assert e.kb == pytest.approx(0.870, abs=0.003)
    assert e.ke == pytest.approx(0.814)
    assert e.Se / KPSI == pytest.approx(29.3, rel=0.01)


def test_notch_factors_match_book():
    assert LOADS["Kf"] == pytest.approx(1.58, abs=0.005)
    assert LOADS["Kfs"] == pytest.approx(1.39, abs=0.005)


@pytest.mark.parametrize("criterion,expected", BOOK.items())
def test_fatigue_safety_factor_matches_book(criterion, expected):
    r = shaft_fatigue(D, SUT, SY, criterion=criterion, **LOADS)
    assert r.n_fatigue == pytest.approx(expected, rel=0.015)


def test_yield_safety_factor_matches_book():
    r = shaft_fatigue(D, SUT, SY, **LOADS)
    assert r.sigma_max / KPSI == pytest.approx(18.3, rel=0.01)
    assert r.n_yield == pytest.approx(4.48, rel=0.01)


def test_criteria_order():
    n = {c: shaft_fatigue(D, SUT, SY, criterion=c, **LOADS).n_fatigue for c in BOOK}
    assert n["soderberg"] < n["goodman"] < n["gerber"]


def test_required_diameter_round_trip():
    d = required_diameter(2.0, SUT, SY, **LOADS)
    assert shaft_fatigue(d, SUT, SY, **LOADS).n_fatigue == pytest.approx(2.0, rel=1e-6)
    assert d > D  # the book's 1.1 in shaft only reaches n = 1.62


def test_fully_reversed_bending_only():
    r = shaft_fatigue(30, 600, 500, Ma=200_000, surface="ground", reliability=0.5)
    sa = 32 * 200_000 / (math.pi * 30**3)
    assert r.sigma_a == pytest.approx(sa)
    assert r.n_fatigue == pytest.approx(r.Se / sa)


def test_size_factor_ranges():
    assert size_factor(51.0) == pytest.approx(1.24 * 51**-0.107)
    assert size_factor(100.0) == pytest.approx(1.51 * 100**-0.157)
    with pytest.raises(ValueError):
        size_factor(300.0)


def test_endurance_limit_caps_at_700_mpa():
    assert endurance_limit(1600, 20).Se_prime == 700.0
