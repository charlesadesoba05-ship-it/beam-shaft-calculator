"""Fatigue and yield checks for rotating round shafts.

Follows the approach in Shigley's Mechanical Engineering Design (Ch. 6 and 7):

* Endurance limit corrected with Marin factors: Se = ka*kb*kc*kd*ke*kf * Se'
* Fatigue stress concentration: Kf = 1 + q*(Kt - 1)
* Distortion-energy (von Mises) combination of bending and torsion
* Fatigue failure criteria: Goodman, Gerber, ASME elliptic, Soderberg
* First-cycle yield check with the peak von Mises stress

Units: diameters in mm, strengths in MPa, moments and torques in N*mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq

# Surface factor ka = a * Sut**b with Sut in MPa (Shigley Table 6-2, SI values).
SURFACE_FACTORS: dict[str, tuple[float, float]] = {
    "ground": (1.58, -0.085),
    "machined": (4.51, -0.265),
    "cold-drawn": (4.51, -0.265),
    "hot-rolled": (57.7, -0.718),
    "as-forged": (272.0, -0.995),
}

# Reliability factor ke (Shigley Table 6-5).
RELIABILITY_FACTORS: dict[float, float] = {
    0.50: 1.000,
    0.90: 0.897,
    0.95: 0.868,
    0.99: 0.814,
    0.999: 0.753,
    0.9999: 0.702,
}

LOAD_FACTORS = {"bending": 1.0, "axial": 0.85, "torsion": 0.59}

CRITERIA = ("goodman", "gerber", "asme-elliptic", "soderberg")


@dataclass(frozen=True)
class EnduranceLimit:
    Se_prime: float
    ka: float
    kb: float
    kc: float
    kd: float
    ke: float
    kf: float

    @property
    def Se(self) -> float:
        return self.ka * self.kb * self.kc * self.kd * self.ke * self.kf * self.Se_prime


def size_factor(d: float, loading: str = "bending") -> float:
    """Marin size factor kb for a round bar in bending or torsion (d in mm)."""
    if loading == "axial":
        return 1.0
    if 2.79 <= d <= 51.0:
        return 1.24 * d**-0.107
    if 51.0 < d <= 254.0:
        return 1.51 * d**-0.157
    raise ValueError(f"size factor is defined for 2.79 mm <= d <= 254 mm, got {d} mm")


def surface_factor(Sut: float, surface: str = "machined") -> float:
    try:
        a, b = SURFACE_FACTORS[surface]
    except KeyError as exc:
        raise ValueError(f"surface must be one of {sorted(SURFACE_FACTORS)}") from exc
    return a * Sut**b


def reliability_factor(reliability: float) -> float:
    for key, value in RELIABILITY_FACTORS.items():
        if math.isclose(reliability, key):
            return value
    raise ValueError(f"reliability must be one of {sorted(RELIABILITY_FACTORS)}")


def endurance_limit(
    Sut: float,
    d: float,
    *,
    surface: str = "machined",
    reliability: float = 0.99,
    loading: str = "bending",
    temperature_factor: float = 1.0,
    misc_factor: float = 1.0,
) -> EnduranceLimit:
    """Corrected endurance limit for a steel shaft (Sut in MPa, d in mm)."""
    if Sut <= 0:
        raise ValueError("Sut must be positive")
    Se_prime = 0.5 * Sut if Sut <= 1400 else 700.0
    return EnduranceLimit(
        Se_prime=Se_prime,
        ka=surface_factor(Sut, surface),
        kb=size_factor(d, loading),
        kc=LOAD_FACTORS[loading],
        kd=temperature_factor,
        ke=reliability_factor(reliability),
        kf=misc_factor,
    )


def fatigue_notch_factor(Kt: float, q: float) -> float:
    """Kf = 1 + q*(Kt - 1). q is the notch sensitivity (0..1)."""
    if Kt < 1:
        raise ValueError("Kt must be at least 1")
    if not 0 <= q <= 1:
        raise ValueError("notch sensitivity q must be between 0 and 1")
    return 1.0 + q * (Kt - 1.0)


@dataclass(frozen=True)
class ShaftResult:
    d: float
    criterion: str
    sigma_a: float  # von Mises alternating stress, MPa
    sigma_m: float  # von Mises mean stress, MPa
    sigma_max: float  # peak von Mises stress, MPa
    Se: float
    Sut: float
    Sy: float
    n_fatigue: float
    n_yield: float
    endurance: EnduranceLimit

    def summary(self) -> str:
        e = self.endurance
        return "\n".join(
            [
                f"Diameter:                 {self.d:g} mm",
                f"Marin factors:            ka={e.ka:.3f} kb={e.kb:.3f} kc={e.kc:.2f} "
                f"kd={e.kd:.2f} ke={e.ke:.3f} kf={e.kf:.2f}",
                f"Endurance limit Se:       {self.Se:.1f} MPa (Se' = {e.Se_prime:.1f} MPa)",
                f"Alternating stress sa':   {self.sigma_a:.1f} MPa",
                f"Mean stress sm':          {self.sigma_m:.1f} MPa",
                f"Peak von Mises stress:    {self.sigma_max:.1f} MPa",
                f"Fatigue safety factor:    {self.n_fatigue:.2f} ({self.criterion})",
                f"Yield safety factor:      {self.n_yield:.2f}",
            ]
        )


def _von_mises(d: float, M: float, T: float, Kf: float, Kfs: float) -> float:
    bending = 32.0 * Kf * M / (math.pi * d**3)
    torsion = 16.0 * Kfs * T / (math.pi * d**3)
    return math.sqrt(bending**2 + 3.0 * torsion**2)


def _fatigue_factor(sa: float, sm: float, Se: float, Sut: float, Sy: float, criterion: str) -> float:
    if sa == 0 and sm == 0:
        return math.inf
    if criterion == "goodman":
        return 1.0 / (sa / Se + sm / Sut)
    if criterion == "soderberg":
        return 1.0 / (sa / Se + sm / Sy)
    if criterion == "asme-elliptic":
        return 1.0 / math.sqrt((sa / Se) ** 2 + (sm / Sy) ** 2)
    if criterion == "gerber":
        if sm == 0:
            return Se / sa
        if sa == 0:
            return Sut / sm
        ratio = 2.0 * sm * Se / (Sut * sa)
        return 0.5 * (Sut / sm) ** 2 * (sa / Se) * (-1.0 + math.sqrt(1.0 + ratio**2))
    raise ValueError(f"criterion must be one of {CRITERIA}")


def shaft_fatigue(
    d: float,
    Sut: float,
    Sy: float,
    *,
    Ma: float = 0.0,
    Mm: float = 0.0,
    Ta: float = 0.0,
    Tm: float = 0.0,
    Kf: float = 1.0,
    Kfs: float = 1.0,
    criterion: str = "goodman",
    surface: str = "machined",
    reliability: float = 0.99,
    temperature_factor: float = 1.0,
    misc_factor: float = 1.0,
    Se: float | None = None,
) -> ShaftResult:
    """Fatigue and yield safety factors for a solid round shaft.

    Ma/Mm: alternating/mean bending moment (N*mm). For a rotating shaft with a
    steady bending load, the bending stress is fully reversed: use Ma = M, Mm = 0.
    Ta/Tm: alternating/mean torque (N*mm). Kf/Kfs: fatigue notch factors.
    Pass ``Se`` to override the Marin-corrected endurance limit.
    """
    if d <= 0 or Sy <= 0 or Sut <= 0:
        raise ValueError("d, Sut and Sy must be positive")
    if Sy > Sut:
        raise ValueError("yield strength cannot exceed ultimate strength")
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    endurance = endurance_limit(
        Sut,
        d,
        surface=surface,
        reliability=reliability,
        temperature_factor=temperature_factor,
        misc_factor=misc_factor,
    )
    Se_used = endurance.Se if Se is None else Se
    sa = _von_mises(d, Ma, Ta, Kf, Kfs)
    sm = _von_mises(d, Mm, Tm, Kf, Kfs)
    smax = _von_mises(d, Ma + Mm, Ta + Tm, Kf, Kfs)
    return ShaftResult(
        d=d,
        criterion=criterion,
        sigma_a=sa,
        sigma_m=sm,
        sigma_max=smax,
        Se=Se_used,
        Sut=Sut,
        Sy=Sy,
        n_fatigue=_fatigue_factor(sa, sm, Se_used, Sut, Sy, criterion),
        n_yield=Sy / smax if smax > 0 else math.inf,
        endurance=endurance,
    )


def required_diameter(
    n_target: float,
    Sut: float,
    Sy: float,
    *,
    d_min: float = 3.0,
    d_max: float = 250.0,
    **loads_and_options,
) -> float:
    """Smallest diameter (mm) that reaches the target fatigue safety factor.

    Solved numerically because the size factor kb changes with diameter.
    Takes the same keyword arguments as :func:`shaft_fatigue`.
    """
    if n_target <= 0:
        raise ValueError("target safety factor must be positive")

    def gap(d: float) -> float:
        return shaft_fatigue(d, Sut, Sy, **loads_and_options).n_fatigue - n_target

    if gap(d_max) < 0:
        raise ValueError(f"even d = {d_max} mm does not reach n = {n_target}")
    if gap(d_min) >= 0:
        return d_min
    return brentq(gap, d_min, d_max, xtol=1e-6)
