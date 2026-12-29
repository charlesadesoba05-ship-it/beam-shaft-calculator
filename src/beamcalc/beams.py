"""Statically determinate beams: reactions, shear, bending moment and deflection.

Units: forces in N, lengths in mm, distributed loads in N/mm, E in MPa (N/mm^2),
moments in N*mm. Loads act downward when positive.

Sign convention: sagging bending moment is positive. Deflection is reported as
a downward-positive value, so a loaded simply supported beam has positive
deflection at midspan.

Shear and moment come from statics. Deflection comes from integrating
EI*y'' = M(x) twice on a fine grid and applying the support conditions, which
handles any mix of point loads and partial distributed loads. The test suite
checks the results against the closed-form textbook formulas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .sections import Section

SUPPORTS = ("simply_supported", "cantilever")


@dataclass(frozen=True)
class PointLoad:
    P: float  # N, downward positive
    a: float  # mm from the left end


@dataclass(frozen=True)
class DistributedLoad:
    w: float  # N/mm, downward positive
    start: float  # mm
    end: float  # mm

    @property
    def total(self) -> float:
        return self.w * (self.end - self.start)

    @property
    def centroid(self) -> float:
        return 0.5 * (self.start + self.end)


@dataclass
class BeamResult:
    support: str
    length: float
    x: np.ndarray
    shear: np.ndarray  # N
    moment: np.ndarray  # N*mm
    deflection: np.ndarray  # mm, downward positive
    slope: np.ndarray  # rad
    reactions: dict[str, float] = field(default_factory=dict)
    section: Section | None = None

    @property
    def max_moment(self) -> float:
        """Largest bending moment magnitude, N*mm."""
        return float(np.max(np.abs(self.moment)))

    @property
    def max_moment_at(self) -> float:
        return float(self.x[np.argmax(np.abs(self.moment))])

    @property
    def max_shear(self) -> float:
        return float(np.max(np.abs(self.shear)))

    @property
    def max_deflection(self) -> float:
        """Largest deflection magnitude, mm."""
        return float(np.max(np.abs(self.deflection)))

    @property
    def max_deflection_at(self) -> float:
        return float(self.x[np.argmax(np.abs(self.deflection))])

    @property
    def max_bending_stress(self) -> float | None:
        """Peak bending stress M*c/I, MPa (None if no section was given)."""
        if self.section is None:
            return None
        return self.max_moment / self.section.Z

    def summary(self) -> str:
        lines = [
            f"Support:            {self.support.replace('_', ' ')}",
            f"Span:               {self.length:g} mm",
        ]
        for name, value in self.reactions.items():
            unit = "N*mm" if name.startswith("M") else "N"
            lines.append(f"Reaction {name:<10}{value:>12,.1f} {unit}")
        lines += [
            f"Max shear force:    {self.max_shear:,.1f} N",
            f"Max bending moment: {self.max_moment / 1e3:,.2f} N*m at x = {self.max_moment_at:,.1f} mm",
            f"Max deflection:     {self.max_deflection:.4f} mm at x = {self.max_deflection_at:,.1f} mm",
        ]
        if self.section is not None:
            lines.append(f"Section:            {self.section.name}")
            lines.append(f"Max bending stress: {self.max_bending_stress:,.1f} MPa")
        return "\n".join(lines)


def _check_loads(length: float, points: list[PointLoad], udls: list[DistributedLoad]) -> None:
    if length <= 0:
        raise ValueError("beam length must be positive")
    for p in points:
        if not 0 <= p.a <= length:
            raise ValueError(f"point load at {p.a} mm is off the beam (0..{length} mm)")
    for u in udls:
        if not 0 <= u.start < u.end <= length:
            raise ValueError(f"distributed load {u.start}..{u.end} mm is off the beam or empty")
    if not points and not udls:
        raise ValueError("add at least one load")


def solve_beam(
    length: float,
    E: float,
    I: float | None = None,
    *,
    support: str = "simply_supported",
    point_loads: list[PointLoad] | None = None,
    distributed_loads: list[DistributedLoad] | None = None,
    section: Section | None = None,
    n_points: int = 4001,
) -> BeamResult:
    """Solve a simply supported or cantilever beam.

    ``simply_supported``: pin at x=0, roller at x=L.
    ``cantilever``: fixed at x=0, free at x=L.
    Give either the second moment ``I`` (mm^4) or a ``section``.
    """
    points = list(point_loads or [])
    udls = list(distributed_loads or [])
    _check_loads(length, points, udls)
    if support not in SUPPORTS:
        raise ValueError(f"support must be one of {SUPPORTS}")
    if section is not None and I is None:
        I = section.I
    if I is None or I <= 0 or E <= 0:
        raise ValueError("E and I must be positive (give I or a section)")

    # Put every load position on the grid so kinks in M land exactly on nodes.
    x = np.linspace(0.0, length, n_points)
    extra = [p.a for p in points] + [v for u in udls for v in (u.start, u.end)]
    x = np.unique(np.concatenate([x, extra]))

    total = sum(p.P for p in points) + sum(u.total for u in udls)
    first_moment = sum(p.P * p.a for p in points) + sum(u.total * u.centroid for u in udls)

    # Internal shear and moment from the applied loads alone (left of section x).
    shear_loads = np.zeros_like(x)
    moment_loads = np.zeros_like(x)
    for p in points:
        past = x > p.a
        shear_loads -= np.where(past, p.P, 0.0)
        moment_loads -= np.where(past, p.P * (x - p.a), 0.0)
    for u in udls:
        covered = np.clip(x, u.start, u.end) - u.start  # loaded length left of x
        centroid = u.start + covered / 2.0
        shear_loads -= u.w * covered
        moment_loads -= u.w * covered * (x - centroid)

    if support == "simply_supported":
        RB = first_moment / length
        RA = total - RB
        reactions = {"R_A": RA, "R_B": RB}
        shear = RA + shear_loads
        moment = RA * x + moment_loads
    else:
        RA = total
        MA = first_moment  # fixed-end moment magnitude (hogging)
        reactions = {"R_A": RA, "M_A": MA}
        shear = RA + shear_loads
        moment = -MA + RA * x + moment_loads

    # EI*y'' = M with y upward positive.
    curvature = moment / (E * I)
    slope = cumulative_trapezoid(curvature, x, initial=0.0)
    y = cumulative_trapezoid(slope, x, initial=0.0)
    if support == "simply_supported":
        correction = y[-1] / length  # enforce y(L) = 0 (y(0) = 0 already)
        y = y - correction * x
        slope = slope - correction
    # Cantilever: y(0) = 0 and y'(0) = 0 hold already.

    return BeamResult(
        support=support,
        length=length,
        x=x,
        shear=shear,
        moment=moment,
        deflection=-y,
        slope=slope,
        reactions=reactions,
        section=section,
    )
