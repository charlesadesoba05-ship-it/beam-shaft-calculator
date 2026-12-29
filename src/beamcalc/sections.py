"""Cross-section properties.

All lengths are in millimetres, so areas are mm^2 and second moments are mm^4.
Bending is about the horizontal (strong) axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """Geometric properties needed for bending and torsion checks."""

    name: str
    area: float  # mm^2
    I: float  # second moment of area about the bending axis, mm^4
    c: float  # distance from neutral axis to the extreme fibre, mm
    J: float | None = None  # polar second moment (round sections only), mm^4

    @property
    def Z(self) -> float:
        """Elastic section modulus I/c, mm^3."""
        return self.I / self.c


def _positive(**values: float) -> None:
    for key, value in values.items():
        if value <= 0:
            raise ValueError(f"{key} must be positive, got {value}")


def rectangle(b: float, h: float) -> Section:
    """Solid rectangle, width ``b`` and depth ``h`` (bending about the width axis)."""
    _positive(b=b, h=h)
    return Section(f"rectangle {b:g} x {h:g} mm", b * h, b * h**3 / 12.0, h / 2.0)


def solid_circle(d: float) -> Section:
    """Solid round bar of diameter ``d``."""
    _positive(d=d)
    return Section(
        f"round bar d={d:g} mm",
        math.pi * d**2 / 4.0,
        math.pi * d**4 / 64.0,
        d / 2.0,
        math.pi * d**4 / 32.0,
    )


def hollow_circle(do: float, di: float) -> Section:
    """Round tube with outer diameter ``do`` and inner diameter ``di``."""
    _positive(do=do, di=di)
    if di >= do:
        raise ValueError("inner diameter must be smaller than outer diameter")
    return Section(
        f"tube {do:g}/{di:g} mm",
        math.pi * (do**2 - di**2) / 4.0,
        math.pi * (do**4 - di**4) / 64.0,
        do / 2.0,
        math.pi * (do**4 - di**4) / 32.0,
    )


def i_beam(b: float, h: float, tf: float, tw: float) -> Section:
    """Doubly symmetric I-section.

    b: flange width, h: overall depth, tf: flange thickness, tw: web thickness.
    """
    _positive(b=b, h=h, tf=tf, tw=tw)
    if 2 * tf >= h:
        raise ValueError("flanges are thicker than the section depth")
    if tw > b:
        raise ValueError("web is wider than the flange")
    hw = h - 2 * tf
    area = 2 * b * tf + hw * tw
    inertia = (b * h**3 - (b - tw) * hw**3) / 12.0
    return Section(f"I-beam {h:g}x{b:g} mm", area, inertia, h / 2.0)


def parse_section(spec: str) -> Section:
    """Build a section from a short text spec, e.g. ``rect:50,100`` or ``tube:60,50``.

    Forms: ``rect:b,h``  ``circle:d``  ``tube:do,di``  ``ibeam:b,h,tf,tw``
    """
    kind, _, args = spec.partition(":")
    try:
        nums = [float(v) for v in args.split(",") if v.strip()]
    except ValueError as exc:
        raise ValueError(f"could not read numbers in section spec '{spec}'") from exc
    builders = {
        "rect": (rectangle, 2),
        "circle": (solid_circle, 1),
        "tube": (hollow_circle, 2),
        "ibeam": (i_beam, 4),
    }
    if kind not in builders:
        raise ValueError(f"unknown section type '{kind}', use one of {sorted(builders)}")
    builder, count = builders[kind]
    if len(nums) != count:
        raise ValueError(f"section '{kind}' needs {count} numbers, got {len(nums)}")
    return builder(*nums)
