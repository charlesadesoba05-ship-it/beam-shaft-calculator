"""Beam and shaft calculator: bending stress, deflection and fatigue safety factor."""

from .beams import BeamResult, DistributedLoad, PointLoad, solve_beam
from .sections import Section, hollow_circle, i_beam, parse_section, rectangle, solid_circle
from .shafts import (
    EnduranceLimit,
    ShaftResult,
    endurance_limit,
    fatigue_notch_factor,
    required_diameter,
    shaft_fatigue,
)

__version__ = "1.0.0"

__all__ = [
    "BeamResult",
    "DistributedLoad",
    "EnduranceLimit",
    "PointLoad",
    "Section",
    "ShaftResult",
    "endurance_limit",
    "fatigue_notch_factor",
    "hollow_circle",
    "i_beam",
    "parse_section",
    "rectangle",
    "required_diameter",
    "shaft_fatigue",
    "solid_circle",
    "solve_beam",
]
