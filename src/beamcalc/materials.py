"""A few common materials with typical minimum properties.

Values are typical handbook minimums (MPa). Check your supplier's certificate
before using them for a real design.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    E: float  # MPa
    Sut: float  # MPa
    Sy: float  # MPa


MATERIALS: dict[str, Material] = {
    "1018-CD": Material("AISI 1018 cold drawn", 207_000, 440, 370),
    "1020-HR": Material("AISI 1020 hot rolled", 207_000, 380, 210),
    "1030-CD": Material("AISI 1030 cold drawn", 207_000, 520, 440),
    "1045-CD": Material("AISI 1045 cold drawn", 207_000, 630, 530),
    "1050-CD": Material("AISI 1050 cold drawn", 207_000, 690, 580),
    "6061-T6": Material("Aluminium 6061-T6", 69_000, 310, 276),
}


def get_material(key: str) -> Material:
    try:
        return MATERIALS[key]
    except KeyError as exc:
        raise ValueError(f"unknown material '{key}', choose from {sorted(MATERIALS)}") from exc
