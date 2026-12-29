"""Example: a conveyor support beam with a drive unit and a belt load.

Run:  python examples/conveyor_beam.py
"""

from pathlib import Path

from beamcalc import DistributedLoad, PointLoad, i_beam, solve_beam
from beamcalc.plotting import plot_beam

section = i_beam(b=100, h=200, tf=10, tw=6)  # mm
result = solve_beam(
    length=3000,  # mm
    E=207_000,  # MPa, steel
    section=section,
    point_loads=[PointLoad(P=6000, a=900)],  # drive unit, N at mm
    distributed_loads=[DistributedLoad(w=3.0, start=0, end=3000)],  # belt and product, N/mm
)
print(result.summary())

out = Path(__file__).resolve().parents[1] / "docs" / "images" / "conveyor_beam.png"
out.parent.mkdir(parents=True, exist_ok=True)
plot_beam(result, str(out), title="Conveyor support beam: 6 kN drive unit + 3 N/mm belt load")
print(f"Saved {out}")
