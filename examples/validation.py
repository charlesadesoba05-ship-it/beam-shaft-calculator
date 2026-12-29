"""Print a validation table: calculator results vs textbook values.

Run:  python examples/validation.py
"""

import math

from beamcalc import DistributedLoad, PointLoad, fatigue_notch_factor, shaft_fatigue, solve_beam

L, E, I, P, w = 2000.0, 207_000.0, 1.0e6, 1000.0, 2.0
rows = []


def add(case, quantity, book, calc):
    rows.append((case, quantity, book, calc, abs(calc - book) / abs(book) * 100))


r = solve_beam(L, E, I, point_loads=[PointLoad(P, L / 2)])
add("Simply supported, central load", "δmax = PL³/48EI [mm]", P * L**3 / (48 * E * I), r.max_deflection)
r = solve_beam(L, E, I, distributed_loads=[DistributedLoad(w, 0, L)])
add("Simply supported, uniform load", "δmax = 5wL⁴/384EI [mm]", 5 * w * L**4 / (384 * E * I), r.max_deflection)
a, b = 1400.0, 600.0
r = solve_beam(L, E, I, point_loads=[PointLoad(P, a)])
add("Simply supported, offset load", "δmax = Pb(L²−b²)^1.5/(9√3·LEI) [mm]",
    P * b * (L**2 - b**2) ** 1.5 / (9 * math.sqrt(3) * L * E * I), r.max_deflection)
r = solve_beam(L, E, I, support="cantilever", point_loads=[PointLoad(P, L)])
add("Cantilever, end load", "δmax = PL³/3EI [mm]", P * L**3 / (3 * E * I), r.max_deflection)
r = solve_beam(L, E, I, support="cantilever", distributed_loads=[DistributedLoad(w, 0, L)])
add("Cantilever, uniform load", "δmax = wL⁴/8EI [mm]", w * L**4 / (8 * E * I), r.max_deflection)

KPSI, LBF_IN = 6.894757, 112.984829
shaft = dict(Ma=1260 * LBF_IN, Tm=1100 * LBF_IN, Kf=fatigue_notch_factor(1.68, 0.85),
             Kfs=fatigue_notch_factor(1.42, 0.92), surface="machined", reliability=0.99)
for criterion, book in [("goodman", 1.62), ("gerber", 1.87), ("asme-elliptic", 1.88), ("soderberg", 1.56)]:
    res = shaft_fatigue(1.1 * 25.4, 105 * KPSI, 82 * KPSI, criterion=criterion, **shaft)
    add("Shigley Ch. 7 shaft shoulder", f"fatigue n ({criterion})", book, res.n_fatigue)
add("Shigley Ch. 7 shaft shoulder", "yield n", 4.48, res.n_yield)

print("| Case | Quantity | Textbook | Calculator | Difference |")
print("|---|---|---:|---:|---:|")
for case, quantity, book, calc, diff in rows:
    print(f"| {case} | {quantity} | {book:.4g} | {calc:.4g} | {diff:.2f}% |")
