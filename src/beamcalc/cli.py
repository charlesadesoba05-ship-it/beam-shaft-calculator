"""Command-line interface: ``beamcalc beam ...`` and ``beamcalc shaft ...``."""

from __future__ import annotations

import argparse
import sys

from .beams import DistributedLoad, PointLoad, solve_beam
from .materials import MATERIALS, get_material
from .sections import parse_section
from .shafts import CRITERIA, RELIABILITY_FACTORS, SURFACE_FACTORS, fatigue_notch_factor, required_diameter, shaft_fatigue


def _point(text: str) -> PointLoad:
    try:
        P, a = text.split("@")
        return PointLoad(float(P), float(a))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"point load must look like P@a (N@mm), got '{text}'") from exc


def _udl(text: str) -> tuple[float, float | None, float | None]:
    try:
        if "@" not in text:
            return float(text), None, None
        w, span = text.split("@")
        start, end = span.split(":")
        return float(w), float(start), float(end)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"distributed load must look like w or w@start:end (N/mm@mm:mm), got '{text}'") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beamcalc",
        description="Beam stress/deflection and shaft fatigue calculator (units: N, mm, MPa).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    beam = sub.add_parser("beam", help="reactions, bending moment, stress and deflection of a beam")
    beam.add_argument("--support", choices=["simply_supported", "cantilever"], default="simply_supported")
    beam.add_argument("--length", type=float, required=True, help="span in mm")
    beam.add_argument("--section", required=True, help="rect:b,h | circle:d | tube:do,di | ibeam:b,h,tf,tw (mm)")
    beam.add_argument("--E", type=float, default=None, help="Young's modulus in MPa (default: from --material)")
    beam.add_argument("--material", choices=sorted(MATERIALS), default="1020-HR")
    beam.add_argument("--point", type=_point, action="append", default=[], metavar="P@a", help="point load in N at a mm (repeatable)")
    beam.add_argument("--udl", type=_udl, action="append", default=[], metavar="w[@s:e]", help="distributed load in N/mm, full span or s..e mm (repeatable)")
    beam.add_argument("--plot", metavar="FILE.png", help="save shear, moment and deflection diagrams")

    shaft = sub.add_parser("shaft", help="fatigue and yield safety factors for a rotating round shaft")
    shaft.add_argument("--d", type=float, help="diameter in mm (leave out with --target-n to size the shaft)")
    shaft.add_argument("--material", choices=sorted(MATERIALS), default="1045-CD")
    shaft.add_argument("--sut", type=float, help="ultimate strength, MPa (overrides --material)")
    shaft.add_argument("--sy", type=float, help="yield strength, MPa (overrides --material)")
    shaft.add_argument("--Ma", type=float, default=0.0, help="alternating bending moment, N*m (steady bending on a rotating shaft)")
    shaft.add_argument("--Mm", type=float, default=0.0, help="mean bending moment, N*m")
    shaft.add_argument("--Ta", type=float, default=0.0, help="alternating torque, N*m")
    shaft.add_argument("--Tm", type=float, default=0.0, help="mean torque, N*m")
    shaft.add_argument("--kt", type=float, default=1.0, help="bending stress concentration factor Kt")
    shaft.add_argument("--kts", type=float, default=1.0, help="torsion stress concentration factor Kts")
    shaft.add_argument("--q", type=float, default=1.0, help="bending notch sensitivity q")
    shaft.add_argument("--qs", type=float, default=1.0, help="torsion notch sensitivity qs")
    shaft.add_argument("--surface", choices=sorted(SURFACE_FACTORS), default="machined")
    shaft.add_argument("--reliability", type=float, choices=sorted(RELIABILITY_FACTORS), default=0.99)
    shaft.add_argument("--criterion", choices=CRITERIA, default="goodman")
    shaft.add_argument("--target-n", type=float, help="find the smallest diameter that gives this fatigue safety factor")
    return parser


def run_beam(args: argparse.Namespace) -> int:
    section = parse_section(args.section)
    E = args.E if args.E is not None else get_material(args.material).E
    udls = []
    for w, start, end in args.udl:
        udls.append(DistributedLoad(w, 0.0 if start is None else start, args.length if end is None else end))
    result = solve_beam(
        args.length,
        E,
        support=args.support,
        point_loads=args.point,
        distributed_loads=udls,
        section=section,
    )
    print(result.summary())
    if args.plot:
        from .plotting import plot_beam

        plot_beam(result, args.plot)
        print(f"Diagrams saved to {args.plot}")
    return 0


def run_shaft(args: argparse.Namespace) -> int:
    material = get_material(args.material)
    Sut = args.sut if args.sut is not None else material.Sut
    Sy = args.sy if args.sy is not None else material.Sy
    options = dict(
        Ma=args.Ma * 1e3,
        Mm=args.Mm * 1e3,
        Ta=args.Ta * 1e3,
        Tm=args.Tm * 1e3,
        Kf=fatigue_notch_factor(args.kt, args.q),
        Kfs=fatigue_notch_factor(args.kts, args.qs),
        criterion=args.criterion,
        surface=args.surface,
        reliability=args.reliability,
    )
    d = args.d
    if args.target_n is not None:
        d = required_diameter(args.target_n, Sut, Sy, **options)
        print(f"Smallest diameter for n = {args.target_n:g}: {d:.2f} mm")
    if d is None:
        print("error: give --d or --target-n", file=sys.stderr)
        return 2
    print(f"Material:                 Sut = {Sut:g} MPa, Sy = {Sy:g} MPa")
    print(f"Fatigue notch factors:    Kf = {options['Kf']:.3f}, Kfs = {options['Kfs']:.3f}")
    print(shaft_fatigue(d, Sut, Sy, **options).summary())
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_beam(args) if args.command == "beam" else run_shaft(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
