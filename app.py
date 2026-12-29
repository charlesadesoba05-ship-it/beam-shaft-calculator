"""Streamlit app for the beam and shaft calculator.

Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Let the app run straight from a clone (and on Streamlit Community Cloud) without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from beamcalc import (  # noqa: E402
    DistributedLoad,
    PointLoad,
    fatigue_notch_factor,
    hollow_circle,
    i_beam,
    rectangle,
    required_diameter,
    shaft_fatigue,
    solid_circle,
    solve_beam,
)
from beamcalc.materials import MATERIALS  # noqa: E402
from beamcalc.plotting import plot_beam  # noqa: E402
from beamcalc.shafts import CRITERIA, RELIABILITY_FACTORS, SURFACE_FACTORS  # noqa: E402

st.set_page_config(page_title="Beam and Shaft Calculator", layout="wide")
st.title("Beam and Shaft Calculator")
st.caption("Units: N, mm, MPa. Moments shown in N·m.")

beam_tab, shaft_tab = st.tabs(["Beam", "Shaft fatigue"])

with beam_tab:
    left, right = st.columns([1, 2])
    with left:
        support = st.radio("Support", ["simply_supported", "cantilever"],
                           format_func=lambda s: s.replace("_", " ").title(), horizontal=True)
        length = st.number_input("Span L [mm]", min_value=1.0, value=2000.0, step=100.0)
        material = st.selectbox("Material", list(MATERIALS), format_func=lambda k: MATERIALS[k].name, index=1)
        shape = st.selectbox("Section", ["Rectangle", "Round bar", "Tube", "I-beam"])
        if shape == "Rectangle":
            section = rectangle(st.number_input("Width b [mm]", 1.0, value=50.0), st.number_input("Depth h [mm]", 1.0, value=100.0))
        elif shape == "Round bar":
            section = solid_circle(st.number_input("Diameter d [mm]", 1.0, value=60.0))
        elif shape == "Tube":
            section = hollow_circle(st.number_input("Outer diameter [mm]", 1.0, value=60.0), st.number_input("Inner diameter [mm]", 0.1, value=50.0))
        else:
            section = i_beam(st.number_input("Flange width b [mm]", 1.0, value=100.0), st.number_input("Depth h [mm]", 1.0, value=200.0),
                             st.number_input("Flange thickness tf [mm]", 0.1, value=10.0), st.number_input("Web thickness tw [mm]", 0.1, value=6.0))

        st.markdown("**Loads** (point: P in N at start; distributed: w in N/mm from start to end)")
        loads = st.data_editor(
            pd.DataFrame([{"type": "point", "value": 5000.0, "start": 1000.0, "end": None},
                          {"type": "distributed", "value": 2.0, "start": 0.0, "end": 2000.0}]),
            column_config={"type": st.column_config.SelectboxColumn(options=["point", "distributed"], required=True)},
            num_rows="dynamic",
            width="stretch",
        )

    with right:
        points, udls = [], []
        for row in loads.dropna(subset=["type", "value", "start"]).itertuples():
            if row.type == "point":
                points.append(PointLoad(float(row.value), float(row.start)))
            elif not pd.isna(row.end):
                udls.append(DistributedLoad(float(row.value), float(row.start), float(row.end)))
        try:
            result = solve_beam(length, MATERIALS[material].E, support=support,
                                point_loads=points, distributed_loads=udls, section=section)
        except ValueError as exc:
            st.error(str(exc))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Max bending moment", f"{result.max_moment / 1e3:,.2f} N·m")
            c2.metric("Max bending stress", f"{result.max_bending_stress:,.1f} MPa")
            c3.metric("Max deflection", f"{result.max_deflection:.3f} mm")
            sf = MATERIALS[material].Sy / result.max_bending_stress
            st.write(f"Static safety factor against yield (Sy = {MATERIALS[material].Sy:g} MPa): **{sf:.2f}**  ·  "
                     f"Span/deflection ratio: **L/{length / result.max_deflection:,.0f}**")
            st.pyplot(plot_beam(result))

with shaft_tab:
    left, right = st.columns([1, 2])
    with left:
        material = st.selectbox("Shaft material", list(MATERIALS), format_func=lambda k: MATERIALS[k].name, index=3)
        Sut = st.number_input("Ultimate strength Sut [MPa]", 1.0, value=float(MATERIALS[material].Sut))
        Sy = st.number_input("Yield strength Sy [MPa]", 1.0, value=float(MATERIALS[material].Sy))
        d = st.number_input("Diameter d [mm]", 3.0, 250.0, value=30.0)
        Ma = st.number_input("Bending moment (rotating, fully reversed) [N·m]", 0.0, value=150.0)
        Tm = st.number_input("Steady torque [N·m]", 0.0, value=120.0)
        kt = st.number_input("Kt (bending)", 1.0, value=1.7)
        kts = st.number_input("Kts (torsion)", 1.0, value=1.4)
        q = st.slider("Notch sensitivity q", 0.0, 1.0, 0.85)
        qs = st.slider("Notch sensitivity qs", 0.0, 1.0, 0.9)
        surface = st.selectbox("Surface finish", list(SURFACE_FACTORS), index=1)
        reliability = st.selectbox("Reliability", sorted(RELIABILITY_FACTORS), index=3)
        criterion = st.selectbox("Fatigue criterion", CRITERIA)
        target = st.number_input("Target safety factor", 0.5, value=2.0)

    with right:
        opts = dict(Ma=Ma * 1e3, Tm=Tm * 1e3, Kf=fatigue_notch_factor(kt, q), Kfs=fatigue_notch_factor(kts, qs),
                    criterion=criterion, surface=surface, reliability=reliability)
        try:
            r = shaft_fatigue(d, Sut, Sy, **opts)
        except ValueError as exc:
            st.error(str(exc))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Fatigue safety factor", f"{r.n_fatigue:.2f}")
            c2.metric("Yield safety factor", f"{r.n_yield:.2f}")
            c3.metric("Endurance limit Se", f"{r.Se:.0f} MPa")
            st.code(r.summary())
            try:
                st.success(f"Smallest diameter for n = {target:g}: {required_diameter(target, Sut, Sy, **opts):.2f} mm")
            except ValueError as exc:
                st.warning(str(exc))
            ds = np.linspace(max(3.0, d * 0.5), min(250.0, d * 1.8), 80)
            chart = pd.DataFrame({"diameter [mm]": ds,
                                  "fatigue safety factor": [shaft_fatigue(x, Sut, Sy, **opts).n_fatigue for x in ds]})
            st.line_chart(chart, x="diameter [mm]", y="fatigue safety factor")
