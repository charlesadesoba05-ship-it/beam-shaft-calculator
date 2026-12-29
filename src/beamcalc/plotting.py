"""Shear, moment and deflection diagrams."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .beams import BeamResult  # noqa: E402


def plot_beam(result: BeamResult, path: str | None = None, title: str | None = None):
    """Draw the three standard diagrams. Saves to ``path`` if given; returns the figure."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    x = result.x
    panels = [
        (result.shear, "Shear force [N]", "#2563eb"),
        (result.moment / 1e3, "Bending moment [N·m]", "#dc2626"),
        (result.deflection, "Deflection [mm] (down +)", "#059669"),
    ]
    for ax, (values, label, color) in zip(axes, panels):
        ax.plot(x, values, color=color, linewidth=2)
        ax.fill_between(x, values, 0, color=color, alpha=0.12)
        ax.axhline(0, color="#374151", linewidth=0.8)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Position along beam x [mm]")
    axes[0].set_title(title or f"{result.support.replace('_', ' ').title()} beam, L = {result.length:g} mm")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
