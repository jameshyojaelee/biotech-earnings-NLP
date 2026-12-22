"""Editorial visual design system for Biotech Earnings NLP v2.

Replaces harsh 2018 neon-cyan defaults with a refined obsidian-slate financial
editorial aesthetic: deep charcoal canvas, crisp hairline grids, balanced
emerald/rose/sky/amber semantic tokens, and clean sans-serif hierarchy.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "bg": "#080C14",
    "surface": "#0F1623",
    "surface_alt": "#151F32",
    "border": "#1E293B",
    "grid": "#1B2538",
    "text": "#F1F5F9",
    "text_muted": "#94A3B8",
    "text_dim": "#64748B",
    "emerald": "#10B981",
    "emerald_soft": "#34D399",
    "rose": "#F43F5E",
    "rose_soft": "#FB7185",
    "sky": "#38BDF8",
    "indigo": "#818CF8",
    "violet": "#A78BFA",
    "amber": "#F59E0B",
    "slate_line": "#475569",
}

SUBSECTOR_COLORS = {
    "biopharma": "#10B981",
    "medtech": "#38BDF8",
    "tools": "#A78BFA",
    "services": "#F59E0B",
}

SUBSECTOR_NAMES = {
    "biopharma": "Biotech & Biopharma",
    "medtech": "MedTech & Devices",
    "tools": "Life Sciences Tools",
    "services": "Managed Care & Services",
}


def apply_editorial_theme() -> None:
    """Apply clean, consistent publication-grade dark editorial rcParams."""
    mpl.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "text.color": PALETTE["text"],
            "axes.labelcolor": PALETTE["text_muted"],
            "xtick.color": PALETTE["text_muted"],
            "ytick.color": PALETTE["text_muted"],
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "SF Pro Display", "Helvetica Neue", "DejaVu Sans", "Arial"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["surface_alt"],
            "legend.edgecolor": PALETTE["border"],
            "legend.fontsize": 9.0,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": PALETTE["bg"],
            "savefig.dpi": 300,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean editorial spine removal and grid styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.6, alpha=0.8)
    ax.tick_params(length=0, pad=6)


def add_figure_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    footer: str = "Source: S&P 500 Health Care Earnings Calls (2013–2025) · ProsusAI/FinBERT Full-Softmax · Trading-Day Market Model",
) -> None:
    """Add crisp editorial header + subtle provenance footer."""
    fig.text(0.04, 0.965, title, fontsize=15.5, fontweight="bold", color=PALETTE["text"], va="top")
    fig.text(0.04, 0.928, subtitle, fontsize=10.0, color=PALETTE["text_muted"], va="top")
    fig.text(0.04, 0.015, footer, fontsize=8.0, color=PALETTE["text_dim"], va="bottom")
