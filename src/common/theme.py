# -*- coding: utf-8 -*-
"""Shared matplotlib white theme for all questions."""
import matplotlib as mpl

THEME = {
    "bg": "#FFFFFF",
    "panel": "#FAFBFC",
    "grid": "#E2E8F0",
    "text": "#1E293B",
    "muted": "#64748B",
}


def apply_theme(dpi: int = 220) -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": THEME["bg"],
            "axes.facecolor": THEME["panel"],
            "savefig.facecolor": THEME["bg"],
            "savefig.dpi": dpi,
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DengXian", "Arial"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": THEME["grid"],
            "axes.labelcolor": THEME["text"],
            "text.color": THEME["text"],
            "xtick.color": THEME["muted"],
            "ytick.color": THEME["muted"],
            "grid.color": THEME["grid"],
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.35,
        }
    )
