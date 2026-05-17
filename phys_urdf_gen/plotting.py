"""
Shared matplotlib configuration for all experiment scripts.

Centralising the styling here keeps the experiment scripts themselves short
and gives the generated figures a consistent appearance suitable for
inclusion in supplementary material.
"""

from __future__ import annotations

import os
from typing import List

import matplotlib as mpl
import matplotlib.pyplot as plt


# A discrete colour palette ordered for the four motion categories used in
# the paper: static, rotatable, slidable, graspable.
MOTION_COLOURS: List[str] = [
    "#3b3b3b",  # static    -- grey
    "#e54848",  # rotatable -- red
    "#3a78d6",  # slidable  -- blue
    "#f0a500",  # graspable -- amber
]

# Five-way colour palette for failure-mode bars (matches the paper's table
# ordering: parse_fail, joint_divergence, penetration, no_response, success).
FAILURE_COLOURS: List[str] = [
    "#7d7d7d", "#d95f02", "#cc3366", "#f0a500", "#3a8e4a",
]

# Method colour palette for cross-method comparison plots.
METHOD_COLOURS: List[str] = [
    "#9e9e9e",  # baseline 1
    "#bcbcbc",  # baseline 2
    "#7a7a7a",  # baseline 3
    "#5fa8d3",  # strongest baseline
    "#2f5496",  # ours
]


def apply_style() -> None:
    """Apply a clean, paper-friendly matplotlib style."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "figure.autolayout": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def ensure_output_dir(path: str = "outputs") -> str:
    """Create the output directory used to save figures and return its path."""
    os.makedirs(path, exist_ok=True)
    return path


def save_and_show(fig, filename: str, show: bool = True,
                  out_dir: str = "outputs") -> str:
    """Save `fig` to `out_dir/filename` (creating the dir) and optionally show."""
    ensure_output_dir(out_dir)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, bbox_inches="tight")
    print(f"[saved] {path}")
    if show:
        plt.show()
    return path
