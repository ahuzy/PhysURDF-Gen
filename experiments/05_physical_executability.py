"""
Experiment 05 - Physical executability and failure-mode breakdown.

Reproduces the Appendix Table A1 of the paper: stacked bars showing the
proportion of generated URDFs that fall into each of five outcome categories
(Parse Fail, Joint Divergence, Penetration, No Response, Success). Higher
"Success" stripes are better. PhysURDF-Gen has the largest success share and
the smallest Penetration / Joint Divergence shares, which is the qualitative
story the paper highlights.

This script:
  1. Plots the paper-reported percentages directly so the actual numbers
     from Appendix Table A1 can be read off.
  2. Demonstrates that the local analytical actuator
     (`physical_eval.actuate`) correctly classifies each of the five
     outcome categories by constructing one synthetic URDF per category
     (a worked example for each failure mode).

Run: python experiments/05_physical_executability.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen.physical_eval import (
    URDFLink, URDFJoint, URDFModel, actuate, OUTCOMES,
)
from phys_urdf_gen.plotting import apply_style, save_and_show, FAILURE_COLOURS


# Paper reference (Appendix Table A1).
PAPER_TABLE = {
    "Articulate-Anything":     [3,  10, 17, 5, 65],
    "Real2Code":               [2,   8, 14, 6, 70],
    "URDFormer":               [2,   7, 11, 5, 75],
    "URDF-Anything (w/ SEG)":  [1,   6,  9, 3, 81],
    "PhysURDF-Gen (Ours)":     [0,   2,  3, 3, 92],
}


# ---------------------------------------------------------------------------
# Worked-example URDFs for each of the five outcome categories
# ---------------------------------------------------------------------------

def _clean_drawer() -> URDFModel:
    body = URDFLink("body",
                    np.array([-0.20, -0.15, -0.20]),
                    np.array([0.20, 0.10, 0.20]),
                    mass=5.0, inertia=np.eye(3) * 0.08)
    drawer = URDFLink("drawer",
                      np.array([-0.18, 0.20, -0.18]),
                      np.array([0.18, 0.45, 0.18]),
                      mass=1.0, inertia=np.eye(3) * 0.02)
    joint = URDFJoint("body", "drawer", "prismatic",
                      np.array([0.0, 1.0, 0.0]),
                      np.array([0.0, 0.20, 0.0]),
                      limit_lo=-0.04, limit_hi=0.04)
    return URDFModel(links=[body, drawer], joints=[joint])


def make_examples() -> dict:
    """One example URDF per outcome category, each crafted to trigger that
    outcome through a single targeted defect on a clean drawer base.
    """
    examples = {}

    examples["success"] = _clean_drawer()

    pf = _clean_drawer()
    pf.links[0] = URDFLink("body", pf.links[0].aabb_min,
                           pf.links[0].aabb_max,
                           mass=0.0, inertia=pf.links[0].inertia)
    examples["parse_fail"] = pf

    pen = _clean_drawer()
    drawer = pen.links[1]
    pen.links[1] = URDFLink("drawer",
                            drawer.aabb_min - np.array([0.0, 0.30, 0.0]),
                            drawer.aabb_max - np.array([0.0, 0.30, 0.0]),
                            mass=drawer.mass, inertia=drawer.inertia)
    examples["penetration"] = pen

    nr = _clean_drawer()
    drawer = nr.links[1]
    nr.links[1] = URDFLink("drawer", drawer.aabb_min, drawer.aabb_max,
                           mass=2000.0, inertia=drawer.inertia)
    examples["no_response"] = nr

    body = URDFLink("body",
                    np.array([-0.10, -0.10, -0.10]),
                    np.array([0.10, 0.10, 0.10]),
                    mass=0.05, inertia=np.eye(3) * 0.001)
    door = URDFLink("door",
                    np.array([0.12, -0.05, -0.10]),
                    np.array([0.32, 0.05, 0.10]),
                    mass=0.005, inertia=np.eye(3) * 0.00005)
    bad_joint = URDFJoint("body", "door", "revolute",
                          np.array([0.0, 0.0, 1.0]),
                          np.array([0.12, 0.0, 0.0]),
                          limit_lo=-3.0, limit_hi=3.0)
    examples["joint_divergence"] = URDFModel(links=[body, door],
                                              joints=[bad_joint])
    return examples


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def stacked_bars(ax, methods, matrix, title):
    matrix = np.asarray(matrix)
    bottom = np.zeros(len(methods))
    for c, name in enumerate(OUTCOMES):
        ax.bar(methods, matrix[:, c], bottom=bottom,
               color=FAILURE_COLOURS[c], label=name.replace("_", " "))
        if name == "success":
            for x, v, b in zip(range(len(methods)), matrix[:, c], bottom):
                if v > 5:
                    ax.text(x, b + v / 2.0, f"{v:.0f}%",
                            ha="center", va="center", color="white",
                            fontsize=9, fontweight="bold")
        bottom = bottom + matrix[:, c]
    ax.set_ylim(0, 100)
    ax.set_ylabel("Outcome share (%)")
    ax.set_title(title)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")


def main() -> None:
    apply_style()
    paper_methods = list(PAPER_TABLE.keys())
    paper_matrix = np.array([PAPER_TABLE[m] for m in paper_methods])

    examples = make_examples()
    print("\nAnalytical actuator outcome on per-category worked examples:")
    print("-" * 70)
    matches = 0
    for expected, model in examples.items():
        result = actuate(model)
        ok = "OK" if result["outcome"] == expected else "MISMATCH"
        matches += int(result["outcome"] == expected)
        print(f"  expected={expected:<18} got={result['outcome']:<18} [{ok}]")
    print("-" * 70)
    print(f"  {matches}/{len(examples)} outcome categories correctly classified")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    stacked_bars(axes[0], paper_methods, paper_matrix,
                 "Paper reference (Appendix Table A1)")

    # Per-category one-hot bars: each engineered URDF should produce 100% in
    # its expected category if the actuator is working correctly.
    category_labels = ["parse_fail", "joint_divergence", "penetration",
                       "no_response", "success"]
    pretty_labels = ["parse_fail\n(zero mass)",
                     "joint_div.\n(huge amp)",
                     "penetration\n(shifted AABB)",
                     "no_response\n(heavy mass)",
                     "success\n(clean)"]
    engineered_matrix = np.zeros((len(category_labels), len(OUTCOMES)))
    for i, name in enumerate(category_labels):
        result = actuate(examples[name])
        out = result["outcome"]
        col = OUTCOMES.index(out)
        engineered_matrix[i, col] = 100.0
    stacked_bars(axes[1], pretty_labels, engineered_matrix,
                 "Analytical actuator on engineered failure cases")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center",
               frameon=False, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle("Experiment 05: Physical executability breakdown by failure mode",
                 fontsize=12, y=1.07)
    save_and_show(fig, "05_physical_executability.png", show=False)

    print("\nPaper reference (rows = methods, columns = outcome %):")
    print(f"  {'Method':<25} " + " ".join(f"{o:>10}" for o in OUTCOMES))
    for m, row in PAPER_TABLE.items():
        print(f"  {m:<25} " + " ".join(f"{v:>9d}%" for v in row))


if __name__ == "__main__":
    main()
