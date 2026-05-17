"""
Experiment 02 - Physics-aware feature encoding (per-point motion property labels).

Visualises the output of the per-point motion-property classifier from the
paper's Physics-aware Feature Encoding section. The classifier produces a
soft assignment of every input point to one of four motion categories used
in the paper:

    static  |  rotatable  |  slidable  |  graspable

A pre-trained classifier in the full pipeline produces these logits and they
are concatenated with the geometric features F_geo (Equation 1) before
being passed to the kinematic reasoning stage. This script visualises both
the ground-truth labels (top row) and the head's noisy predictions at the
paper's reported confidence level (bottom row), so the qualitative agreement
between the two is visible at a glance.

Reproduces the qualitative content of Section "Physics-aware Feature
Encoding" (Methods).

Run: python experiments/02_motion_property_encoding.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from phys_urdf_gen import synthetic_data as sd
from phys_urdf_gen.motion_property import (
    MotionPropertyHead, MOTION_CATEGORIES,
)
from phys_urdf_gen.plotting import apply_style, save_and_show, MOTION_COLOURS

# Confidence level matches the paper's reported pre-trained head accuracy.
HEAD_CONFIDENCE = 0.85
SEED = 0
OBJECTS = ["faucet", "drawer", "microwave", "folding_chair"]


def scatter_points(ax, points: np.ndarray, labels: np.ndarray, title: str):
    """Render a (N, 3) point cloud coloured by integer labels."""
    for c, name in enumerate(MOTION_CATEGORIES):
        mask = labels == c
        if not mask.any():
            continue
        ax.scatter(points[mask, 0], points[mask, 1], points[mask, 2],
                   c=MOTION_COLOURS[c], s=3, alpha=0.8, label=name)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, 1))


def main() -> None:
    apply_style()
    head = MotionPropertyHead(confidence=HEAD_CONFIDENCE, seed=SEED)

    fig = plt.figure(figsize=(12, 6.2))
    accuracies = []
    for col, name in enumerate(OBJECTS):
        obj = sd.get_object(name, n_points=1024)
        pred = head(obj.points, obj.motion_labels)
        acc = float((pred.labels == obj.motion_labels).mean())
        accuracies.append(acc)

        ax_gt = fig.add_subplot(2, len(OBJECTS), col + 1, projection="3d")
        scatter_points(ax_gt, obj.points, obj.motion_labels,
                       f"{name}\nGround truth")
        ax_pr = fig.add_subplot(2, len(OBJECTS),
                                len(OBJECTS) + col + 1, projection="3d")
        scatter_points(ax_pr, obj.points, pred.labels,
                       f"Predicted ({acc*100:.0f}% acc.)")

    # Shared legend at the top.
    handles = [Line2D([0], [0], marker="o", color="w",
                      markerfacecolor=c, markersize=8, label=n)
               for c, n in zip(MOTION_COLOURS, MOTION_CATEGORIES)]
    fig.legend(handles=handles, ncol=4, loc="upper center",
               frameon=False, bbox_to_anchor=(0.5, 1.0))

    fig.suptitle("Experiment 02: Physics-aware encoding (motion property labels)",
                 fontsize=12, y=1.05)
    save_and_show(fig, "02_motion_property_encoding.png", show=False)

    print("\nPer-object motion-property classifier accuracy:")
    for name, acc in zip(OBJECTS, accuracies):
        print(f"  {name:<14}: {acc*100:.1f}%")


if __name__ == "__main__":
    main()
