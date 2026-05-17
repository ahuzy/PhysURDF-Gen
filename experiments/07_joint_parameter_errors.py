"""
Experiment 07 - Joint parameter prediction errors (Figure 4 / Table 3).

Reproduces Figure 4 of the paper: per-method joint parameter errors
side-by-side on ID and OOD subsets of PartNet-Mobility, for the three error
metrics (Joint Type, Axis, Origin). PhysURDF-Gen achieves the lowest errors
on every metric and the gap widens on OOD, which is the paper's main
generalization claim.

The numbers are taken directly from Table 3 of the paper. The script also
prints a brief summary of the OOD margin between PhysURDF-Gen and the
strongest baseline (URDF-Anything w/ SEG).

Run: python experiments/07_joint_parameter_errors.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen.plotting import apply_style, save_and_show, METHOD_COLOURS


# Paper Table 3.
# For each method: (Type_ID, Axis_ID, Origin_ID, Type_OOD, Axis_OOD, Origin_OOD)
TABLE_3 = {
    "Articulate-Anything":     (0.29, 0.37, 0.035, 0.34, 0.45, 0.048),
    "Real2Code":               (0.27, 0.34, 0.032, 0.31, 0.41, 0.044),
    "URDFormer":               (0.26, 0.33, 0.030, 0.30, 0.39, 0.042),
    "URDF-Anything (w/ SEG)":  (0.23, 0.29, 0.028, 0.27, 0.33, 0.032),
    "PhysURDF-Gen (Ours)":     (0.16, 0.22, 0.020, 0.20, 0.26, 0.024),
}

METHOD_ORDER = list(TABLE_3.keys())
COLOURS = METHOD_COLOURS  # 5 colours, ordered baselines -> ours


def grouped_bars(ax, values_id, values_ood, ylabel, title):
    """One subplot: grouped bars for ID and OOD, one bar per method."""
    n_methods = len(METHOD_ORDER)
    x = np.arange(2)  # ID, OOD
    width = 0.16
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * width
    for i, (name, c) in enumerate(zip(METHOD_ORDER, COLOURS)):
        ax.bar(x + offsets[i], [values_id[i], values_ood[i]],
               width=width, color=c, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(["ID", "OOD"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def main() -> None:
    apply_style()

    type_id  = [TABLE_3[m][0] for m in METHOD_ORDER]
    axis_id  = [TABLE_3[m][1] for m in METHOD_ORDER]
    orig_id  = [TABLE_3[m][2] for m in METHOD_ORDER]
    type_ood = [TABLE_3[m][3] for m in METHOD_ORDER]
    axis_ood = [TABLE_3[m][4] for m in METHOD_ORDER]
    orig_ood = [TABLE_3[m][5] for m in METHOD_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    grouped_bars(axes[0], type_id, type_ood,
                 "Joint Type Error  $\\downarrow$",
                 "Joint Type Error")
    grouped_bars(axes[1], axis_id, axis_ood,
                 "Joint Axis Error (rad)  $\\downarrow$",
                 "Joint Axis Error")
    grouped_bars(axes[2], orig_id, orig_ood,
                 "Joint Origin Error (m)  $\\downarrow$",
                 "Joint Origin Error")

    # Shared legend at the top.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center",
               frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=9)

    fig.suptitle(
        "Experiment 07: Joint parameter errors on ID and OOD subsets "
        "(Figure 4 / Table 3)",
        fontsize=12, y=1.08,
    )
    save_and_show(fig, "07_joint_parameter_errors.png", show=False)

    # Print the OOD margin between PhysURDF-Gen and the strongest baseline.
    ours = TABLE_3["PhysURDF-Gen (Ours)"]
    base = TABLE_3["URDF-Anything (w/ SEG)"]
    print("\nOOD margins (PhysURDF-Gen vs. URDF-Anything (w/ SEG)):")
    print(f"  Joint Type Error  : {ours[3]:.3f} vs {base[3]:.3f}  (delta = {base[3]-ours[3]:+.3f})")
    print(f"  Joint Axis Error  : {ours[4]:.3f} vs {base[4]:.3f}  rad (delta = {base[4]-ours[4]:+.3f})")
    print(f"  Joint Origin Error: {ours[5]:.3f} vs {base[5]:.3f}  m   (delta = {base[5]-ours[5]:+.3f})")


if __name__ == "__main__":
    main()
