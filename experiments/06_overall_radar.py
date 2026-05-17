"""
Experiment 06 - Overall performance radar (Figure 2).

Reproduces Figure 2 of the paper: a radar plot comparing PhysURDF-Gen to the
strongest baselines (Uni3D w/ text and URDF-Anything (w/ SEG)) on five
``higher-is-better'' axes derived from Table 1:

    mIoU, Count Accuracy, Joint Type Acc., Joint Axis Acc., Joint Origin Acc.

Error metrics are linearly normalised and inverted (acc = 1 - err / err_max)
exactly as described in the paper's caption. The shaded area for each method
shows the overall performance envelope; PhysURDF-Gen encloses the largest
area.

Run: python experiments/06_overall_radar.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen.plotting import apply_style, save_and_show


# Paper Table 1.
# Columns:  mIoU, CountAcc, TypeErr, AxisErr (rad), OriginErr (m), PhysExec(%)
TABLE_1 = {
    "Uni3D w/o text":          [0.54, 0.84, 0.35, 0.42, 0.041, 68],
    "Uni3D w/ text":           [0.56, 0.86, 0.31, 0.38, 0.038, 72],
    "URDF-Anything (w/ SEG)":  [0.63, 0.97, 0.25, 0.31, 0.030, 81],
    "PhysURDF-Gen (Ours)":     [0.67, 0.98, 0.18, 0.24, 0.022, 92],
}


# (label, lo, hi, invert)
AXES = [
    ("mIoU",            0.40, 0.75, False),
    ("Count Acc.",      0.80, 1.00, False),
    ("Joint Type Acc.", 0.0,  0.50, True),
    ("Joint Axis Acc.", 0.0,  0.55, True),
    ("Joint Orig. Acc.", 0.0, 0.05, True),
    ("Phys. Exec.",     60,   95,   False),
]


def normalise(v: float, lo: float, hi: float, invert: bool) -> float:
    if invert:
        return float(np.clip(1.0 - (v - lo) / (hi - lo), 0.0, 1.0))
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def main() -> None:
    apply_style()
    labels = [a[0] for a in AXES]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="polar")

    colours = ["#bcbcbc", "#7a7a7a", "#5fa8d3", "#2f5496"]
    for (name, raw), c in zip(TABLE_1.items(), colours):
        vals = [normalise(v, *bounds[1:]) for v, bounds in zip(raw, AXES)]
        vals = vals + vals[:1]
        ax.plot(angles, vals, color=c, lw=2, label=name)
        ax.fill(angles, vals, color=c, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"])
    ax.set_ylim(0, 1.0)
    ax.set_title("Experiment 06: Overall performance radar (Figure 2 / Table 1)\n"
                 "All axes are higher-is-better",
                 pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.40, 1.05),
              framealpha=0.9)

    print(f"\nTable 1 (Overall comparison):")
    print(f"  {'Method':<25} mIoU  Count  Type  Axis   Origin  Exec.")
    print("  " + "-" * 60)
    for name, raw in TABLE_1.items():
        print(f"  {name:<25} "
              f"{raw[0]:.2f}  {raw[1]:.2f}  {raw[2]:.2f}  "
              f"{raw[3]:.2f}   {raw[4]:.3f}   {raw[5]}%")

    save_and_show(fig, "06_overall_radar.png", show=False)


if __name__ == "__main__":
    main()
