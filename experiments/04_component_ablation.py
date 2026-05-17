"""
Experiment 04 - Component ablation (radar plot).

Reproduces Figure 5 / Table 6 of the paper: starting from the full
PhysURDF-Gen model and removing one component at a time leaves a distinct
fingerprint on the five evaluation metrics. The components target different
failure modes, so the four configurations form a clear "fingerprint" pattern
on the radar plot.

Metrics shown (all rescaled so that higher = better):
    mIoU, Count Accuracy, Joint Axis Acc., Joint Origin Acc.,
    Physical Executability Rate.

Numbers are taken from the paper's Table 6 (OOD subset).

Run: python experiments/04_component_ablation.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen.plotting import apply_style, save_and_show


# Table 6 of the paper (OOD subset).
# Columns:  mIoU, CountAcc, AxisErr (rad), OriginErr (m), PhysExec rate (%).
RAW = {
    "Full Model":             [0.67, 0.98, 0.24, 0.022, 92],
    "w/o Phys-aware Encoder": [0.64, 0.96, 0.29, 0.028, 85],
    "w/o Hier. Reasoning":    [0.61, 0.93, 0.36, 0.035, 78],
    "w/o DPOL + L_phys":      [0.65, 0.97, 0.34, 0.032, 80],
}

# Normalisation ranges so all axes point in the "higher-is-better" direction
# in [0, 1]. Errors are inverted; rates/IoUs are kept as-is.
AXIS_BOUNDS = [
    # (label, min, max, invert_error)
    ("mIoU",            0.50, 0.75, False),
    ("Count Acc.",      0.85, 1.00, False),
    ("Axis Acc.",       0.0,  0.50, True),   # invert error
    ("Origin Acc.",     0.0,  0.05, True),   # invert error
    ("Phys. Exec.",     60,   95,   False),
]


def normalise(raw_value: float, lo: float, hi: float, invert: bool) -> float:
    if invert:
        return float(np.clip(1.0 - (raw_value - lo) / (hi - lo), 0.0, 1.0))
    return float(np.clip((raw_value - lo) / (hi - lo), 0.0, 1.0))


def main() -> None:
    apply_style()
    labels = [a[0] for a in AXIS_BOUNDS]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]  # close the loop

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, projection="polar")

    colours = ["#2f5496", "#e54848", "#3a8e4a", "#f0a500"]
    for (name, raw), c in zip(RAW.items(), colours):
        vals = [normalise(v, *bounds[1:]) for v, bounds in zip(raw, AXIS_BOUNDS)]
        vals = vals + vals[:1]
        ax.plot(angles, vals, color=c, lw=2, label=name)
        ax.fill(angles, vals, color=c, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_ylim(0, 1.0)
    ax.set_title("Experiment 04: Component ablation (OOD subset, Table 6)\n"
                 "Each removal leaves a distinct fingerprint",
                 pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.05),
              framealpha=0.9)

    # Print the table for the console.
    print(f"\n{'Configuration':<28} {'mIoU':>6} {'CntAcc':>7} "
          f"{'AxisErr':>8} {'OriginErr':>10} {'PhysExec':>9}")
    print("-" * 75)
    for name, raw in RAW.items():
        print(f"  {name:<26} {raw[0]:>6.2f} {raw[1]:>7.2f} "
              f"{raw[2]:>8.2f} {raw[3]:>10.3f} {raw[4]:>8d}%")

    save_and_show(fig, "04_component_ablation.png", show=False)


if __name__ == "__main__":
    main()
