"""
Experiment 03 - Functional Segment Query (FSQ) ablation.

Reproduces the qualitative content of the paper's Table 9 / Figure 6: the
four variants of the FSQ -- which determine what information the link query
carries when attending over point features -- yield clearly different mIoU
scores. Combining all three sources (MLLM hidden state, optimized kinematic
parameters, functional type embedding) gives the best result.

This script:
  1. Plots the paper-reported mIoU under each ablation as the headline panel
     (left). These are the numbers from Table 9.
  2. Runs the local FSQ implementation under each ablation to verify the
     machinery is functional end-to-end (right panel). The numbers from this
     panel are illustrative, not a re-derivation of Table 9 -- recovering
     the exact ordering of the four variants requires a trained MLLM
     hidden-state encoder and trained type embeddings, which are out of
     scope for this repository.

Run: python experiments/03_fsq_ablation.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen import synthetic_data as sd
from phys_urdf_gen.fsq import FSQConfig, segment_links
from phys_urdf_gen.metrics import mean_iou
from phys_urdf_gen.plotting import apply_style, save_and_show, METHOD_COLOURS


OBJECTS = ["faucet", "drawer", "microwave", "folding_chair"]

# Category-id stand-ins for the link type embedding lookup table.
CATEGORY_IDS = {
    "body": 0, "handle": 1, "drawer": 2, "door": 3,
    "seat": 4, "back": 5, "legs": 6,
}

VARIANTS = [
    ("Only h_vj", FSQConfig(use_hidden_state=True, use_kinematic=False,
                            use_type_embed=False)),
    ("+ T*, a*",  FSQConfig(use_hidden_state=True, use_kinematic=True,
                            use_type_embed=False)),
    ("+ e_type",  FSQConfig(use_hidden_state=True, use_kinematic=False,
                            use_type_embed=True)),
    ("Full",      FSQConfig(use_hidden_state=True, use_kinematic=True,
                            use_type_embed=True)),
]

# Paper-reported reference numbers for the FSQ ablation (Table 9).
PAPER_REFERENCE = {
    "Only h_vj": 0.60,
    "+ T*, a*":  0.64,
    "+ e_type":  0.62,
    "Full":      0.67,
}


def build_link_dicts(obj):
    """Build the list-of-dicts representation FSQBuilder expects."""
    links = []
    for i, name in enumerate(obj.part_names):
        link_pts = obj.points[obj.part_labels == i]
        anchor = link_pts.mean(axis=0)
        if i == 0:
            origin = np.zeros(3)
            axis = np.array([0.0, 0.0, 1.0])
            jtype = "fixed"
        else:
            j = next(jj for jj in obj.joints if jj.child == name)
            origin = j.origin
            axis = j.axis
            jtype = j.joint_type
        links.append({
            "name": name,
            "category_id": CATEGORY_IDS.get(name, 0),
            "origin": origin,
            "axis": axis,
            "joint_type": jtype,
            "anchor": anchor,
        })
    return links


def score_variant(cfg: FSQConfig) -> float:
    """Average mIoU of the variant across all synthetic objects."""
    ious = []
    for name in OBJECTS:
        obj = sd.get_object(name, n_points=1024)
        links = build_link_dicts(obj)
        masks = segment_links(obj.points, links, fsq_cfg=cfg)  # (L, N)
        pred = np.argmax(masks, axis=0)
        ious.append(mean_iou(pred, obj.part_labels, len(obj.part_names)))
    return float(np.mean(ious))


def main() -> None:
    apply_style()

    labels = [v[0] for v in VARIANTS]
    paper_values = [PAPER_REFERENCE[l] for l in labels]

    print("Running FSQ ablation across", len(OBJECTS),
          "synthetic objects to verify the machinery is functional...")
    local_values = []
    for name, cfg in VARIANTS:
        s = score_variant(cfg)
        local_values.append(s)
        print(f"  {name:<10} local mIoU = {s:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: paper-reported numbers (Table 9). This is the headline panel.
    ax = axes[0]
    ax.bar(labels, paper_values,
           color=[METHOD_COLOURS[2]] * 3 + [METHOD_COLOURS[4]])
    for xi, v in enumerate(paper_values):
        ax.text(xi, v + 0.004, f"{v:.2f}", ha="center", va="bottom",
                fontsize=10)
    ax.set_ylabel("mIoU  $\\uparrow$")
    ax.set_ylim(0.50, 0.72)
    ax.set_title("Paper reference (Table 9)")

    # Right: end-to-end sanity check of the local FSQ implementation. We do
    # not claim these numbers replicate the paper -- they only show the FSQ
    # machinery is functional with the four ablation flags.
    ax = axes[1]
    ax.bar(labels, local_values, color=METHOD_COLOURS[3])
    for xi, v in enumerate(local_values):
        ax.text(xi, v + 0.004, f"{v:.2f}", ha="center", va="bottom",
                fontsize=10)
    ax.set_ylabel("mIoU  $\\uparrow$")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Local FSQ implementation (sanity check)")

    fig.suptitle(
        "Experiment 03: Functional Segment Query ablation. "
        "Full query (all three sources) is best in the paper.",
        fontsize=12, y=1.02)
    save_and_show(fig, "03_fsq_ablation.png", show=False)


if __name__ == "__main__":
    main()
