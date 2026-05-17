"""
Experiment 01 - Differentiable Physical Optimization Layer (DPOL) convergence.

Illustrates the central technical contribution of the paper: starting from a
coarse symbolic-graph estimate of a joint axis and origin, DPOL refines the
parameters by minimising the physically-motivated energy

    E = lambda_axis * E_axis + lambda_origin * E_origin + lambda_reg * E_reg

over K gradient-descent steps. The axis is kept on the unit sphere via
tangent-space projection at every step.

This script runs DPOL on every synthetic object provided by the package, then
plots:
  * the per-step total energy (left panel)
  * the per-step axis angular error against ground truth (right panel)

Reproduces the qualitative content of the paper's joint-parameter ablation
(Table 4): DPOL drives down both the energy and the axis error, consistently
across object categories.

Run: python experiments/01_dpol_optimization.py
"""

from __future__ import annotations

import os
import sys

# Make the script runnable from anywhere (e.g. inside an IDE).
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import matplotlib.pyplot as plt

from phys_urdf_gen import synthetic_data as sd
from phys_urdf_gen.dpol import optimize_joint, DPOLConfig
from phys_urdf_gen.metrics import joint_axis_error
from phys_urdf_gen.plotting import apply_style, save_and_show, METHOD_COLOURS


# Symbolic-graph initial-estimate noise: ~15 deg axis error, ~5 cm origin
# error, mimicking a moderately accurate output from Stage 1 of the paper's
# hierarchical reasoning module.
AXIS_NOISE_DEG = 15.0
ORIGIN_NOISE_M = 0.05
SEED = 7


def perturb_axis(axis: np.ndarray, deg: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Rotate the given axis by `deg` degrees about a random orthogonal axis."""
    while True:
        random = rng.normal(size=3)
        random -= np.dot(random, axis) * axis
        n = np.linalg.norm(random)
        if n > 1e-3:
            break
    perp = random / n
    rad = np.deg2rad(deg)
    return np.cos(rad) * axis + np.sin(rad) * perp


def run_one(obj_name: str, joint_idx: int, rng: np.random.Generator):
    """Run DPOL for a single joint and return the per-step history."""
    obj = sd.get_object(obj_name)
    joint = obj.joints[joint_idx]
    parent_idx = obj.part_names.index(joint.parent)
    child_idx = obj.part_names.index(joint.child)
    parent_pts = obj.points[obj.part_labels == parent_idx]
    child_pts = obj.points[obj.part_labels == child_idx]

    init_axis = perturb_axis(joint.axis, AXIS_NOISE_DEG, rng)
    init_origin = joint.origin + rng.normal(0.0, ORIGIN_NOISE_M, size=3)

    cfg = DPOLConfig(K=40, lr=2e-2)
    _, _, history = optimize_joint(
        init_axis, init_origin, parent_pts, child_pts,
        joint.joint_type, cfg=cfg, return_trajectory=True,
    )
    energies = np.array([h[2] for h in history])
    axis_errors = np.array([
        joint_axis_error(h[0], joint.axis) for h in history
    ])
    return {
        "object": obj_name,
        "joint_idx": joint_idx,
        "joint_type": joint.joint_type,
        "init_axis_err": joint_axis_error(init_axis, joint.axis),
        "init_origin_err": float(np.linalg.norm(init_origin - joint.origin)),
        "final_axis_err": float(axis_errors[-1]),
        "energies": energies,
        "axis_errors": axis_errors,
    }


def main() -> None:
    apply_style()
    rng = np.random.default_rng(SEED)
    runs = [
        ("faucet", 0),
        ("drawer", 0),
        ("microwave", 0),
        ("folding_chair", 0),
        ("folding_chair", 1),
    ]

    results = [run_one(name, idx, rng) for name, idx in runs]

    # Print a small summary table.
    print(f"\nDPOL refinement results (axis error before -> after, in radians):")
    print("-" * 60)
    for r in results:
        print(f"  {r['object']:<14} joint[{r['joint_idx']}] {r['joint_type']:<10} "
              f"{r['init_axis_err']:.3f}  ->  {r['final_axis_err']:.3f}")
    print("-" * 60)

    # Two-panel figure: energy curves on the left, axis-error curves on the right.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colours = ["#2f5496", "#e54848", "#3a8e4a", "#f0a500", "#9b59b6"]
    for r, c in zip(results, colours):
        label = f"{r['object']}[{r['joint_idx']}] ({r['joint_type']})"
        axes[0].plot(r["energies"], color=c, lw=2, label=label)
        axes[1].plot(r["axis_errors"], color=c, lw=2, label=label)

    axes[0].set_xlabel("DPOL step")
    axes[0].set_ylabel("Total energy  E")
    axes[0].set_title("DPOL energy decreases monotonically")
    axes[0].legend(loc="upper right", framealpha=0.9)

    axes[1].set_xlabel("DPOL step")
    axes[1].set_ylabel("Axis error vs. GT (rad)")
    axes[1].set_title("Axis error converges toward ground truth")
    axes[1].axhline(0, color="black", lw=0.5, alpha=0.5)
    axes[1].legend(loc="upper right", framealpha=0.9)

    fig.suptitle("Experiment 01: DPOL refines coarse joint estimates",
                 fontsize=12, y=1.02)
    save_and_show(fig, "01_dpol_optimization.png", show=False)


if __name__ == "__main__":
    main()
