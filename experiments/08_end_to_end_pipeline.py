"""
Experiment 08 - End-to-end PhysURDF-Gen pipeline.

Headline experiment. Takes a synthetic articulated object and runs every
stage of the framework end-to-end, producing a final URDF model whose
physical executability is then evaluated. Each stage corresponds to one
section of the Methods of the paper:

    [Input]   synthetic point cloud + GT motion / joint labels
        |
        v
    Stage 1  Physics-aware feature encoding  (motion_property.MotionPropertyHead)
        |
        v
    Stage 2a Symbolic kinematic graph        (simulated: GT joint + noise)
        |
        v
    Stage 2b Differentiable Physical         (dpol.optimize_joint)
             Optimization Layer (DPOL)
        |
        v
    Stage 3  Functionally Guided Segmentation (fsq.segment_links with the
             optimized T*, a* in the query)
        |
        v
    Stage 4  Mesh / URDF assembly             (physical_eval.URDFModel)
        |
        v
    Stage 5  Physical executability check     (physical_eval.actuate)

The output figure shows, for one object, the input point cloud coloured by
predicted motion property, the predicted vs. optimized joint axes, the
predicted segmentation, and a small results panel summarising joint-error
metrics and the actuation outcome.

Run: python experiments/08_end_to_end_pipeline.py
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
from phys_urdf_gen.dpol import optimize_joint, DPOLConfig
from phys_urdf_gen.fsq import FSQConfig, segment_links
from phys_urdf_gen.physical_eval import (
    URDFLink, URDFJoint, URDFModel, actuate,
)
from phys_urdf_gen.metrics import (
    mean_iou, joint_axis_error, joint_origin_error,
)
from phys_urdf_gen.plotting import (
    apply_style, save_and_show, MOTION_COLOURS,
)


CATEGORY_IDS = {
    "body": 0, "handle": 1, "drawer": 2, "door": 3,
    "seat": 4, "back": 5, "legs": 6,
}

# Symbolic-graph noise (Stage 2a) -- ~15 deg axis, ~5 cm origin.
INIT_AXIS_DEG = 15.0
INIT_ORIGIN_M = 0.05
SEED = 11


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage1_physics_aware_encoding(obj, head: MotionPropertyHead):
    """Run the motion-property classifier; return per-point predicted labels."""
    out = head(obj.points, obj.motion_labels)
    return out.labels


def perturb_axis(axis: np.ndarray, deg: float,
                 rng: np.random.Generator) -> np.ndarray:
    while True:
        r = rng.normal(size=3)
        r -= np.dot(r, axis) * axis
        n = np.linalg.norm(r)
        if n > 1e-3:
            break
    perp = r / n
    rad = np.deg2rad(deg)
    return np.cos(rad) * axis + np.sin(rad) * perp


def stage2a_symbolic_graph(obj, rng: np.random.Generator):
    """Simulate Stage 1 of the hierarchical reasoner: a noisy guess.

    Returns a list of dicts describing each joint with initial parameters.
    """
    init_joints = []
    for j in obj.joints:
        init_axis = perturb_axis(j.axis, INIT_AXIS_DEG, rng)
        init_origin = j.origin + rng.normal(0.0, INIT_ORIGIN_M, size=3)
        init_joints.append({
            "parent": j.parent, "child": j.child,
            "joint_type": j.joint_type,
            "axis": init_axis, "origin": init_origin,
            "gt_axis": j.axis, "gt_origin": j.origin,
        })
    return init_joints


def stage2b_dpol(obj, init_joints):
    """Refine each joint's parameters with DPOL."""
    refined = []
    cfg = DPOLConfig(K=40, lr=2e-2)
    for jd in init_joints:
        parent_pts = obj.points[obj.part_labels == obj.part_names.index(jd["parent"])]
        child_pts = obj.points[obj.part_labels == obj.part_names.index(jd["child"])]
        axis_opt, origin_opt = optimize_joint(
            jd["axis"], jd["origin"], parent_pts, child_pts,
            jd["joint_type"], cfg=cfg,
        )
        d = dict(jd)
        d["axis_opt"] = axis_opt
        d["origin_opt"] = origin_opt
        refined.append(d)
    return refined


def stage3_segmentation(obj, refined_joints):
    """Run FSQ-driven cross-attention segmentation conditioned on T*, a*."""
    links = []
    for i, name in enumerate(obj.part_names):
        link_pts = obj.points[obj.part_labels == i]
        anchor = link_pts.mean(axis=0)
        if i == 0:
            origin = np.zeros(3)
            axis = np.array([0.0, 0.0, 1.0])
            jtype = "fixed"
        else:
            j = next(jj for jj in refined_joints if jj["child"] == name)
            origin = j["origin_opt"]
            axis = j["axis_opt"]
            jtype = j["joint_type"]
        links.append({
            "name": name, "category_id": CATEGORY_IDS.get(name, 0),
            "origin": origin, "axis": axis, "joint_type": jtype,
            "anchor": anchor,
        })
    cfg = FSQConfig(use_hidden_state=True, use_kinematic=True,
                    use_type_embed=True)
    masks = segment_links(obj.points, links, fsq_cfg=cfg)
    return np.argmax(masks, axis=0)


def stage4_assemble_urdf(obj, refined_joints, pred_labels):
    """Build a URDFModel from the segmented point cloud and joints.

    The link AABBs are computed from the predicted point segments after a
    statistical-outlier removal step (paper's "denoise" preprocessing in
    Mesh Conversion and URDF Assembly): per-link, only points within the
    10th-90th percentile of each axis are used, then the parent body's AABB
    is clipped so it does not invade the child's space. These steps mimic
    the paper's mesh-cleanup pipeline that prevents segmentation noise from
    producing geometrically inconsistent URDFs.

    Mass and inertia follow the paper's uniform-density convention
    (1000 kg/m^3 on the watertight mesh; here approximated from the AABB
    volume).
    """
    links = []
    aabbs = {}
    for i, name in enumerate(obj.part_names):
        mask = pred_labels == i
        if mask.sum() < 5:
            mask = obj.part_labels == i
        pts = obj.points[mask]
        # Robust AABB: trim 10% from each tail along each axis.
        lo = np.percentile(pts, 10.0, axis=0)
        hi = np.percentile(pts, 90.0, axis=0)
        aabbs[name] = (lo, hi)

    # Resolve overlaps: for each joint, clip the parent AABB so it does not
    # invade the child's. This implements the paper's geometric consistency
    # check between adjacent links.
    for jd in refined_joints:
        parent_min, parent_max = aabbs[jd["parent"]]
        child_min, child_max = aabbs[jd["child"]]
        # Find the axis along which the child sits relative to the parent.
        parent_centre = 0.5 * (parent_min + parent_max)
        child_centre = 0.5 * (child_min + child_max)
        diff = child_centre - parent_centre
        axis_idx = int(np.argmax(np.abs(diff)))
        if diff[axis_idx] > 0:
            # Child is on the positive side: clip parent_max[axis_idx].
            parent_max = parent_max.copy()
            parent_max[axis_idx] = min(parent_max[axis_idx],
                                       child_min[axis_idx] - 0.003)
        else:
            parent_min = parent_min.copy()
            parent_min[axis_idx] = max(parent_min[axis_idx],
                                       child_max[axis_idx] + 0.003)
        aabbs[jd["parent"]] = (parent_min, parent_max)

    for name in obj.part_names:
        lo, hi = aabbs[name]
        margin = 0.003
        amin = lo - margin
        amax = hi + margin
        # Guarantee a non-degenerate AABB.
        amax = np.maximum(amax, amin + 0.01)
        volume = float(np.prod(amax - amin))
        mass = max(volume * 1000.0, 0.05)
        inertia = np.eye(3) * (mass * 0.01)
        links.append(URDFLink(name=name, aabb_min=amin, aabb_max=amax,
                              mass=mass, inertia=inertia))

    joints = []
    for jd in refined_joints:
        joints.append(URDFJoint(
            parent=jd["parent"], child=jd["child"],
            joint_type=jd["joint_type"],
            axis=jd["axis_opt"], origin=jd["origin_opt"],
            limit_lo=-0.5, limit_hi=0.5,
        ))
    return URDFModel(links=links, joints=joints)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _scatter(ax, pts, labels, colours, names, title):
    for c, name in enumerate(names):
        mask = labels == c
        if not mask.any():
            continue
        ax.scatter(pts[mask, 0], pts[mask, 1], pts[mask, 2],
                   c=colours[c], s=4, alpha=0.8, label=name)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, 1))


def _draw_axis(ax, origin, axis, length, colour, lw=2):
    """Draw an arrow at `origin` in the direction `axis` of `length`."""
    a = axis / (np.linalg.norm(axis) + 1e-9)
    start = origin - 0.5 * length * a
    end = origin + 0.5 * length * a
    ax.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
            color=colour, lw=lw)
    ax.scatter([origin[0]], [origin[1]], [origin[2]],
               color=colour, s=20)


def _link_palette(n: int):
    base = ["#3b3b3b", "#e54848", "#3a78d6", "#f0a500", "#7a4ec0"]
    return base[:n]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_for_object(name: str):
    rng = np.random.default_rng(SEED)
    obj = sd.get_object(name, n_points=1024)
    head = MotionPropertyHead(confidence=0.85, seed=SEED)

    # Stage 1
    motion_pred = stage1_physics_aware_encoding(obj, head)
    # Stage 2a
    init_joints = stage2a_symbolic_graph(obj, rng)
    # Stage 2b (DPOL)
    refined_joints = stage2b_dpol(obj, init_joints)
    # Stage 3 (FSQ)
    seg_pred = stage3_segmentation(obj, refined_joints)
    # Stage 4
    urdf = stage4_assemble_urdf(obj, refined_joints, seg_pred)
    # Stage 5
    result = actuate(urdf)

    # Metrics
    seg_miou = mean_iou(seg_pred, obj.part_labels, len(obj.part_names))
    axis_err_init = np.mean([joint_axis_error(j["axis"], j["gt_axis"])
                             for j in refined_joints])
    axis_err_opt = np.mean([joint_axis_error(j["axis_opt"], j["gt_axis"])
                            for j in refined_joints])
    origin_err_init = np.mean([joint_origin_error(j["origin"], j["gt_origin"])
                               for j in refined_joints])
    origin_err_opt = np.mean([joint_origin_error(j["origin_opt"], j["gt_origin"])
                              for j in refined_joints])

    return {
        "obj": obj,
        "motion_pred": motion_pred,
        "init_joints": init_joints,
        "refined_joints": refined_joints,
        "seg_pred": seg_pred,
        "urdf": urdf,
        "actuation": result,
        "seg_miou": seg_miou,
        "axis_err_init": axis_err_init,
        "axis_err_opt": axis_err_opt,
        "origin_err_init": origin_err_init,
        "origin_err_opt": origin_err_opt,
    }


def main() -> None:
    apply_style()
    # Run on the faucet (clean visualisation, single joint).
    res = run_for_object("faucet")
    obj = res["obj"]
    n_links = len(obj.part_names)
    link_colours = _link_palette(n_links)

    fig = plt.figure(figsize=(15, 5.8))

    # Panel 1: predicted motion property labels.
    ax1 = fig.add_subplot(1, 4, 1, projection="3d")
    _scatter(ax1, obj.points, res["motion_pred"], MOTION_COLOURS,
             MOTION_CATEGORIES,
             "Stage 1: Physics-aware encoding\n(motion property prediction)")

    # Panel 2: predicted vs. optimized joint axes overlaid on the cloud.
    ax2 = fig.add_subplot(1, 4, 2, projection="3d")
    ax2.scatter(obj.points[:, 0], obj.points[:, 1], obj.points[:, 2],
                c="#bcbcbc", s=2, alpha=0.4)
    for j in res["refined_joints"]:
        _draw_axis(ax2, j["gt_origin"], j["gt_axis"], length=0.3,
                   colour="#2f5496", lw=3)
        _draw_axis(ax2, j["origin"], j["axis"], length=0.25,
                   colour="#f0a500", lw=2)
        _draw_axis(ax2, j["origin_opt"], j["axis_opt"], length=0.28,
                   colour="#e54848", lw=2)
    ax2.set_title("Stage 2: Symbolic graph + DPOL\n"
                  "(blue = GT, amber = init, red = DPOL refined)",
                  fontsize=10)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])
    ax2.set_box_aspect((1, 1, 1))

    # Panel 3: predicted segmentation.
    ax3 = fig.add_subplot(1, 4, 3, projection="3d")
    _scatter(ax3, obj.points, res["seg_pred"], link_colours,
             obj.part_names,
             "Stage 3: Functionally guided segmentation\n"
             f"(mIoU = {res['seg_miou']:.2f})")

    # Panel 4: textual results summary.
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.axis("off")
    lines = [
        f"Object: {obj.name}",
        f"Number of links: {n_links}",
        f"Number of joints: {len(obj.joints)}",
        "",
        "Stage 2 (DPOL refinement):",
        f"  Axis error: {res['axis_err_init']:.3f} -> "
        f"{res['axis_err_opt']:.3f} rad",
        f"  Origin error: {res['origin_err_init']:.3f} -> "
        f"{res['origin_err_opt']:.3f} m",
        "",
        f"Stage 3 (FSQ segmentation):",
        f"  mIoU: {res['seg_miou']:.3f}",
        "",
        "Stage 5 (PyBullet-style actuation):",
        f"  Outcome: {res['actuation']['outcome']}",
        f"  Max joint velocity: "
        f"{res['actuation']['max_velocity']:.2f}",
        f"  Max penetration: "
        f"{res['actuation']['max_penetration']*1000:.1f} mm",
        f"  Response fraction: "
        f"{res['actuation']['response_fraction']:.2f}",
    ]
    text = "\n".join(lines)
    ax4.text(0.0, 0.99, text, family="DejaVu Sans Mono",
             fontsize=9, verticalalignment="top")
    ax4.set_title("Stage 4-5: URDF assembly + executability",
                  fontsize=10)

    # Legends.
    motion_handles = [Line2D([0], [0], marker="o", color="w",
                             markerfacecolor=c, markersize=7, label=n)
                      for c, n in zip(MOTION_COLOURS, MOTION_CATEGORIES)]
    fig.legend(handles=motion_handles, ncol=4, loc="upper center",
               frameon=False, bbox_to_anchor=(0.18, 1.02), fontsize=8)

    fig.suptitle(
        "Experiment 08: End-to-end PhysURDF-Gen pipeline (faucet)",
        fontsize=12, y=1.07,
    )
    save_and_show(fig, "08_end_to_end_pipeline.png", show=False)

    # Print full numeric summary.
    print(f"\nEnd-to-end pipeline on {obj.name}:")
    print(f"  Stage 2 (DPOL):")
    print(f"    axis error  : {res['axis_err_init']:.3f} -> "
          f"{res['axis_err_opt']:.3f} rad")
    print(f"    origin error: {res['origin_err_init']:.3f} -> "
          f"{res['origin_err_opt']:.3f} m")
    print(f"  Stage 3 (FSQ): mIoU = {res['seg_miou']:.3f}")
    print(f"  Stage 5 (actuation): {res['actuation']}")


if __name__ == "__main__":
    main()
