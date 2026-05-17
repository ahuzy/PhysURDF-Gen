"""
Synthetic articulated object generator.

Creates point clouds of simple articulated objects (a faucet with a rotating
handle, a drawer with a prismatic joint, a microwave with a hinged door, a
folding chair with nested revolute joints) along with their ground-truth
kinematic parameters. The point clouds are used as input to all experiment
scripts so that no external dataset download is required to reproduce the
visualizations.

The objects roughly match categories used in the paper's PartNet-Mobility
evaluation (cabinet/microwave door, drawer, faucet, chair) but are simplified
to box / disc / cylinder primitives so that the ground-truth joint axis and
origin are known analytically.

Where revolute joints are used, the rotating link is constructed so that the
paper's eigenvector heuristic in E_axis (smallest eigenvector of the child
point covariance approximates the rotational-plane normal) is geometrically
sound: either the rotating link is disc-shaped with its flat face in the
rotational plane (e.g., faucet handle), or the rotating link is observed
across multiple swept configurations so that the rotational plane is the
plane along which point variance is concentrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Joint:
    """Ground-truth joint description for a synthetic articulated object."""

    parent: str
    child: str
    joint_type: str       # "revolute" | "prismatic"
    axis: np.ndarray      # unit 3-vector (direction in world frame)
    origin: np.ndarray    # 3-vector (point on the joint axis)


@dataclass
class ArticulatedObject:
    """Container for a synthetic articulated object."""

    name: str
    points: np.ndarray                       # (N, 3) point cloud
    part_labels: np.ndarray                  # (N,) integer link id per point
    part_names: List[str]                    # name of each link
    joints: List[Joint]                      # ground-truth joints
    motion_labels: np.ndarray = field(default=None)  # (N,) motion category per point

    def __post_init__(self):
        # Derive motion property labels from part / joint information.
        # 0 = static, 1 = rotatable, 2 = slidable, 3 = graspable.
        if self.motion_labels is None:
            self.motion_labels = self._infer_motion_labels()

    def _infer_motion_labels(self) -> np.ndarray:
        labels = np.zeros(len(self.points), dtype=np.int64)
        # Mark each child link with the motion type of its incoming joint.
        for joint in self.joints:
            child_idx = self.part_names.index(joint.child)
            mask = self.part_labels == child_idx
            if joint.joint_type == "revolute":
                labels[mask] = 1
            elif joint.joint_type == "prismatic":
                labels[mask] = 2
        # Mark points near each joint origin as "graspable" -- a surface-level
        # cue used by the affordance head in the paper.
        for joint in self.joints:
            d = np.linalg.norm(self.points - joint.origin, axis=1)
            graspable = d < 0.06
            # Don't overwrite static base points with the graspable label.
            labels[graspable & (labels != 0)] = 3
        return labels


# ---------------------------------------------------------------------------
# Primitive samplers
# ---------------------------------------------------------------------------

def _sample_box(center: np.ndarray, size: np.ndarray, n_points: int,
                rng: np.random.Generator) -> np.ndarray:
    """Sample points on the surface of an axis-aligned box."""
    sx, sy, sz = size / 2.0
    areas = np.array([
        sy * sz, sy * sz,   # +/- x
        sx * sz, sx * sz,   # +/- y
        sx * sy, sx * sy,   # +/- z
    ])
    probs = areas / areas.sum()
    counts = rng.multinomial(n_points, probs)
    pts = []
    face_signs = [(0, +1), (0, -1), (1, +1), (1, -1), (2, +1), (2, -1)]
    for (axis, sign), c in zip(face_signs, counts):
        face = rng.uniform(-1.0, 1.0, size=(c, 3))
        face[:, axis] = sign
        face *= (size / 2.0)
        face += center
        pts.append(face)
    return np.concatenate(pts, axis=0)


def _sample_disc(center: np.ndarray, radius: float, thickness: float,
                 axis: np.ndarray, n_points: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Sample points on a thin disc whose flat face is perpendicular to `axis`.

    Used for parts whose primary extent lies in the rotational plane (e.g., a
    faucet wheel, a clock face, an oven knob). The covariance of these points
    has its smallest eigenvalue along `axis`, matching the paper's heuristic
    for E_axis on revolute joints.
    """
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    # Build an orthonormal frame whose third basis vector is `axis`.
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 \
        else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    # Sample uniformly inside the disc (sqrt for area uniformity).
    r = radius * np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    theta = rng.uniform(0.0, 2 * np.pi, size=n_points)
    h = rng.uniform(-thickness / 2.0, thickness / 2.0, size=n_points)
    local = (r * np.cos(theta))[:, None] * e1 \
        + (r * np.sin(theta))[:, None] * e2 \
        + h[:, None] * axis
    return local + center


def _rotate_points(points: np.ndarray, axis: np.ndarray, origin: np.ndarray,
                   angle: float) -> np.ndarray:
    """Rotate a point cloud about `axis` through `origin` by `angle` radians."""
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return (points - origin) @ R.T + origin


# ---------------------------------------------------------------------------
# Object factories
# ---------------------------------------------------------------------------

def make_faucet(n_points: int = 2048, seed: int = 0) -> ArticulatedObject:
    """A two-part faucet: static body + a disc-shaped revolute handle.

    Mirrors PartNet-Mobility's faucet category. The disc handle is aligned so
    that the smallest eigenvector of the handle's covariance recovers the
    rotation axis -- a clean test bed for DPOL's axis energy.
    """
    rng = np.random.default_rng(seed)
    body_pts = _sample_box(np.array([0.0, 0.0, -0.05]),
                           np.array([0.10, 0.10, 0.20]),
                           n_points // 2, rng)
    # Disc handle whose flat face lies in the xy-plane; rotation axis is z.
    handle_origin = np.array([0.0, 0.0, 0.10])
    handle_axis = np.array([0.0, 0.0, 1.0])
    handle_pts = _sample_disc(handle_origin, radius=0.10, thickness=0.015,
                              axis=handle_axis,
                              n_points=n_points // 2, rng=rng)
    points = np.concatenate([body_pts, handle_pts], axis=0)
    labels = np.concatenate([
        np.zeros(len(body_pts), dtype=np.int64),
        np.ones(len(handle_pts), dtype=np.int64),
    ])
    joint = Joint("body", "handle", "revolute", handle_axis, handle_origin)
    return ArticulatedObject(
        name="faucet",
        points=points,
        part_labels=labels,
        part_names=["body", "handle"],
        joints=[joint],
    )


def make_drawer(n_points: int = 2048, seed: int = 1) -> ArticulatedObject:
    """A two-part drawer: static body + prismatic drawer that slides in +y.

    The drawer point cloud aggregates samples across several slide positions
    so the translational scatter is concentrated along the slide axis (+y),
    matching the paper's heuristic that the principal direction of the child
    point covariance recovers the prismatic axis.
    """
    rng = np.random.default_rng(seed)
    body_pts = _sample_box(np.array([0.0, 0.0, 0.0]),
                           np.array([0.30, 0.30, 0.30]),
                           n_points // 2, rng)
    slide_axis = np.array([0.0, 1.0, 0.0])
    slide_origin = np.array([0.0, 0.15, 0.0])
    # Sample drawer at several slide positions; aggregated scatter is along y.
    n_configs = 8
    offsets = np.linspace(0.05, 0.40, n_configs)
    per_cfg = (n_points // 2) // n_configs
    drawer_parts = []
    for off in offsets:
        d = _sample_box(np.array([0.0, off, 0.0]),
                        np.array([0.25, 0.12, 0.20]),
                        per_cfg, rng)
        drawer_parts.append(d)
    drawer_pts = np.concatenate(drawer_parts, axis=0)
    points = np.concatenate([body_pts, drawer_pts], axis=0)
    labels = np.concatenate([
        np.zeros(len(body_pts), dtype=np.int64),
        np.ones(len(drawer_pts), dtype=np.int64),
    ])
    joint = Joint("body", "drawer", "prismatic", slide_axis, slide_origin)
    return ArticulatedObject(
        name="drawer",
        points=points,
        part_labels=labels,
        part_names=["body", "drawer"],
        joints=[joint],
    )


def make_microwave(n_points: int = 2048, seed: int = 2) -> ArticulatedObject:
    """A microwave: static body + revolute door observed across configurations.

    The door point cloud aggregates samples across several joint
    configurations so the swept rotational fan lies primarily in the xy-plane.
    Its smallest-eigenvalue direction is then z, matching the paper's E_axis
    heuristic.
    """
    rng = np.random.default_rng(seed)
    body_pts = _sample_box(np.array([0.0, 0.0, 0.0]),
                           np.array([0.40, 0.30, 0.25]),
                           n_points // 2, rng)
    hinge_origin = np.array([-0.20, 0.15, 0.0])
    hinge_axis = np.array([0.0, 0.0, 1.0])
    # Sample door panels at multiple sweep angles. A door is thin in z, so
    # we use a thin "flat panel" disc whose normal is the y direction.
    n_configs = 10
    angles = np.linspace(np.deg2rad(0), np.deg2rad(90), n_configs)
    per_cfg = (n_points // 2) // n_configs
    door_parts = []
    for ang in angles:
        # A thin slab: 0.4 x 0.02 x 0.25, hinged on the left edge.
        d = _sample_box(np.array([0.0, 0.16, 0.0]),
                        np.array([0.4, 0.02, 0.25]),
                        per_cfg, rng)
        # Shift so its left edge is at the hinge.
        d[:, 0] += 0.20
        d = _rotate_points(d, hinge_axis, hinge_origin, ang)
        door_parts.append(d)
    door_pts = np.concatenate(door_parts, axis=0)
    points = np.concatenate([body_pts, door_pts], axis=0)
    labels = np.concatenate([
        np.zeros(len(body_pts), dtype=np.int64),
        np.ones(len(door_pts), dtype=np.int64),
    ])
    joint = Joint("body", "door", "revolute", hinge_axis, hinge_origin)
    return ArticulatedObject(
        name="microwave",
        points=points,
        part_labels=labels,
        part_names=["body", "door"],
        joints=[joint],
    )


def make_folding_chair(n_points: int = 2048, seed: int = 3) -> ArticulatedObject:
    """Three-part folding chair with two revolute joints (OOD nested topology).

    The back and legs links are constructed as narrow strips (thin in x) so
    that when swept across multiple angles about an x-axis hinge, their
    aggregated scatter lies almost entirely in the yz plane and x becomes the
    clear smallest-eigenvalue direction. This is the OOD object used to
    demonstrate the nested-topology case from the paper.
    """
    rng = np.random.default_rng(seed)
    seat_pts = _sample_box(np.array([0.0, 0.0, 0.0]),
                           np.array([0.20, 0.40, 0.04]),
                           n_points // 3, rng)

    # Both hinges are along the x-axis, on the front and rear edges of the
    # seat. Each panel is narrow in x so its eigvec along x has the smallest
    # variance even after sweeping in the yz plane.
    back_origin = np.array([0.0, -0.20, 0.0])
    back_axis = np.array([1.0, 0.0, 0.0])
    legs_origin = np.array([0.0, 0.20, 0.0])
    legs_axis = np.array([1.0, 0.0, 0.0])

    n_configs = 10
    per_cfg = (n_points // 3) // n_configs
    angles_back = np.linspace(np.deg2rad(0), np.deg2rad(90), n_configs)
    back_parts = []
    for ang in angles_back:
        b = _sample_box(np.array([0.0, -0.20, 0.20]),
                        np.array([0.08, 0.02, 0.40]),
                        per_cfg, rng)
        b = _rotate_points(b, back_axis, back_origin, ang)
        back_parts.append(b)
    back_pts = np.concatenate(back_parts, axis=0)

    angles_legs = np.linspace(np.deg2rad(-90), np.deg2rad(0), n_configs)
    legs_parts = []
    for ang in angles_legs:
        l = _sample_box(np.array([0.0, 0.20, -0.20]),
                        np.array([0.08, 0.30, 0.02]),
                        per_cfg, rng)
        l = _rotate_points(l, legs_axis, legs_origin, ang)
        legs_parts.append(l)
    legs_pts = np.concatenate(legs_parts, axis=0)

    points = np.concatenate([seat_pts, back_pts, legs_pts], axis=0)
    labels = np.concatenate([
        np.zeros(len(seat_pts), dtype=np.int64),
        np.ones(len(back_pts), dtype=np.int64),
        np.full(len(legs_pts), 2, dtype=np.int64),
    ])
    joints = [
        Joint("seat", "back", "revolute", back_axis, back_origin),
        Joint("seat", "legs", "revolute", legs_axis, legs_origin),
    ]
    return ArticulatedObject(
        name="folding_chair",
        points=points,
        part_labels=labels,
        part_names=["seat", "back", "legs"],
        joints=joints,
    )


# Convenience dictionary used by scripts that need to iterate over objects.
OBJECT_FACTORIES: Dict[str, callable] = {
    "faucet": make_faucet,
    "drawer": make_drawer,
    "microwave": make_microwave,
    "folding_chair": make_folding_chair,
}


def get_object(name: str, **kwargs) -> ArticulatedObject:
    """Look up an object by name; mirrors the paper's category-conditioned use."""
    if name not in OBJECT_FACTORIES:
        raise KeyError(f"Unknown object {name}; choose from {list(OBJECT_FACTORIES)}")
    return OBJECT_FACTORIES[name](**kwargs)
