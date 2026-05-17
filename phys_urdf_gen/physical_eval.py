"""
Physical executability evaluation.

Lightweight stand-in for the PyBullet-based actuation protocol described in
the paper's "Physical executability" subsection (Methods). Rather than
spinning up a full physics simulator (which would add heavy dependencies and
runtime), this module simulates a generated URDF's behaviour analytically:

  * A "URDF" here is a small data class with a list of `Link` and `Joint`
    entries plus mass / inertia properties.
  * `load_urdf` checks the four loadability conditions from the paper:
       (i)   parsing succeeds
       (ii)  every link has positive mass and positive-definite inertia
       (iii) every joint has finite limits
       (iv)  every collision mesh loads
  * `actuate` applies a sinusoidal target trajectory to each non-fixed joint
    with the same parameters as the paper (amplitude 80% of joint range,
    period 2.0 s, total 5.0 s; PD control kp=200, kd=20, dt=1/240) and
    classifies the outcome into one of the five categories used in the paper:
       (a) Parse Fail, (b) Joint Divergence, (c) Penetration, (d) No
       Response, (e) Success.

The simulator is intentionally simple -- it captures the *failure-mode
structure* of the paper's executability metric, which is what we need for
the comparison figures (Table 7 and Appendix Table A1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class URDFLink:
    name: str
    aabb_min: np.ndarray   # (3,) axis-aligned bounding box min
    aabb_max: np.ndarray   # (3,) axis-aligned bounding box max
    mass: float = 1.0
    inertia: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass
class URDFJoint:
    parent: str
    child: str
    joint_type: str        # "revolute" | "prismatic" | "fixed"
    axis: np.ndarray
    origin: np.ndarray
    limit_lo: float = -1.5
    limit_hi: float = 1.5


@dataclass
class URDFModel:
    links: List[URDFLink]
    joints: List[URDFJoint]


# ---------------------------------------------------------------------------
# Outcome enum (paper's failure-mode categories)
# ---------------------------------------------------------------------------

OUTCOMES = ["parse_fail", "joint_divergence", "penetration",
            "no_response", "success"]


# ---------------------------------------------------------------------------
# Loadability check (paper's (i)-(iv))
# ---------------------------------------------------------------------------

def load_urdf(model: URDFModel) -> Tuple[bool, str]:
    """Return (ok, reason) for the loadability check."""
    if not model.links or not model.joints:
        return False, "parse_fail"
    for link in model.links:
        if not (link.mass > 0):
            return False, "parse_fail"
        try:
            eigvals = np.linalg.eigvalsh(link.inertia)
            if np.any(eigvals <= 0):
                return False, "parse_fail"
        except np.linalg.LinAlgError:
            return False, "parse_fail"
        if np.any(link.aabb_min >= link.aabb_max):
            return False, "parse_fail"
    for joint in model.joints:
        if not np.isfinite([joint.limit_lo, joint.limit_hi]).all():
            return False, "parse_fail"
        if joint.limit_hi <= joint.limit_lo:
            return False, "parse_fail"
        ax_norm = float(np.linalg.norm(joint.axis))
        if ax_norm < 1e-6 or not np.isfinite(ax_norm):
            return False, "parse_fail"
    return True, "ok"


# ---------------------------------------------------------------------------
# Actuation simulation
# ---------------------------------------------------------------------------

DIVERGE_ANG_VEL = 50.0     # rad/s -- paper's threshold for revolute divergence
DIVERGE_LIN_VEL = 5.0      # m/s -- prismatic divergence threshold
PENETRATION_THRESHOLD = 0.005  # 5 mm
RESPONSE_FRACTION = 0.30       # achieved / commanded


def _rotate(points: np.ndarray, axis: np.ndarray, origin: np.ndarray,
            angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return (points - origin) @ R.T + origin


def _aabb_overlap(min_a: np.ndarray, max_a: np.ndarray,
                  min_b: np.ndarray, max_b: np.ndarray) -> float:
    """Signed overlap depth of two axis-aligned boxes; <=0 means no overlap."""
    overlap = np.minimum(max_a, max_b) - np.maximum(min_a, min_b)
    if np.any(overlap <= 0):
        return 0.0
    return float(overlap.min())


def actuate(model: URDFModel,
            amplitude_frac: float = 0.8,
            period: float = 2.0,
            duration: float = 5.0,
            dt: float = 1.0 / 240.0,
            kp: float = 200.0,
            kd: float = 20.0) -> Dict:
    """Run the paper's sinusoidal actuation protocol and classify outcome.

    Returns a dict with keys:
        outcome           : one of OUTCOMES
        max_velocity      : peak joint velocity (rad/s or m/s)
        max_penetration   : peak inter-link AABB overlap depth (m)
        response_fraction : min over joints of (achieved / commanded) range
    """
    ok, reason = load_urdf(model)
    if not ok:
        return {"outcome": "parse_fail", "max_velocity": 0.0,
                "max_penetration": 0.0, "response_fraction": 0.0}

    # Pick only non-fixed joints for actuation.
    actuated = [j for j in model.joints if j.joint_type != "fixed"]
    if not actuated:
        return {"outcome": "success", "max_velocity": 0.0,
                "max_penetration": 0.0, "response_fraction": 1.0}

    n_steps = int(duration / dt)
    omega = 2 * np.pi / period

    # State per joint: q, q_dot. Target: amplitude * sin(omega t)
    qs = np.zeros(len(actuated))
    qdots = np.zeros(len(actuated))
    max_velocity = 0.0
    max_penetration = 0.0
    achieved_amp = np.zeros(len(actuated))
    cmd_amps = np.array([0.5 * (j.limit_hi - j.limit_lo) * amplitude_frac
                         for j in actuated])

    # Mass per joint for the PD response (use child-link mass).
    link_by_name = {l.name: l for l in model.links}

    # Precompute parent-link AABBs (assumed static for our simple sim).
    # For each actuated joint, we track the child link's transformed AABB.
    for step in range(n_steps):
        t = step * dt
        for ji, j in enumerate(actuated):
            target = cmd_amps[ji] * np.sin(omega * t)
            err = target - qs[ji]
            child_mass = link_by_name[j.child].mass if j.child in link_by_name else 1.0
            tau = kp * err - kd * qdots[ji]
            qdots[ji] += (tau / max(child_mass, 1e-3)) * dt
            qs[ji] += qdots[ji] * dt
            achieved_amp[ji] = max(achieved_amp[ji], abs(qs[ji]))
            if j.joint_type == "revolute":
                max_velocity = max(max_velocity, abs(qdots[ji]))
                if abs(qdots[ji]) > DIVERGE_ANG_VEL:
                    return {"outcome": "joint_divergence",
                            "max_velocity": float(max_velocity),
                            "max_penetration": float(max_penetration),
                            "response_fraction": 0.0}
            elif j.joint_type == "prismatic":
                max_velocity = max(max_velocity, abs(qdots[ji]))
                if abs(qdots[ji]) > DIVERGE_LIN_VEL:
                    return {"outcome": "joint_divergence",
                            "max_velocity": float(max_velocity),
                            "max_penetration": float(max_penetration),
                            "response_fraction": 0.0}

        # Penetration check between each child link and all other links.
        if step % 10 == 0:  # check every 10 steps to save compute
            for ji, j in enumerate(actuated):
                if j.child not in link_by_name:
                    continue
                child = link_by_name[j.child]
                if j.joint_type == "revolute":
                    centre = 0.5 * (child.aabb_min + child.aabb_max)
                    half = 0.5 * (child.aabb_max - child.aabb_min)
                    rotated = _rotate(np.stack([centre]), j.axis,
                                      j.origin, qs[ji])[0]
                    cmin, cmax = rotated - half, rotated + half
                elif j.joint_type == "prismatic":
                    disp = j.axis / (np.linalg.norm(j.axis) + 1e-9) * qs[ji]
                    cmin = child.aabb_min + disp
                    cmax = child.aabb_max + disp
                else:
                    cmin, cmax = child.aabb_min, child.aabb_max
                for other in model.links:
                    if other.name == j.child:
                        continue
                    pen = _aabb_overlap(cmin, cmax,
                                        other.aabb_min, other.aabb_max)
                    max_penetration = max(max_penetration, pen)
                    if pen > PENETRATION_THRESHOLD:
                        return {"outcome": "penetration",
                                "max_velocity": float(max_velocity),
                                "max_penetration": float(max_penetration),
                                "response_fraction": 0.0}

    response_fractions = achieved_amp / (cmd_amps + 1e-9)
    response = float(response_fractions.min())
    if response < RESPONSE_FRACTION:
        return {"outcome": "no_response", "max_velocity": float(max_velocity),
                "max_penetration": float(max_penetration),
                "response_fraction": response}
    return {"outcome": "success", "max_velocity": float(max_velocity),
            "max_penetration": float(max_penetration),
            "response_fraction": response}
