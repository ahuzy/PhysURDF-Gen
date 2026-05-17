"""
Differentiable Physical Optimization Layer (DPOL).

This module is a lightweight, NumPy/PyTorch re-implementation of the DPOL
described in the Methods section of the paper. Given an initial estimate of a
joint axis and origin (e.g., produced by a symbolic graph predictor) and the
two point subsets attached to the parent and child links, DPOL refines the
continuous parameters by minimizing a physically-motivated energy function:

    E = lambda_axis * E_axis + lambda_origin * E_origin + lambda_reg * E_reg

Where:
  * E_axis aligns the joint axis with the normal of the dominant rotational
    plane (revolute) or the principal translational direction (prismatic) of
    the child point set.
  * E_origin pulls the joint origin toward the contact region between the
    parent and child point sets via a soft-minimum over pairwise distances.
  * E_reg anchors the solution to the initial estimate, preventing drift on
    under-constrained sub-problems.

The axis is constrained to the unit sphere throughout optimization, exactly as
described in the paper (tangent-space projection + re-normalization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Hyperparameters (defaults match the paper's "Implementation Details")
# ---------------------------------------------------------------------------

@dataclass
class DPOLConfig:
    K: int = 20                  # number of gradient-descent steps
    lr: float = 1e-2             # step size
    beta: float = 10.0           # soft-min sharpness
    lambda_axis: float = 1.0
    lambda_origin: float = 0.5
    lambda_reg: float = 0.1


# ---------------------------------------------------------------------------
# Energy terms
# ---------------------------------------------------------------------------

def _principal_directions(pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (smallest_eigvec, largest_eigvec) of the covariance of `pts`.

    The smallest eigenvector approximates the normal of the dominant
    rotational plane (used for revolute joints); the largest eigenvector
    approximates the principal direction of translational scatter (used for
    prismatic joints).
    """
    centred = pts - pts.mean(dim=0, keepdim=True)
    # cov is symmetric -> torch.linalg.eigh has stable gradients.
    cov = centred.T @ centred / max(len(pts) - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    # eigvals are in ascending order; columns of eigvecs are the corresponding vectors.
    return eigvecs[:, 0], eigvecs[:, -1]


def axis_energy(axis: torch.Tensor, child_pts: torch.Tensor,
                joint_type: str) -> torch.Tensor:
    """Equation (3) of the paper. axis is a unit 3-vector."""
    n_small, d_large = _principal_directions(child_pts)
    if joint_type == "revolute":
        target = n_small
    elif joint_type == "prismatic":
        target = d_large
    else:
        raise ValueError(f"Unsupported joint type: {joint_type}")
    cos_sq = (axis @ target) ** 2
    return 1.0 - cos_sq


def origin_energy(origin: torch.Tensor, parent_pts: torch.Tensor,
                  child_pts: torch.Tensor, beta: float) -> torch.Tensor:
    """Equation (4): soft-min of squared distances to all candidate contact points."""
    all_pts = torch.cat([parent_pts, child_pts], dim=0)
    sq_dists = ((all_pts - origin[None, :]) ** 2).sum(dim=-1)
    # -1/beta * logsumexp(-beta * d^2) is a smooth approximation to min(d^2).
    return -(1.0 / beta) * torch.logsumexp(-beta * sq_dists, dim=0)


def reg_energy(axis: torch.Tensor, origin: torch.Tensor,
               axis0: torch.Tensor, origin0: torch.Tensor) -> torch.Tensor:
    """Equation (5): anchor to initial symbolic-graph estimate."""
    return ((axis - axis0) ** 2).sum() + ((origin - origin0) ** 2).sum()


def total_energy(axis: torch.Tensor, origin: torch.Tensor,
                 parent_pts: torch.Tensor, child_pts: torch.Tensor,
                 axis0: torch.Tensor, origin0: torch.Tensor,
                 joint_type: str, cfg: DPOLConfig) -> torch.Tensor:
    e_axis = axis_energy(axis, child_pts, joint_type)
    e_origin = origin_energy(origin, parent_pts, child_pts, cfg.beta)
    e_reg = reg_energy(axis, origin, axis0, origin0)
    return (cfg.lambda_axis * e_axis
            + cfg.lambda_origin * e_origin
            + cfg.lambda_reg * e_reg)


# ---------------------------------------------------------------------------
# Optimization loop
# ---------------------------------------------------------------------------

def _project_to_tangent(grad: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Remove the radial component of the gradient so axis stays on S^2."""
    return grad - (grad @ axis) * axis


def optimize_joint(
    init_axis: np.ndarray,
    init_origin: np.ndarray,
    parent_pts: np.ndarray,
    child_pts: np.ndarray,
    joint_type: str,
    cfg: DPOLConfig | None = None,
    return_trajectory: bool = False,
):
    """Run DPOL on a single joint and return the refined parameters.

    Parameters
    ----------
    init_axis, init_origin : initial estimates from the symbolic graph.
    parent_pts, child_pts  : point subsets attached to the two links.
    joint_type             : "revolute" or "prismatic".
    return_trajectory      : if True, also return per-step (axis, origin, energy).

    Returns
    -------
    refined_axis, refined_origin [, history]
    """
    cfg = cfg or DPOLConfig()
    axis = torch.tensor(init_axis, dtype=torch.float32, requires_grad=True)
    origin = torch.tensor(init_origin, dtype=torch.float32, requires_grad=True)
    axis0 = torch.tensor(init_axis, dtype=torch.float32)
    origin0 = torch.tensor(init_origin, dtype=torch.float32)
    parent_t = torch.tensor(parent_pts, dtype=torch.float32)
    child_t = torch.tensor(child_pts, dtype=torch.float32)

    # Ensure the initial axis is on the unit sphere.
    with torch.no_grad():
        axis.div_(axis.norm() + 1e-9)

    history = []
    for _ in range(cfg.K):
        if axis.grad is not None:
            axis.grad.zero_()
        if origin.grad is not None:
            origin.grad.zero_()

        E = total_energy(axis, origin, parent_t, child_t,
                         axis0, origin0, joint_type, cfg)
        E.backward()

        with torch.no_grad():
            # Tangent-space projection keeps the axis on S^2.
            axis_grad = _project_to_tangent(axis.grad, axis)
            axis.sub_(cfg.lr * axis_grad)
            axis.div_(axis.norm() + 1e-9)
            origin.sub_(cfg.lr * origin.grad)

        if return_trajectory:
            history.append((
                axis.detach().cpu().numpy().copy(),
                origin.detach().cpu().numpy().copy(),
                float(E.detach().cpu().numpy()),
            ))

    refined_axis = axis.detach().cpu().numpy()
    refined_origin = origin.detach().cpu().numpy()
    if return_trajectory:
        return refined_axis, refined_origin, history
    return refined_axis, refined_origin
