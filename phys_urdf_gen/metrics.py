"""
Evaluation metrics used by the experiment scripts.

Each function here corresponds directly to one of the evaluation axes
defined in the paper's "Evaluation Metrics" subsection:

  * `mean_iou`              -- per-class IoU averaged across links (mIoU)
  * `count_accuracy`        -- exact match on the predicted number of parts
  * `joint_type_error`      -- misclassification rate of joint type
  * `joint_axis_error`      -- angular difference in radians (with sign ambiguity)
  * `joint_origin_error`    -- L2 distance in metres

The implementations are kept short and dependency-free so they can be
inspected at a glance.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Segmentation metrics
# ---------------------------------------------------------------------------

def per_class_iou(pred_labels: np.ndarray, gt_labels: np.ndarray,
                  num_classes: int) -> np.ndarray:
    """IoU for each of `num_classes` classes; NaN for classes absent in GT."""
    ious = np.full(num_classes, np.nan)
    for c in range(num_classes):
        pred_c = pred_labels == c
        gt_c = gt_labels == c
        if not gt_c.any():
            continue
        inter = np.logical_and(pred_c, gt_c).sum()
        union = np.logical_or(pred_c, gt_c).sum()
        ious[c] = inter / max(union, 1)
    return ious


def mean_iou(pred_labels: np.ndarray, gt_labels: np.ndarray,
             num_classes: int) -> float:
    ious = per_class_iou(pred_labels, gt_labels, num_classes)
    valid = ious[~np.isnan(ious)]
    return float(valid.mean()) if len(valid) else 0.0


def count_accuracy(pred_counts: Iterable[int],
                   gt_counts: Iterable[int]) -> float:
    pred_counts = np.asarray(list(pred_counts))
    gt_counts = np.asarray(list(gt_counts))
    return float((pred_counts == gt_counts).mean())


# ---------------------------------------------------------------------------
# Joint parameter metrics
# ---------------------------------------------------------------------------

def joint_axis_error(pred_axis: np.ndarray, gt_axis: np.ndarray) -> float:
    """Smaller of arccos(<a,a*>) and arccos(<-a,a*>). Output in radians."""
    pred = pred_axis / (np.linalg.norm(pred_axis) + 1e-9)
    gt = gt_axis / (np.linalg.norm(gt_axis) + 1e-9)
    c = float(np.clip(np.dot(pred, gt), -1.0, 1.0))
    return float(min(np.arccos(c), np.arccos(-c)))


def joint_origin_error(pred_origin: np.ndarray, gt_origin: np.ndarray,
                       gt_axis: np.ndarray | None = None) -> float:
    """L2 distance, or perpendicular distance to GT axis if `gt_axis` given.

    The axis-aware variant is more faithful to the paper's evaluation: the
    origin only has to lie *on* the joint axis, so we measure the
    perpendicular distance from the predicted origin to the GT axis line.
    """
    if gt_axis is None:
        return float(np.linalg.norm(pred_origin - gt_origin))
    gt_axis = gt_axis / (np.linalg.norm(gt_axis) + 1e-9)
    v = pred_origin - gt_origin
    perp = v - np.dot(v, gt_axis) * gt_axis
    return float(np.linalg.norm(perp))


def joint_type_error(pred_types: Sequence[str],
                     gt_types: Sequence[str]) -> float:
    arr_p = np.asarray(list(pred_types))
    arr_g = np.asarray(list(gt_types))
    return float((arr_p != arr_g).mean())
