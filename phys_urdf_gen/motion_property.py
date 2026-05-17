"""
Physics-aware feature encoding (motion property classifier).

This module is a compact stand-in for the per-point motion property head
described in the paper's Physics-aware Feature Encoding section. In the full
model, a learned auxiliary network predicts logits over four motion
categories (static, rotatable, slidable, graspable) for each input point;
those logits are concatenated with geometric features and fed downstream.

In the paper this auxiliary network is *pre-trained* against ground-truth
affordance labels and then frozen. Re-running that pre-training on
PartNet-Mobility is out of scope for this self-contained release, so this
file simulates the output of an already-trained head by combining (a) the
ground-truth motion category of each point with (b) controlled noise that
mimics a realistic per-point classification confusion. The noise level is
configurable so that the experiment scripts can sweep classifier quality.

The class `MotionPropertyHead` and the helper `fuse_features` reproduce the
interface used in Equation (1) of the paper: logits over four categories per
point, embedded by an MLP and concatenated with geometric features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

# Canonical motion category names (must match the synthetic_data labels).
MOTION_CATEGORIES: List[str] = ["static", "rotatable", "slidable", "graspable"]
NUM_MOTION_CATEGORIES: int = len(MOTION_CATEGORIES)


@dataclass
class MotionPropertyOutput:
    """Mirrors the layout the paper uses downstream: logits + argmax labels."""
    logits: np.ndarray   # (N, C)
    labels: np.ndarray   # (N,) argmax over logits


class MotionPropertyHead:
    """A simulated motion-property head used by the experiment scripts.

    Given ground-truth labels (which a pre-trained network would have learned
    to predict), this class produces logits with controlled per-point noise
    so the visualizations reflect what a deployed, imperfect classifier looks
    like rather than a perfect oracle.

    Parameters
    ----------
    confidence : float in (0, 1]
        Probability that the argmax of the logits matches the GT label. The
        default 0.85 reflects a well-trained but imperfect pre-trained head.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(self, confidence: float = 0.85, seed: int = 0):
        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        self.confidence = confidence
        self.rng = np.random.default_rng(seed)

    def __call__(self, points: np.ndarray,
                 gt_labels: np.ndarray | None = None) -> MotionPropertyOutput:
        return self.predict(points, gt_labels)

    def predict(self, points: np.ndarray,
                gt_labels: np.ndarray | None = None) -> MotionPropertyOutput:
        """Predict logits over the four motion categories for every point.

        If `gt_labels` is provided, the head's prediction is correct with
        probability `self.confidence`; otherwise points get a flat-uniform
        logit vector (no informative prior).
        """
        N = len(points)
        if gt_labels is None:
            logits = np.zeros((N, NUM_MOTION_CATEGORIES))
            return MotionPropertyOutput(logits=logits,
                                        labels=np.zeros(N, dtype=np.int64))

        # For each point, the correct class gets a high logit and the others
        # share a small "leak" controlled by `confidence`. This corresponds
        # to softmax outputs around (confidence, (1-confidence)/3 each).
        leak = (1.0 - self.confidence) / (NUM_MOTION_CATEGORIES - 1)
        prob_matrix = np.full((NUM_MOTION_CATEGORIES, NUM_MOTION_CATEGORIES),
                              leak)
        np.fill_diagonal(prob_matrix, self.confidence)

        # Sample a noisy "predicted" class for each point.
        u = self.rng.random(N)
        sampled = np.zeros(N, dtype=np.int64)
        for c in range(NUM_MOTION_CATEGORIES):
            mask = gt_labels == c
            if mask.sum() == 0:
                continue
            cum = np.cumsum(prob_matrix[c])
            sampled[mask] = np.searchsorted(cum, u[mask])

        # Convert sampled class into smooth logits by adding small Gaussian
        # noise around a one-hot vector. This is what a softmax-trained
        # classifier produces in practice.
        base = np.eye(NUM_MOTION_CATEGORIES)[sampled] * 4.0
        noise = self.rng.normal(0.0, 0.3, size=base.shape)
        logits = base + noise
        labels = np.argmax(logits, axis=-1)
        return MotionPropertyOutput(logits=logits, labels=labels)


def fuse_features(geo_features: np.ndarray, motion_logits: np.ndarray,
                  embed_dim: int = 8) -> np.ndarray:
    """Equation (1) in the paper: concatenate geometric and motion features.

    `geo_features` (N, d_g) is whatever the geometric backbone produces; in
    this reference implementation we use the raw point coordinates and a few
    simple statistics so the visualization makes sense. `motion_logits` (N, C)
    are the outputs of MotionPropertyHead. An MLP would normally embed the
    motion logits into a `d_e`-dimensional space; here we use a fixed random
    projection so the "embedding" is deterministic and inspectable.
    """
    N, C = motion_logits.shape
    rng = np.random.default_rng(0)
    W = rng.normal(size=(C, embed_dim)) / np.sqrt(C)
    motion_embed = motion_logits @ W
    return np.concatenate([geo_features, motion_embed], axis=-1)
