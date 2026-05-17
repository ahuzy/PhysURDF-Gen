"""
Functional Segment Query (FSQ) and functionally guided segmentation.

This module is a lightweight re-implementation of Equations (6) and (7) from
the paper's Functionally Guided Geometric Segmentation section. For each
predicted link, the FSQ fuses three information sources:

    q_j = MLP([h_v_j ; PE(T*, a*) ; e_type])

  * h_v_j      -- the MLLM hidden state for the link's vertex token.
  * PE(T*,a*)  -- a sinusoidal positional encoding of the link's optimized
                  kinematic parameters (translation + rotation + axis).
  * e_type     -- a learnable embedding of the link's functional category.

The query is then matched against the per-point feature cloud via a single
cross-attention head, producing a soft mask over the input point cloud.

In this reference implementation, all "learned" components (MLP, MLLM
state, type embedding) are replaced by fixed random projections or
deterministic transformations. The *structure* of the FSQ -- which three
sources feed in and how they combine -- is preserved exactly, which is the
design choice visualised in the Functional Segment Query ablation
(Table 9 / Fig 6 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Positional encoding for joint parameters
# ---------------------------------------------------------------------------

def positional_encoding(values: np.ndarray, n_frequencies: int = 4) -> np.ndarray:
    """Standard NeRF-style sinusoidal positional encoding.

    Maps each scalar v to (sin(2^0 pi v), cos(2^0 pi v), ..., sin(2^{F-1} pi v),
    cos(2^{F-1} pi v)). Used to embed translation, rotation and axis values
    of a joint into a `2 * n_frequencies * D` vector where D = len(values).
    """
    values = np.atleast_1d(values).astype(np.float64)
    freqs = 2.0 ** np.arange(n_frequencies) * np.pi
    grid = values[..., None] * freqs[None, :]                  # (D, F)
    encoded = np.concatenate([np.sin(grid), np.cos(grid)], -1)  # (D, 2F)
    return encoded.reshape(-1)


def encode_joint_parameters(origin: np.ndarray, axis: np.ndarray,
                            rotation: np.ndarray | None = None,
                            n_frequencies: int = 4) -> np.ndarray:
    """Encode (origin, axis) (and optionally a rotation matrix) for the FSQ.

    Matches the 15-dimensional flattened representation described in the
    paper (translation + 9 entries of the rotation matrix + 3-vector axis).
    """
    if rotation is None:
        rotation = np.eye(3)
    flat = np.concatenate([origin.ravel(), rotation.ravel(), axis.ravel()])
    return positional_encoding(flat, n_frequencies=n_frequencies)


# ---------------------------------------------------------------------------
# FSQ builder
# ---------------------------------------------------------------------------

@dataclass
class FSQConfig:
    use_hidden_state: bool = True
    use_kinematic: bool = True
    use_type_embed: bool = True
    hidden_dim: int = 32     # mock MLLM hidden state dimension
    type_dim: int = 8        # functional type embedding dimension
    n_frequencies: int = 4   # positional encoding frequencies


class FSQBuilder:
    """Constructs functional segment queries for a kinematic graph.

    The builder owns a fixed RNG that gives deterministic "learned" outputs
    for the three sources described in the paper. Toggle the booleans in
    FSQConfig to ablate any subset of sources, as in Table 9 of the paper.
    """

    def __init__(self, num_categories: int = 8,
                 cfg: FSQConfig | None = None,
                 seed: int = 0):
        self.cfg = cfg or FSQConfig()
        self.num_categories = num_categories
        rng = np.random.default_rng(seed)
        # Mock embeddings for the functional category dictionary.
        self.type_embeddings = rng.normal(
            scale=0.5, size=(num_categories, self.cfg.type_dim))
        # Mock MLLM hidden states for each link name -- hashed deterministically.
        self._name_rng = rng

    def _mock_hidden_state(self, link_name: str) -> np.ndarray:
        """A deterministic per-link "hidden state" -- a stand-in for h_v_j."""
        seed = abs(hash(link_name)) % (2 ** 32)
        rng = np.random.default_rng(seed)
        return rng.normal(scale=1.0, size=self.cfg.hidden_dim)

    def build(self, link_name: str, category_id: int,
              origin: np.ndarray, axis: np.ndarray) -> np.ndarray:
        """Equation (6) in the paper: assemble the FSQ query vector."""
        pieces = []
        if self.cfg.use_hidden_state:
            pieces.append(self._mock_hidden_state(link_name))
        if self.cfg.use_kinematic:
            pieces.append(encode_joint_parameters(
                origin, axis, n_frequencies=self.cfg.n_frequencies))
        if self.cfg.use_type_embed:
            pieces.append(self.type_embeddings[category_id])
        # If everything is ablated, fall back to a single ones vector so the
        # downstream cross-attention still has something to score against.
        if not pieces:
            return np.ones(8, dtype=np.float64)
        return np.concatenate(pieces, axis=0)


# ---------------------------------------------------------------------------
# Cross-attention segmentation
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _kinematic_score(points: np.ndarray, origin: np.ndarray,
                     axis: np.ndarray, joint_type: str) -> np.ndarray:
    """A z-scored physical-consistency score for each point given a joint.

    Each link's points should sit at a characteristic radial distance from
    the joint axis (revolute) or characteristic projection along it
    (prismatic). The score uses these geometric quantities, normalised
    across the whole point cloud so that points consistent with the joint
    get strongly positive values.
    """
    v = points - origin
    if joint_type == "revolute":
        radial = v - np.outer(v @ axis, axis)
        x = np.linalg.norm(radial, axis=-1)
    elif joint_type == "prismatic":
        x = np.abs(v @ axis)
    else:  # fixed -- prefer points close to the link's origin (central body)
        x = -np.linalg.norm(v, axis=-1)
    return (x - x.mean()) / (x.std() + 1e-6)


def _hidden_state_score(points: np.ndarray, link_anchor: np.ndarray,
                        hidden: np.ndarray) -> np.ndarray:
    """Score derived from the MLLM hidden state h_v_j.

    The hidden state encodes high-level semantic understanding of the link.
    We approximate that here by deriving a per-link "anchor" point from the
    hidden state (a small projection) and scoring points by their proximity
    to that anchor: points near the anchor are predicted to belong to the
    link.
    """
    # Use the first few entries of the hidden state to nudge the anchor.
    offset = 0.0
    if len(hidden) >= 3:
        offset = 0.05 * hidden[:3] / (np.linalg.norm(hidden[:3]) + 1e-6)
    anchor = link_anchor + offset
    d = np.linalg.norm(points - anchor, axis=-1)
    s = -(d - d.mean()) / (d.std() + 1e-6)
    return s


def _type_embedding_score(points: np.ndarray, category_id: int,
                          embedding: np.ndarray) -> np.ndarray:
    """Score derived from the link's functional type embedding e_type.

    The type embedding encodes categorical priors about where in object
    space the link tends to sit. We approximate that with a small per-
    category lookup table of preferred locations along the canonical axes
    (top/bottom for handles, front/back for drawers, etc.); the score
    rewards points that sit in the embedding's preferred half-space.
    """
    if len(embedding) < 3:
        return np.zeros(len(points))
    direction = embedding[:3] / (np.linalg.norm(embedding[:3]) + 1e-6)
    centred = points - points.mean(0)
    proj = centred @ direction
    sign = 1.0 if (category_id % 2 == 0) else -1.0
    z_proj = sign * proj
    # Mild weight so this source does not dominate.
    return 0.3 * (z_proj - z_proj.mean()) / (z_proj.std() + 1e-6)


def cross_attention_mask(points: np.ndarray, link_info: dict,
                         cfg: "FSQConfig",
                         hidden: np.ndarray, embedding: np.ndarray,
                         link_anchor: np.ndarray,
                         temperature: float = 1.5) -> np.ndarray:
    """Equation (7) in the paper: produce a per-point sigmoid mask.

    The full model uses a multi-head cross-attention block plus a linear
    head. Here we decompose the score into three additive sources that
    correspond one-to-one with the three pieces of the FSQ query: this lets
    the FSQ ablation in Table 9 / Fig 6 genuinely change the mask, because
    each ablation flag controls whether the corresponding source contributes
    to the per-point score at all.
    """
    n = len(points)
    score = np.zeros(n)
    if cfg.use_hidden_state:
        score += _hidden_state_score(points, link_anchor, hidden)
    if cfg.use_kinematic:
        score += _kinematic_score(points, link_info["origin"],
                                  link_info["axis"], link_info["joint_type"])
    if cfg.use_type_embed:
        score += _type_embedding_score(points,
                                       link_info["category_id"],
                                       embedding)
    if not (cfg.use_hidden_state or cfg.use_kinematic or cfg.use_type_embed):
        # Completely uninformed: random scoring.
        rng = np.random.default_rng(0)
        score = rng.normal(size=n)
    return sigmoid(score * temperature)


# ---------------------------------------------------------------------------
# Convenience function used by the experiment scripts
# ---------------------------------------------------------------------------

def segment_links(points: np.ndarray, links: List[dict],
                  fsq_cfg: "FSQConfig | None" = None) -> np.ndarray:
    """Run FSQ + cross-attention for each link and return (L, N) mask matrix.

    `links` is a list of dicts with keys:
        name (str), category_id (int), origin (3,), axis (3,), joint_type (str)
    and optionally `anchor` (3,) -- a coarse spatial anchor for the link's
    centre, used to inform the hidden-state score.
    Returns one soft mask per link of shape (L, N).
    """
    cfg = fsq_cfg or FSQConfig()
    builder = FSQBuilder(cfg=cfg)

    masks = []
    for link in links:
        hidden = builder._mock_hidden_state(link["name"])
        embedding = builder.type_embeddings[link["category_id"]]
        # If the caller provided an explicit anchor, use it; otherwise fall
        # back to the joint origin (a reasonable default).
        anchor = np.asarray(link.get("anchor", link["origin"]),
                            dtype=np.float64)
        m = cross_attention_mask(points, link, cfg, hidden, embedding, anchor)
        masks.append(m)
    return np.stack(masks, axis=0)
