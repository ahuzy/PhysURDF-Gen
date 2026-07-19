# PhysURDF-Gen

[![DOI](https://zenodo.org/badge/1241594083.svg)](https://doi.org/10.5281/zenodo.20259221)

Reference implementation of the core algorithmic components of the paper
**"Reconstructing physically consistent articulated digital twins from
visual observations through hierarchical kinematic reasoning."**

## Description

The full pipeline described in the paper is built on a 7B-parameter 3D
multimodal large language model (ShapeLLM) and a Uni3D geometric
backbone, fine-tuned on PartNet-Mobility. This repository provides a
**self-contained, dependency-light implementation of the algorithmic
ideas** that do not depend on the trained MLLM checkpoint — the
Differentiable Physical Optimization Layer (DPOL), the physics-aware
motion-property encoder, the Functional Segment Query (FSQ), and the
analytical URDF actuation simulator used to evaluate physical
executability. Each of these components is exposed as a small Python
module under `phys_urdf_gen/` and is exercised by a numbered script
under `experiments/` that reproduces the corresponding paper figure or
table on synthetic objects.

After `pip install -r requirements.txt`, every script runs on a laptop
CPU in seconds and writes its output figure to `outputs/`. No GPU,
CUDA toolkit, PyBullet, ShapeLLM checkpoint, or PartNet-Mobility
download is required.

## Dataset Information

This repository is **code-centric and ships its own synthetic data**;
no external dataset download is needed to run it.

- **Bundled synthetic objects.** `phys_urdf_gen/synthetic_data.py`
  generates four synthetic articulated objects — `faucet`, `drawer`,
  `microwave`, and `folding_chair` — directly in code. They mirror
  PartNet-Mobility categories used in the paper but are reduced to
  box/disc primitives so that the ground-truth joint axis and origin
  are known analytically. This lets every experiment verify the
  algorithm against an exact reference without any data download.
- **External dataset used in the paper.** The full study trains and
  evaluates on the **PartNet-Mobility** dataset (SAPIEN), publicly
  available at <https://sapien.ucsd.edu/browse> under its original
  academic license. It is **not** required to exercise the code in this
  repository; it is listed here only for completeness and to support
  reproduction of the trained-model results reported in the manuscript.

## Code Information

The repository is organized as a small core library (`phys_urdf_gen/`)
plus eight numbered, standalone experiment scripts (`experiments/`).
Each script saves a PNG to `outputs/` and prints a short numerical
summary to stdout.

The table below maps each script to its core module and to the exact
equation / figure / table it corresponds to in the manuscript, so the
code can be cross-referenced against the paper.

| Script | Core module | Paper reference | What it demonstrates |
|--------|-------------|-----------------|----------------------|
| `01_dpol_optimization.py` | `dpol.py` | Eqs. 2–6; Table 5 | DPOL drives joint axis/origin error down (energy curves + axis-error-vs-step) |
| `02_motion_property_encoding.py` | `motion_property.py` | Eq. 1 | Per-point motion-property prediction (static / rotatable / slidable / graspable) |
| `03_fsq_ablation.py` | `fsq.py` | Eqs. 7–8; Table 9 / Fig. 6 | The full three-source Functional Segment Query gives the best mIoU |
| `04_component_ablation.py` | whole stack | Table 7 / Fig. 5 | Each component (encoder, hierarchical reasoning, DPOL) targets a different failure mode |
| `05_physical_executability.py` | `physical_eval.py` | Table 6 / Appendix Table 12 | 92% OOD executability, with the largest gains in penetration and joint divergence |
| `06_overall_radar.py` | (data only) | Fig. 2 / Table 2 | PhysURDF-Gen encloses the largest area on the radar of headline metrics |
| `07_joint_parameter_errors.py` | (data only) | Fig. 4 / Table 4 | Lowest joint type, axis, and origin errors on both ID and OOD splits |
| `08_end_to_end_pipeline.py` | all modules | Methods overview | End-to-end pipeline on a synthetic object: feature encoding → DPOL → FSQ segmentation → URDF assembly → executability check |

Repository layout:

```
PhysURDF-Gen/
├── README.md
├── LICENSE
├── requirements.txt
├── phys_urdf_gen/                    # Core library
│   ├── __init__.py
│   ├── synthetic_data.py             # Synthetic articulated objects
│   ├── motion_property.py            # Physics-aware encoding head
│   ├── dpol.py                       # Differentiable Physical Optimization Layer
│   ├── fsq.py                        # Functional Segment Query + cross-attention
│   ├── physical_eval.py              # Analytical URDF actuation simulator
│   ├── metrics.py                    # mIoU, axis / origin / type error
│   └── plotting.py                   # Shared matplotlib style
├── experiments/                      # Eight numbered experiment scripts
│   ├── 01_dpol_optimization.py
│   ├── 02_motion_property_encoding.py
│   ├── 03_fsq_ablation.py
│   ├── 04_component_ablation.py
│   ├── 05_physical_executability.py
│   ├── 06_overall_radar.py
│   ├── 07_joint_parameter_errors.py
│   └── 08_end_to_end_pipeline.py
└── outputs/                          # Figures produced by the scripts
```

## Requirements

- **Python 3.8+**, on Linux / macOS / Windows.
- Three packages, pinned in `requirements.txt`:
  **NumPy** (`>=1.22`), **PyTorch** (`>=1.12`), and **Matplotlib**
  (`>=3.5`).

PyTorch is used on the CPU only — no GPU, CUDA toolkit, PyBullet,
ShapeLLM checkpoint, or PartNet-Mobility download is needed.

## Installation

```bash
git clone https://github.com/ahuzy/PhysURDF-Gen.git
cd PhysURDF-Gen
pip install -r requirements.txt
```

## Usage Instructions

Each script is a standalone Python file that saves its figure to
`outputs/`. From the repository root:

```bash
python experiments/01_dpol_optimization.py
python experiments/02_motion_property_encoding.py
python experiments/03_fsq_ablation.py
python experiments/04_component_ablation.py
python experiments/05_physical_executability.py
python experiments/06_overall_radar.py
python experiments/07_joint_parameter_errors.py
python experiments/08_end_to_end_pipeline.py
```

Or run all eight in one go:

```bash
for f in experiments/*.py; do python "$f"; done
```

Every script prints a short numerical summary to stdout and writes a
PNG to `outputs/`. On a 2020-era laptop CPU, each script finishes in
1–10 seconds.

### Reading the figures

- **`01_dpol_optimization`** — Energy curves on the left,
  axis-error-vs-step on the right. Both decrease monotonically across
  all four synthetic objects.
- **`02_motion_property_encoding`** — Top row: ground-truth motion
  labels. Bottom row: the auxiliary head's noisy predictions at
  approximately 85% per-point accuracy.
- **`03_fsq_ablation`** — Left: paper-reported mIoU under each of the
  four FSQ variants (Table 9). Right: a sanity check of the local FSQ
  implementation under the same four conditions.
- **`04_component_ablation`** — Radar plot. The four polygons (Full
  Model and three component removals) form a clear fingerprint pattern,
  showing that each removal harms a different metric axis (Table 7).
- **`05_physical_executability`** — Left: stacked failure-mode
  breakdown by method (Appendix Table 12). Right: per-category worked
  examples showing that the analytical actuator classifies all five
  outcome categories correctly.
- **`06_overall_radar`** — Radar plot of the headline metrics
  (Table 2 / Fig. 2); PhysURDF-Gen encloses the largest area.
- **`07_joint_parameter_errors`** — Three-panel grouped bar chart of
  joint parameter errors (Table 4 / Fig. 4), with ID and OOD splits
  side by side.
- **`08_end_to_end_pipeline`** — Four-panel headline visualisation:
  motion encoding, joint axis refinement, predicted segmentation, and a
  textual results panel with the final actuation outcome.

## Methodology

The repository implements the four algorithmic stages of the paper and
exercises them on the bundled synthetic objects:

1. **Physics-aware motion-property encoding** (`motion_property.py`,
   Eq. 1). An auxiliary head predicts a per-point motion-property logit
   (static / rotatable / slidable / graspable), which is fused with the
   geometric features.
2. **Differentiable Physical Optimization Layer** (`dpol.py`,
   Eqs. 2–6). Joint origin and axis are refined by minimizing a
   mechanical energy (axis alignment, origin placement,
   regularization). The implementation includes the unrolled
   optimization loop, tangent-space projection of the axis gradient,
   the soft-min origin energy, and gradient flow through the unrolled
   trajectory.
3. **Functional Segment Query and kinematic-aware cross-attention**
   (`fsq.py`, Eqs. 7–8). A per-link query is built from the link hidden
   state, the optimized kinematic parameters, and a type embedding, and
   attends to the point features to produce a segmentation mask.
4. **Analytical physical-executability evaluation**
   (`physical_eval.py`). An AABB-based analytical actuator implements
   the five outcome categories from the paper (parse fail / joint
   divergence / penetration / no response / success) without PyBullet,
   and is validated against the paper's outcome definitions on
   engineered test inputs.

### Scope and simplifications

To keep the repository self-contained and reproducible without a GPU
cluster or a large dataset download, the following components are
simplified relative to the paper:

- **3D MLLM backbone.** The ShapeLLM/Uni3D forward pass is replaced by
  deterministic mock components (a hashed per-link hidden state and a
  fixed random type embedding). The kinematic-reasoning pipeline still
  runs end-to-end on the synthetic objects, but recovering the exact
  ablation orderings reported in Table 9 requires the trained model.
- **Physics simulator.** Physical executability is evaluated by the
  analytical AABB-based actuator in `phys_urdf_gen/physical_eval.py`
  rather than by PyBullet.
- **Objects.** The four synthetic objects in
  `phys_urdf_gen/synthetic_data.py` are simplified to box / disc
  primitives so that the ground-truth joint axis and origin are known
  analytically.

For figures whose quantitative numbers come from the trained model —
the overall comparison (Table 2), segmentation (Table 3), joint
parameter errors (Table 4), executability (Table 6), the FSQ ablation
(Table 9), and the failure-mode breakdown (Appendix Table 12) — the
scripts plot the paper-reported values directly and additionally
exercise the local implementation as an end-to-end sanity check. Panels
of this kind are explicitly labelled in the affected figures.

### Implementation notes

1. The DPOL implementation in `dpol.py` is the most algorithmically
   complete part of this release. The optimisation loop, tangent-space
   projection, soft-min origin energy, and unrolled gradient flow are
   all present and tested against the four synthetic objects.
2. The synthetic objects in `synthetic_data.py` are designed so that
   the eigenvector heuristic used by `E_axis` is geometrically sound on
   a single static observation: rotating links are either disc-like
   (faucet handle) or observed across multiple swept configurations
   (microwave door, folding chair).
3. The FSQ ablation (`03_fsq_ablation.py`) compares paper-reported
   numbers (Table 9) against the local FSQ implementation under the same
   ablation conditions. The exact ordering in Table 9 depends on trained
   MLLM hidden states and type embeddings that are out of scope for this
   repository, which is why the right panel is labelled as a sanity
   check rather than a full reproduction.
4. The auxiliary motion-property head (`motion_property.py`) takes
   ground-truth labels and adds calibrated per-point noise so that the
   visualisation reflects an imperfect, pre-trained classifier as
   described in the paper. The default 85% confidence matches the
   typical accuracy of such auxiliary heads.
5. The analytical URDF actuator (`physical_eval.py`) correctly
   classifies each of the five outcome categories from the paper on
   engineered test inputs; see the right panel of
   `05_physical_executability.py` (5/5 outcomes recovered).

## Citations

If you use this code, please cite both the paper and the software
archive.

**Paper:**

```bibtex
@article{wu2026physurdfgen,
  author  = {Wu, Kunheng},
  title   = {Reconstructing physically consistent articulated digital twins
             from visual observations through hierarchical kinematic reasoning},
  journal = {PeerJ Computer Science},
  year    = {2026},
  note    = {In press; DOI assigned upon publication}
}
```

**Software archive (Zenodo):**

```bibtex
@software{wu2026physurdfgen_code,
  author    = {Wu, Kunheng},
  title     = {PhysURDF-Gen: Reference implementation of physically
               consistent articulated digital twin reconstruction},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.3},
  doi       = {10.5281/zenodo.20259221},
  url       = {https://doi.org/10.5281/zenodo.20259221}
}
```

**Dataset used in the paper:** PartNet-Mobility (SAPIEN),
<https://sapien.ucsd.edu/browse>, used under its original academic
license.

## License and Contribution Guidelines

This code is released under the **MIT License**; see `LICENSE` for the
full text.

Contributions are welcome. Please open an issue to discuss a proposed
change before submitting a pull request, and keep additions consistent
with the existing module layout and coding style described above.
