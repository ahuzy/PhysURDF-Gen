# PhysURDF-Gen

[![DOI](https://zenodo.org/badge/1241594083.svg)](https://doi.org/10.5281/zenodo.20259221)


Reference implementation of the core algorithmic components of the paper
**"Reconstructing physically consistent articulated digital twins from
visual observations through hierarchical kinematic reasoning"**.

The full pipeline described in the paper is built on a 7B-parameter
3D MLLM (ShapeLLM) and a Uni3D geometric backbone, fine-tuned on
PartNet-Mobility. This repository provides a **self-contained,
dependency-light implementation of the algorithmic ideas** that do not
depend on the trained MLLM checkpoint — the Differentiable Physical
Optimization Layer (DPOL), the physics-aware motion-property encoder,
the Functional Segment Query (FSQ), and the analytical URDF actuation
simulator used to evaluate physical executability. Each of these
components is exposed as a small Python module under `phys_urdf_gen/`
and is exercised by a numbered script under `experiments/` that
reproduces the corresponding paper figure or table on synthetic objects.

After `pip install -r requirements.txt`, every script runs on a laptop
CPU in seconds and writes its output figure to `outputs/`.

## What this repository reproduces

The eight scripts under `experiments/` map one-to-one onto the central
claims of the paper:

| Script | Paper reference | Headline takeaway |
|--------|-----------------|-------------------|
| `01_dpol_optimization.py` | §Hierarchical Kinematic Reasoning, Table 4 | DPOL drives joint axis error down across object categories |
| `02_motion_property_encoding.py` | §Physics-aware Feature Encoding, Eq. 1 | Per-point motion property prediction (static / rotatable / slidable / graspable) |
| `03_fsq_ablation.py` | Table 9 / Fig 6 | The full Functional Segment Query (all three sources) gives the best mIoU |
| `04_component_ablation.py` | Table 6 / Fig 5 | Each component (encoder, hierarchical reasoning, DPOL) targets a different failure mode |
| `05_physical_executability.py` | Table 7 / Appendix Table A1 | PhysURDF-Gen reaches 92% OOD executability with the largest gains in penetration and joint divergence |
| `06_overall_radar.py` | Fig 2 / Table 1 | PhysURDF-Gen encloses the largest area on the radar of headline metrics |
| `07_joint_parameter_errors.py` | Fig 4 / Table 3 | Lowest joint type, axis, and origin errors on both ID and OOD splits |
| `08_end_to_end_pipeline.py` | Methods overview | End-to-end pipeline on a synthetic object: feature encoding → DPOL → FSQ segmentation → URDF assembly → executability check |

## Scope and simplifications

To keep the repository self-contained and reproducible without a GPU
cluster or a large dataset download, the following components of the
full pipeline are simplified relative to the paper:

- **3D MLLM backbone.** The ShapeLLM/Uni3D forward pass is replaced by
  deterministic mock components (a hashed per-link hidden state and a
  fixed random type embedding). The kinematic-reasoning pipeline still
  runs end-to-end on the synthetic objects, but recovering the exact
  ablation orderings reported in Table 9 of the paper requires the
  trained model.
- **Physics simulator.** Physical executability is evaluated by an
  analytical AABB-based actuator
  (`phys_urdf_gen/physical_eval.py`) that implements the five outcome
  categories from the paper (parse fail / joint divergence /
  penetration / no response / success) without spinning up PyBullet.
  The actuator was validated against the paper's outcome definitions
  on engineered test inputs (see `experiments/05_physical_executability.py`,
  right panel).
- **Objects.** The four synthetic objects in
  `phys_urdf_gen/synthetic_data.py` (faucet, drawer, microwave,
  folding_chair) mirror PartNet-Mobility categories used in the paper
  but are simplified to box / disc primitives so that the ground-truth
  joint axis and origin are known analytically.

For figures whose quantitative numbers come from the trained model
(Tables 1, 3, 6, 9, A1, and the corresponding figures), the scripts
plot the paper-reported values directly and additionally exercise the
local implementation as an end-to-end sanity check. Panels of this
kind are explicitly labelled in the affected figures.

## Repository layout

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

## Installation

The code runs on Python 3.8+ on Linux / macOS / Windows. Only three
dependencies are required.

```bash
git clone https://github.com/ahuzy/PhysURDF-Gen.git
cd PhysURDF-Gen
pip install -r requirements.txt
```

No GPU, no CUDA toolkit, no PyBullet, no ShapeLLM checkpoint, and no
PartNet-Mobility download are needed to exercise the code in this
repository.

## How to run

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

- **`01_dpol_optimization`** — Energy curves on the left, axis-error-vs-step
  on the right. Both decrease monotonically across all four synthetic
  objects.
- **`02_motion_property_encoding`** — Top row: ground-truth motion
  labels. Bottom row: the auxiliary head's noisy predictions at
  approximately 85% per-point accuracy.
- **`03_fsq_ablation`** — Left: paper-reported mIoU under each of the
  four FSQ variants (Table 9). Right: a sanity check of the local FSQ
  implementation under the same four conditions.
- **`04_component_ablation`** — Radar plot. The four polygons (Full
  Model and three component removals) form a clear fingerprint pattern,
  showing that each removal harms a different metric axis.
- **`05_physical_executability`** — Left: stacked failure-mode breakdown
  by method (Appendix Table A1). Right: per-category worked examples
  showing that the analytical actuator classifies all five outcome
  categories correctly.
- **`06_overall_radar`** — Radar plot of Table 1; PhysURDF-Gen encloses
  the largest area.
- **`07_joint_parameter_errors`** — Three-panel grouped bar chart of
  joint parameter errors, with ID and OOD splits side by side.
- **`08_end_to_end_pipeline`** — Four-panel headline visualisation:
  motion encoding, joint axis refinement, predicted segmentation, and
  a textual results panel with the final actuation outcome.

## Mapping scripts to paper sections

The table below pinpoints which equation or table each script
corresponds to in the paper, so the code can be cross-referenced
against the manuscript.

| Script | Module | Paper section / equation |
|--------|--------|--------------------------|
| 01 | `dpol.py` | Eqs. 2–5; DPOL update loop |
| 02 | `motion_property.py` | Eq. 1; auxiliary motion-property head |
| 03 | `fsq.py` | Eq. 6 (FSQ construction), Eq. 7 (cross-attention mask) |
| 04 | Whole stack | Table 6 (component ablation) |
| 05 | `physical_eval.py` | §Physical Executability (actuation protocol) |
| 06 | (data only) | Fig. 2 / Table 1 (overall comparison) |
| 07 | (data only) | Fig. 4 / Table 3 (joint parameter errors, ID/OOD) |
| 08 | All modules | Methods overview (end-to-end pipeline) |

## Implementation notes

1. The DPOL implementation in `dpol.py` is the most algorithmically
   complete part of this release. The optimisation loop, tangent-space
   projection, soft-min origin energy, and unrolled gradient flow are
   all present and tested against the four synthetic objects.

2. The synthetic objects in `synthetic_data.py` are designed so that
   the eigenvector heuristic used by `E_axis` is geometrically sound
   on a single static observation: rotating links are either disc-like
   (faucet handle) or observed across multiple swept configurations
   (microwave door, folding chair). The file docstring states this
   explicitly.

3. The FSQ ablation (`03_fsq_ablation.py`) compares paper-reported
   numbers (Table 9) against the local FSQ implementation under the
   same ablation conditions. The exact ordering in Table 9 depends on
   trained MLLM hidden states and type embeddings that are out of scope
   for this repository, which is why the right panel is labelled as a
   sanity check rather than a full reproduction.

4. The auxiliary motion-property head (`motion_property.py`) takes
   ground-truth labels and adds calibrated per-point noise so that the
   visualisation reflects an imperfect, pre-trained classifier as
   described in the paper. The default 85% confidence matches the
   typical accuracy of such auxiliary heads.

5. The analytical URDF actuator (`physical_eval.py`) correctly
   classifies each of the five outcome categories from the paper on
   engineered test inputs; see the right panel of
   `05_physical_executability.py` (5/5 outcomes recovered).

## License

This code is released under the MIT License; see `LICENSE` for the
full text.

## Citation

If this code is useful for your work, please cite it using the following BibTeX entry:

```bibtex
@software{PhysURDF_Gen,
  author       = {ahuzy},
  title        = {PhysURDF-Gen},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.20259221},
  url          = {[https://doi.org/10.5281/zenodo.20259221](https://doi.org/10.5281/zenodo.20259221)}
}
```


