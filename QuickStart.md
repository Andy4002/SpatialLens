# SpatialLens — Quick Start Guide

## Introduction

**SpatialLens** is a geometry-driven spatial understanding pipeline that turns raw indoor point cloud scans into semantically labeled 3D scenes. Built with Python, Open3D, and NumPy, it reads `.ply` room captures, removes noise, extracts architectural surfaces, and applies clustering with rule-based reasoning to assign each point to one of six classes:

- `floor`
- `ceiling`
- `wall`
- `furniture`
- `unknown`
- `noise`

The pipeline follows a **structure-first, objects-second** strategy: it identifies the room's architectural canvas first, then reasons about the geometry left over inside it. This keeps object clustering stable and makes every decision auditable.

## Documentation map

| Document | Purpose | Best for |
|---|---|---|
| `QuickStart.md` | Installation, setup, and execution | First-time users and day-to-day use |
| `README.md` | Project overview, features, and results | Resume/portfolio viewers and new contributors |
| `EXTRA/Architecture.md` | Data flow, pipeline stages, design rationale | Understanding how the pipeline works |
| `EXTRA/Reference.md` | Parameters, semantic taxonomy, rules, color map | Tuning and debugging |
| `EXTRA/Examples.md` | Minimal standalone snippets for loading, preprocessing, clustering | Learning the building blocks |

### Quick navigation

- **"How do I run this?"** → this document
- **"How does the spatial reasoning work?"** → `EXTRA/Architecture.md`
- **"What does this threshold/label/color mean?"** → `EXTRA/Reference.md`

## Core capabilities

- **Scene ingestion** — loads `.ply` indoor point cloud captures
- **Statistical denoising** — removes isolated sensor noise
- **Voxel downsampling** — reduces density while preserving geometry
- **Normal estimation** — adds surface orientation context
- **Plane extraction** — iterative RANSAC detects dominant structural surfaces
- **Residual clustering** — DBSCAN groups non-structural points into object candidates
- **Rule-based labeling** — geometric evidence decides `furniture` vs. `unknown`
- **Semantic export** — color-coded point clouds plus a CSV decision log
- **Multi-scene validation** — runs the pipeline across all configured scans

## Technology stack

- Python 3.8–3.12
- `open3d==0.19.0` — 3D data processing and visualization
- `numpy==2.4.4` — numerical computation
- `matplotlib==3.10.8` — plotting for top-down maps
- `tkinter` — GUI for the interactive explorer (standard library)

## Project structure

```text
SpatialLens/
├── data/                          # Input .ply room scans
├── outputs/                       # Semantic segmentation results
├── outputs_debug/                 # Intermediate diagnostic artifacts
├── screenshots/                   # Result visualizations
├── src/
│   ├── main.py                    # CLI entry point for the full pipeline
│   ├── config.py                  # Centralized configuration and hyperparameters
│   ├── preprocess.py              # Loading, denoising, downsampling, normals
│   ├── features.py                # Geometric feature computation
│   ├── planes.py                  # Architectural plane extraction
│   ├── segment.py                 # Residual point clustering
│   ├── label_rules.py             # Semantic decision logic
│   ├── visualize.py               # Semantic coloring and export
│   ├── explorer.py                # Interactive GUI for raw/DBSCAN views
│   └── diagnose.py                # Per-stage diagnostic run
├── EXTRA/                         # Documentation and companion tools
│   ├── Architecture.md
│   ├── Reference.md
│   ├── Examples.md
│   ├── interactive_viewer.py
│   └── generate_top_down_map.py
├── requirements.txt
└── README.md
```

## System requirements

### Required

- Python 3.8–3.12 (Open3D 0.19.0 does not support newer interpreters)
- `pip`
- Terminal access

### Recommended

- A virtual environment to isolate dependencies
- A GUI-capable machine for Open3D visualization (headless mode also works)

## Input data

Two sample scans are bundled:

- `data/SampleRoomScan.ply` — default input, configured in `src/config.py`
- `data/SampleRoomScan2.ply` — used by `--validate-all`

Source credits for the sample assets:

1. https://sketchfab.com/3d-models/roomscan-lidar-ply-sample-ff44fcea495a4a9d9e5e6bf76ef89464
2. https://sketchfab.com/3d-models/room-scan-3d-point-cloud-a40070a716054773bc39adbe4811e186

You can process your own `.ply` room scans with the `--scene` flag without editing configuration.

## Installation

```bash
pip install -r requirements.txt
```

Pinned dependencies: `open3d==0.19.0`, `numpy==2.4.4`, `matplotlib==3.10.8`.

### Linux

```bash
cd "/path/to/SpatialLens"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Optional: Open3D display fix for Wayland sessions
export XDG_SESSION_TYPE=x11
```

### macOS

```bash
cd "/path/to/SpatialLens"
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Windows

```powershell
cd "C:\path\to\SpatialLens"
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
# Or from Command Prompt: venv\Scripts\activate.bat
pip install -r requirements.txt
```

## Running the pipeline

All commands below assume the project root as the working directory.

### Headless semantic segmentation (recommended)

```bash
python src/main.py --no-visualize
```

This performs the complete pipeline:

1. Load the configured `.ply` scene
2. Denoise → downsample → estimate normals
3. Extract architectural planes (floor, ceiling, walls)
4. Cluster residual points into object candidates
5. Apply semantic labeling rules
6. Export results to `outputs/<scene_name>/`

### Other run modes

```bash
# Run and open the final semantic cloud in an Open3D window
python src/main.py

# Process a specific scan
python src/main.py --scene data/SampleRoomScan2.ply --no-visualize

# Process several scans in one invocation
python src/main.py --scene data/SampleRoomScan.ply --scene data/SampleRoomScan2.ply --no-visualize

# Validate all configured scenes and print a comparison summary
python src/main.py --validate-all --no-visualize
```

### Interactive GUI explorer

```bash
python src/explorer.py
```

A Tkinter menu for inspecting raw point clouds, preprocessing effects, and basic DBSCAN clustering side by side.

### Detailed diagnostics

```bash
python src/diagnose.py
```

Prints per-stage geometry statistics, plane and cluster tables, and tuning hints. Intermediate clouds are written to `outputs_debug/`.

### Companion tools

```bash
# Top-down 2D projection of clustered objects (PNG)
python EXTRA/generate_top_down_map.py --scene data/SampleRoomScan.ply --no-show

# Interactive 3D viewer with manual label painting
python EXTRA/interactive_viewer.py --input outputs/SampleRoomScan/semantic_labeled.ply
```

## Evaluation

Quantitative results compare saved predictions with labels painted on the **saved preprocessed**
cloud, so point ordering must match `outputs/<scene>/preprocessed.ply`. Work from the repo root
with the venv active:

```bash
# 1. Preprocess every scene (writes outputs/<scene>/preprocessed.ply)
python src/main.py --scene data/SampleRoomScan.ply --no-visualize
python src/main.py --scene data/SampleRoomScan2.ply --no-visualize

# 2. Create a small deterministic canvas for manual painting
python src/annotate_labels.py --scene SampleRoomScan --make-canvas --canvas-voxel 0.12

# 3. Paint labels in the GUI (CTRL + left-click; save often)
python EXTRA/interactive_viewer.py --input annotations/SampleRoomScan_canvas.ply \
    --labels-out annotations/SampleRoomScan_paint.json

# 4. Propagate canvas labels to the full cloud and write QA
python src/annotate_labels.py --scene SampleRoomScan --propagate --holdout 0.2

# 5. Evaluate every annotated scene against SpatialLens and the baselines
python src/evaluate.py --all --systems spatiallens floor_only whole_dbscan --out results
```

The painting step requires a GUI-capable desktop/display (no video capture is involved);
on a headless machine, export the canvas headlessly and paint with CloudCompare or MeshLab
using the same JSON schema. Scenes with no `annotations/<scene>_labels.npy` are skipped with a
warning instead of failing the run, so partial annotation work is safe. `--write-readme` replaces
only the section between the `EVAL_RESULTS_START` / `EVAL_RESULTS_END` markers in `README.md`;
`--dry-run` prints that replacement (and the planned work) without writing any files:

```bash
python src/evaluate.py --all --write-readme
python src/evaluate.py --all --dry-run
```

See `EVAL.md` for the frozen protocol, ignore policy and held-out-scene rules.

## Output artifacts

| File | Description |
|---|---|
| `preprocessed.ply` | Denoised, downsampled, normal-oriented cloud |
| `planes_only.ply` | Extracted architectural planes with semantic colors |
| `residual_clustered.ply` | Residual points clustered and colored by DBSCAN |
| `semantic_labeled.ply` | Final full-scene semantic segmentation |
| `cluster_decisions.csv` | Per-cluster reasoning log with features and assigned label |

## Pipeline in eleven steps

1. **Perceive** — load the raw 3D capture
2. **Clean** — remove sensor noise with statistical filtering
3. **Compress** — voxel-downsample for efficiency
4. **Orient** — estimate normals for surface direction awareness
5. **Structure** — extract dominant planes with RANSAC
6. **Classify structure** — label planes as floor, ceiling, wall, or unknown
7. **Isolate objects** — residual points become object candidates
8. **Cluster** — DBSCAN groups residuals into candidate objects
9. **Reason** — geometric rules evaluate each cluster
10. **Label** — assign furniture, unknown, or noise
11. **Export** — write the semantic cloud and decision trail

## Configuration

All tunable parameters are centralized in `src/config.py`:

- Input/output paths and validation scene list
- Preprocessing: voxel size, outlier neighbor count and standard-deviation ratio
- Plane extraction: RANSAC distance, iterations, maximum planes, minimum size
- DBSCAN: neighborhood radius and minimum points per cluster
- Semantics: height bands, planarity thresholds, footprint ratios, wall proximity

Edit `config.py` to adapt SpatialLens to other sensors, room scales, or labeling criteria. `EXTRA/Reference.md` explains each parameter and the effect of raising or lowering it.

## Pro tips

- Start with `python src/main.py --no-visualize` for fast, reproducible results.
- Use `--validate-all` after tuning thresholds to check both sample scenes at once.
- Inspect `cluster_decisions.csv` to see exactly which rules fired for a cluster.
- Use `EXTRA/interactive_viewer.py` to paint manual labels and compare them with pipeline output.
- Read `EXTRA/Architecture.md` before changing the pipeline order.

## Troubleshooting

### Open3D window will not open

On Linux Wayland sessions:

```bash
export XDG_SESSION_TYPE=x11
```

On headless, SSH, or VM machines, skip the viewer:

```bash
python src/main.py --no-visualize
```

### `ModuleNotFoundError`

Make sure the virtual environment is active, then reinstall dependencies:

```bash
pip install -r requirements.txt
```

### Python version mismatch

```bash
python --version   # Must be 3.8–3.12 for open3d==0.19.0
```

### Too few or too many clusters

Start with `OBJECT_DBSCAN_EPS` and `MIN_OBJECT_CLUSTER_SIZE` in `src/config.py`; the parameter table in `EXTRA/Reference.md` explains the trade-offs.

## Recommended first run

```bash
python src/main.py --no-visualize
```

Then open `outputs/SampleRoomScan/semantic_labeled.ply` in Open3D, CloudCompare, or MeshLab, and review `cluster_decisions.csv` to follow SpatialLens's reasoning.
