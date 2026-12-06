# SpatialLens

**Geometry-driven semantic segmentation for indoor 3D point clouds — no training, no neural networks.**

SpatialLens turns raw `.ply` room scans into labeled 3D scenes. It first extracts the architectural structure (floor, ceiling, walls) with RANSAC, then clusters the leftover points with DBSCAN and classifies them using transparent, rule-based geometric reasoning. The result is a color-coded point cloud and a per-cluster decision log that explains *why* each label was assigned.

![SpatialLens semantic segmentation output](screenshots/Semantic_SegmentationLabelledPointCloud.png)

## Why SpatialLens?

Most point-cloud segmentation projects jump straight to a learned model. SpatialLens takes the opposite route: it uses only geometry, surface orientation, and explainable rules. That makes the pipeline lightweight, easy to tune, and useful in situations where training data is scarce or a decision trail matters.

- **Structure first, objects second** — large planes are removed before DBSCAN sees the scene, so furniture is not swallowed by walls and floors.
- **Explainable by design** — `cluster_decisions.csv` records the features and rules behind every cluster decision.
- **Conservative labels** — ambiguous geometry becomes `unknown` instead of a confident but wrong class.
- **Modifier-friendly** — every threshold is centralized in one configuration module.

## Core capabilities

- `.ply` scene ingestion with statistical outlier removal and voxel downsampling
- Normal estimation and room-relative scene statistics (width, depth, height, floor area)
- Iterative RANSAC plane extraction and semantic classification of planes
- Residual DBSCAN clustering with small-cluster filtering
- Geometric feature engineering: extents, normality, compactness, wall/floor/ceiling distances, mini-plane evidence
- Rule-based labeling of clusters as `furniture` or `unknown`
- Semantic `.ply` export with a color map, plus a CSV audit trail
- Multi-scene validation and headless (no-display) execution
- Optional tools: interactive labeling viewer and 2D top-down map generation

## How it works

```mermaid
flowchart TD
    A[Raw .ply room scan] --> B[Denoise and voxel downsample]
    B --> C[Estimate normals and scene dimensions]
    C --> D[Extract dominant planes with RANSAC]
    D --> E[Label planes: floor / ceiling / wall / unknown]
    D --> F[Residual point cloud]
    F --> G[DBSCAN clustering and size filtering]
    G --> H[Compute per-cluster geometry features]
    H --> I[Rule-based labeling: furniture / unknown / noise]
    E --> J[Merge into semantic point cloud]
    I --> J
    J --> K[Export colored .ply + decision CSV]
```

### Semantic classes

| Label | Color | Meaning |
|---|---|---|
| `floor` | Green | Dominant low horizontal plane |
| `ceiling` | Red | Dominant high horizontal plane |
| `wall` | Blue | Tall vertical plane |
| `furniture` | Yellow | Object-like residual cluster |
| `unknown` | Gray | Geometry that does not match a rule confidently |
| `noise` | Black | Residual points not assigned to a cluster |

See [EXTRA/Architecture.md](EXTRA/Architecture.md) for the design rationale and [EXTRA/Reference.md](EXTRA/Reference.md) for every parameter and labeling rule.

## Repository layout

```text
SpatialLens/
├── data/                       # Sample .ply room scans
├── screenshots/                # Result visualizations
├── outputs/                    # Generated semantic results (per scene)
├── outputs_debug/              # Intermediate diagnostic artifacts
├── src/
│   ├── main.py                 # CLI entry point for the full pipeline
│   ├── config.py               # Paths and tunable parameters
│   ├── preprocess.py           # Loading, denoising, downsampling, normals
│   ├── features.py             # Scene-level and cluster-level geometry
│   ├── planes.py               # Iterative RANSAC plane extraction
│   ├── segment.py              # Residual DBSCAN clustering
│   ├── label_rules.py          # Semantic decision logic
│   ├── visualize.py            # Semantic colors and exports
│   ├── explorer.py             # Interactive GUI for raw/preprocessed/clustered views
│   └── diagnose.py             # Detailed pipeline diagnostics
├── EXTRA/
│   ├── Architecture.md         # Pipeline design and data flow
│   ├── Reference.md            # Labeling rules and parameter reference
│   ├── Examples.md             # Minimal standalone code examples
│   ├── interactive_viewer.py   # Manual inspection and point labeling GUI
│   └── generate_top_down_map.py# 2D projection of clustered objects
├── requirements.txt
└── QuickStart.md               # Installation and runbook
```

## Quick start

Requires Python 3.8–3.12 and `pip`.

```bash
git clone <your-repository-url> SpatialLens
cd SpatialLens

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\Activate.ps1

pip install -r requirements.txt
python src/main.py --no-visualize
```

The default run processes `data/SampleRoomScan.ply` and writes results to `outputs/SampleRoomScan/`.

### CLI options

| Command | What it does |
|---|---|
| `python src/main.py --no-visualize` | Run the pipeline without opening the 3D viewer |
| `python src/main.py` | Run and open the final semantic cloud in Open3D |
| `python src/main.py --scene data/SampleRoomScan2.ply --no-visualize` | Process a specific scan |
| `python src/main.py --scene a.ply --scene b.ply --no-visualize` | Process multiple scans in one run |
| `python src/main.py --validate-all --no-visualize` | Run all configured validation scenes and print a comparison |
| `python src/explorer.py` | Open the interactive raw / preprocessed / DBSCAN explorer |
| `python src/diagnose.py` | Print detailed per-stage diagnostics and tuning hints |

### Outputs

| File | Description |
|---|---|
| `preprocessed.ply` | Denoised, downsampled cloud |
| `planes_only.ply` | Architectural planes with semantic colors |
| `residual_clustered.ply` | Residual points colored by cluster and label |
| `semantic_labeled.ply` | Final full-scene semantic segmentation |
| `cluster_decisions.csv` | Per-cluster features, rule hits, and final labels |

### Optional tools

```bash
# 2D top-down projection of detected object clusters
python EXTRA/generate_top_down_map.py --scene data/SampleRoomScan.ply --no-show

# Interactive viewer with manual label painting
python EXTRA/interactive_viewer.py --input outputs/SampleRoomScan/semantic_labeled.ply
```

## Configuration

All thresholds live in [`src/config.py`](src/config.py): outlier removal and voxel size, RANSAC parameters, DBSCAN density, plane orientation bands, furniture geometry limits, wall proximity, and rejection rules. Defaults are tuned for the included room-scale scans; change `INPUT_PATH` or pass `--scene` to process your own `.ply` files.

## Sample data

Two example scans are included in `data/`:

- `SampleRoomScan.ply` — [Roomscan LiDAR PLY sample](https://sketchfab.com/3d-models/roomscan-lidar-ply-sample-ff44fcea495a4a9d9e5e6bf76ef89464)
- `SampleRoomScan2.ply` — [Room scan 3D point cloud](https://sketchfab.com/3d-models/room-scan-3d-point-cloud-a40070a716054773bc39adbe4811e186)

Both are third-party sample assets used here for demonstration; check their licenses before reusing them elsewhere.

<!-- EVAL_RESULTS_START -->
## Evaluation

Protocol: 3–5 small indoor scans, manually labeled on the saved preprocessed point cloud.
We report point-level IoU for `floor`, `ceiling`, `wall`, and `furniture`; GT `unknown` and
`noise` points are treated as ignore regions. Baselines use only the point cloud and
`src/config.py` — no ground truth.

Status: evaluation code is implemented; manual painting and measured results are pending. Every number in the table stays `TBD` until `src/evaluate.py` is run with real labels.

| Scene | System | mIoU (4) | floor | ceiling | wall | furniture | mIoU (6) | OA | valid pts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SampleRoomScan | SpatialLens | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SampleRoomScan | Whole-cloud DBSCAN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SampleRoomScan | Floor only | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SampleRoomScan2 | SpatialLens | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SampleRoomScan2 | Whole-cloud DBSCAN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SampleRoomScan2 | Floor only | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SyntheticRoom | SpatialLens | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SyntheticRoom | Whole-cloud DBSCAN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| SyntheticRoom | Floor only | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| MEAN (held-out scenes) | SpatialLens | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| MEAN (held-out scenes) | Whole-cloud DBSCAN | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| MEAN (held-out scenes) | Floor only | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Reproduce: `python src/evaluate.py --all --systems spatiallens floor_only whole_dbscan --out results`

Limitations: small manually labeled set; thresholds were tuned on the first two scans,
so the held-out rows are the least optimistic estimate; RANSAC is stochastic in Open3D;
labels were painted on a downsampled canvas and propagated to the full cloud. GT `unknown`
and `noise` are ignored as regions (codes 4/5), while predicting those codes on valid GT
still counts as an error. Always read mIoU together with `valid pts` and per-class support.
RANSAC stochasticity caveat: Open3D's `segment_plane` has no exposed fixed seed, so re-runs can vary; evaluation is performed on one saved preprocessed cloud per scene.
<!-- EVAL_RESULTS_END -->

## Roadmap

- Additional semantic classes (e.g. chairs, tables, shelving) via refined geometric rules
- Dataset-wide quantitative evaluation and benchmark reports
- Automatic parameter suggestions based on scene scale and sensor density
- Integration of learned features as an optional second opinion while keeping the rule engine inspectable

## Author

**Ayush Anand Dongare** — ayushgoodboydongare@gmail.com

Built as a portfolio project exploring classical geometry, clustering, and explainable perception for 3D scenes. Questions and suggestions are welcome.

For installation details, troubleshooting, and more run examples, see [QuickStart.md](QuickStart.md).
