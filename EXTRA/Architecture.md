# SpatialLens — Project Architecture

## Overview

SpatialLens is a rule-based indoor point cloud semantic segmentation pipeline. It takes a `.ply` room scan, removes noise, extracts the main room structure, groups the remaining points into object clusters, and then labels the scene as `floor`, `ceiling`, `wall`, `furniture`, `unknown`, or `noise`.

The key idea is simple: first detect the room structure, then analyze whatever is left. This makes furniture detection more stable because DBSCAN runs on the residual cloud instead of the entire scene.

## High-Level Flow

1. Load the input `.ply` file.
2. Remove outliers and downsample the cloud.
3. Estimate normals for orientation analysis.
4. Compute scene statistics such as room size.
5. Extract dominant planes with RANSAC.
6. Label planes as floor, ceiling, wall, or unknown.
7. Cluster the remaining points with DBSCAN.
8. Compute geometric features for each residual cluster.
9. Label residual clusters as furniture or unknown.
10. Export colored semantic outputs.

## Simple Flowchart

This version shows the project in the same way a beginner would explain it.

```mermaid
flowchart LR
    A[Input Room Scan] --> B[Clean and Downsample]
    B --> C[Estimate Normals and Scene Size]
    C --> D[Find Structural Planes]
    D --> E[Label Floor Ceiling and Walls]
    E --> F[Cluster Remaining Points]
    F --> G[Label Furniture or Unknown]
    G --> H[Save Semantic Outputs]
```

## Main Components

| Component | File | Purpose |
|---|---|---|
| Entry point | `src/main.py` | CLI entry point that runs the full semantic segmentation pipeline. |
| Configuration | `src/config.py` | Stores input paths, thresholds, and tuning parameters. |
| Preprocessing | `src/preprocess.py` | Loads the cloud, removes noise, downsamples, and estimates normals. |
| Feature extraction | `src/features.py` | Computes scene-level and cluster-level geometric features. |
| Plane extraction | `src/planes.py` | Iteratively extracts dominant planes from the point cloud. |
| Residual clustering | `src/segment.py` | Clusters non-plane points with DBSCAN and filters weak groups. |
| Label rules | `src/label_rules.py` | Applies semantic rules for planes and residual clusters. |
| Visualization | `src/visualize.py` | Colors and exports the semantic outputs. |
| Diagnostics | `src/diagnose.py` | Runs a detailed diagnostic pass over every pipeline stage. |

## Logical Working

### 1. Input and Preprocessing

The pipeline starts by reading a `.ply` file from the path defined in `src/config.py`. It then removes statistical outliers and downsamples the scene so later stages run faster and more consistently.

### 2. Normal Estimation and Scene Stats

Normals are estimated for the downsampled point cloud. These normals help the system understand whether local surfaces are horizontal, vertical, or mixed.

At the same time, the system computes scene-level values such as width, depth, height, floor area, and volume. These values are reused later to make room-relative decisions.

### 3. Plane Extraction

The system uses iterative RANSAC plane fitting to detect the biggest planar surfaces in the room. After each plane is found, its points are removed from the working cloud so the next strongest plane can be found.

This is how the project separates large structural surfaces before object detection begins.

### 4. Plane Labeling

Each extracted plane is analyzed using its geometry and orientation.

- Low, wide, thin horizontal plane -> `floor`
- High, wide, thin horizontal plane -> `ceiling`
- Tall, strong vertical plane -> `wall`
- Anything else -> `unknown`

Not every plane is forced into a structural class. Smaller or unclear planes stay `unknown`.

### 5. Residual Clustering

After structural planes are removed, the remaining points form the residual cloud. This part usually contains furniture, clutter, and some leftover fragments.

DBSCAN is then applied to group these residual points into clusters. Very small clusters are removed before semantic classification.

### 6. Residual Feature Computation

For each residual cluster, the project computes:

- size
- width, depth, and height
- footprint and volume proxy
- compactness
- normal-based orientation fractions
- floor, ceiling, and wall distance
- mini-plane evidence inside the cluster

These features help the system decide whether a cluster looks like an object or a structural leftover.

### 7. Residual Labeling

Residual clusters are labeled using rule-based logic:

- obvious structural leftovers -> `unknown`
- object-like clusters with enough evidence -> `furniture`
- unclear clusters -> `unknown`

This conservative behavior is intentional. The project prefers `unknown` over a wrong confident label.

## Simple Data Flow

The data moves through the pipeline in four easy steps:

1. **Raw input**
   The project starts with a `.ply` room scan from the `data/` folder.

2. **Processed scene**
   The raw scan is cleaned, downsampled, and enriched with normals and scene statistics.

3. **Two parallel semantic views**
   The processed scene is split into:
   - structural planes for `floor`, `ceiling`, and `wall`
   - residual point clusters for `furniture` and `unknown`

4. **Final merged output**
   Both views are combined into the final semantic point cloud and saved to `outputs/<scene_name>/`.

## Beginner Mental Model

If the user only remembers one thing, it should be this:

```text
Full room scan
-> find the room structure
-> look at what is left
-> label likely objects
-> save the final colored result
```

## Output Files

For each scene, the project writes results under `outputs/<scene_name>/`.

| File | Meaning |
|---|---|
| `preprocessed.ply` | Denoised and downsampled point cloud. |
| `planes_only.ply` | Plane-only semantic result. |
| `residual_clustered.ply` | Residual cloud colored by cluster labels. |
| `semantic_labeled.ply` | Final full-scene semantic result. |
| `cluster_decisions.csv` | Per-cluster features, reasons, and final decisions. |

## Design Summary

This architecture is easy to understand because it splits the problem into two parts:

1. detect room structure
2. detect likely objects from the leftover points

That design makes the pipeline more explainable, easier to tune, and easier to debug than a single whole-scene clustering approach.
