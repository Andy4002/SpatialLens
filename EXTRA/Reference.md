# SpatialLens — Configuration & Labeling Reference

## Overview

This document explains how the SpatialLens codebase works in simple terms. It covers the project approach, semantic labels, color meanings, labeling rules, and all important parameters from `src/config.py`.

The reference is based on the actual implementation in:

- `src/main.py`
- `src/config.py`
- `src/features.py`
- `src/label_rules.py`
- `src/visualize.py`

## Project Approach

The project uses a rule-based 3D segmentation pipeline for indoor point clouds. Instead of training a model, it uses geometry, orientation, clustering, and clear semantic rules to label the scene.

The approach is:

1. clean the point cloud
2. extract large structural planes
3. cluster the remaining points
4. label the structure and object candidates

This works well because floor, ceiling, and walls are usually large planes, while furniture appears in the residual non-plane region.

## Labels and Colors

The colors come from `src/visualize.py`.

| Label | Color | RGB | Meaning |
|---|---|---|---|
| `floor` | Green | `[0.0, 1.0, 0.0]` | Main floor plane. |
| `ceiling` | Red | `[1.0, 0.0, 0.0]` | Main ceiling plane. |
| `wall` | Blue | `[0.0, 0.0, 1.0]` | Strong vertical wall plane. |
| `furniture` | Yellow | `[1.0, 1.0, 0.0]` | Residual cluster that looks like an object. |
| `unknown` | Gray | `[0.5, 0.5, 0.5]` | Surface or cluster that does not match a rule confidently. |
| `noise` | Black | `[0.0, 0.0, 0.0]` | DBSCAN noise points. |

## Labeling Rules

## Plane Labels

Plane labels are assigned in `classify_planes()` inside `src/label_rules.py`.

| Label | Rule Summary |
|---|---|
| `floor` | Largest low horizontal plane with large footprint and thin height. |
| `ceiling` | Largest high horizontal plane with large footprint and thin height. |
| `wall` | Strong tall vertical plane with enough size and length. |
| `unknown` | Any plane that does not clearly match the structural rules. |

## Residual Cluster Labels

Residual cluster labels are assigned in `classify_residual_clusters()` inside `src/label_rules.py`.

| Label | Rule Summary |
|---|---|
| `furniture` | Cluster is not structural, passes size checks, lies within the room, and shows object-like geometry. |
| `unknown` | Cluster is too unclear, too structural, or too weak to be called furniture. |
| `noise` | Point is not part of any DBSCAN cluster and gets label `-1`. |

## Structural Rejection Rules

A residual cluster is pushed toward `unknown` if it looks like a structural leftover, for example:

- too tall
- too large in footprint
- too thin and close to a wall
- almost fully vertical
- too close to the ceiling

## Furniture Evidence

A residual cluster gains furniture evidence when it shows signs such as:

- near the floor
- below the ceiling
- reasonable height and footprint
- mixed horizontal and vertical surfaces
- internal mini-plane structure
- enough 3D volume
- clear separation from the wall

## Important Features

The rule engine mainly depends on these features from `src/features.py` and `src/label_rules.py`.

| Feature | Meaning |
|---|---|
| `horizontal_score` | Higher value means the surface looks more horizontal. |
| `vertical_fraction` | Higher value means more points look vertically oriented. |
| `footprint_ratio` | Size of the cluster or plane relative to room floor area. |
| `height_ratio` | Height relative to total scene height. |
| `height_ratio_ref` | Height relative to inferred room height. |
| `compactness` | How dense the points are inside the cluster’s volume. |
| `floor_distance` | Distance from the cluster to the floor. |
| `ceiling_distance` | Distance from the cluster to the ceiling. |
| `wall_distance` | Distance from the cluster to the nearest wall plane. |
| `thin_to_long_ratio` | Helps detect thin wall-like leftovers. |
| `mid_to_long_ratio` | Helps detect fuller 3D object shapes. |
| `mini_plane_count` | Number of small internal planes detected in the cluster. |

## Parameter Reference

All parameters below are defined in `src/config.py`. Each explanation says what the parameter does and what happens if you increase or decrease it.

## Paths

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `INPUT_PATH` | `data/SampleRoomScan.ply` | `src/config.py` | Sets the default input scene. Changing it changes which `.ply` file is processed when no scene is passed manually. |
| `VALIDATION_INPUT_PATHS` | validation list | `src/config.py` | Sets the scenes used by `--validate-all`. Adding more paths increases validation coverage, while duplicate paths repeat the same scene in the summary. |
| `OUTPUT_DIR` | `outputs` | `src/config.py` | Sets the root output folder. Changing it moves all generated `.ply` and `.csv` files to a new location. |
| `ENABLE_VISUALIZATION` | `True` | `src/config.py` | Enables Open3D visualization by default. Turning it off is useful for terminal-only or automated runs. |

## Preprocessing

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `OUTLIER_NB_NEIGHBORS` | `20` | `src/config.py` | Controls how many nearby points are checked during outlier removal. Higher values make denoising depend on a wider neighborhood, while lower values make it more local. |
| `OUTLIER_STD_RATIO` | `2.0` | `src/config.py` | Controls how strict outlier removal is. Lower values remove more points, while higher values keep more borderline points. |
| `VOXEL_SIZE` | `0.03` | `src/config.py` | Controls downsampling resolution. Larger values make the cloud smaller and faster to process, while smaller values keep more detail. |

## Normals

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `NORMAL_RADIUS` | `0.15` | `src/config.py` | Sets the search radius used for normal estimation. Larger values smooth normals more, while smaller values make normals more sensitive to local detail. |
| `NORMAL_MAX_NN` | `50` | `src/config.py` | Sets the maximum number of neighbors for normal estimation. Higher values can stabilize normals, while lower values are faster but less robust. |

## Plane Extraction

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `PLANE_DISTANCE_THRESHOLD` | `0.03` | `src/config.py` | Sets how far a point may be from a plane and still count as an inlier. Higher values allow thicker or noisier planes, while lower values make fitting stricter. |
| `PLANE_RANSAC_N` | `3` | `src/config.py` | Sets how many points are sampled for each RANSAC plane hypothesis. It is normally kept at `3` for plane fitting. |
| `PLANE_NUM_ITERATIONS` | `1200` | `src/config.py` | Sets how many RANSAC attempts are used per plane. Higher values can improve reliability, while lower values reduce runtime. |
| `MAX_PLANES` | `12` | `src/config.py` | Sets the maximum number of planes to extract. Higher values recover more planes, while lower values keep only the strongest ones. |
| `MIN_PLANE_SIZE` | `600` | `src/config.py` | Sets the minimum inlier count for a valid plane. Lower values allow smaller fragments, while higher values keep only major planes. |

## Residual Clustering

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `OBJECT_DBSCAN_EPS` | `0.085` | `src/config.py` | Sets DBSCAN neighborhood radius for residual points. Higher values merge nearby groups more easily, while lower values split them more aggressively. |
| `OBJECT_DBSCAN_MIN_POINTS` | `18` | `src/config.py` | Sets the minimum density needed to form a DBSCAN cluster. Higher values make clustering stricter, while lower values allow weaker clusters. |
| `MIN_OBJECT_CLUSTER_SIZE` | `18` | `src/config.py` | Removes residual clusters smaller than this size. Higher values filter more fragments, while lower values keep more small candidates. |

## Plane Semantics

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `LOW_ZONE_RATIO` | `0.20` | `src/config.py` | Defines the lower room band where floor candidates are allowed. Higher values widen the floor search zone upward, while lower values make it stricter. |
| `HIGH_ZONE_RATIO` | `0.20` | `src/config.py` | Defines the upper room band where ceiling candidates are allowed. Higher values widen the ceiling search zone downward, while lower values make it stricter. |
| `THIN_STRUCT_RATIO` | `0.12` | `src/config.py` | Defines how thin a structural horizontal plane should be. Higher values allow thicker slabs, while lower values require flatter planes. |
| `TALL_STRUCT_RATIO` | `0.45` | `src/config.py` | Defines how tall a vertical plane must be to look wall-like. Higher values make wall detection stricter, while lower values allow shorter vertical planes. |
| `HORIZONTAL_SCORE_THRESH` | `0.75` | `src/config.py` | Threshold for treating a plane as horizontal. Higher values require stronger horizontal evidence, while lower values allow more tilted surfaces. |
| `VERTICAL_SCORE_THRESH` | `0.35` | `src/config.py` | Threshold for treating a plane as vertical. Lower values make wall detection stricter, while higher values allow more mixed planes. |
| `LARGE_FOOTPRINT_RATIO` | `0.12` | `src/config.py` | Minimum footprint ratio for floor and ceiling candidates. Higher values keep only large structural surfaces, while lower values admit smaller ones. |

## Residual Geometry Feature Bands

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `NORMAL_HORIZONTAL_BAND` | `0.75` | `src/config.py` | Intended to represent a strong horizontal-normal cutoff. In the current codebase it is defined but not used. |
| `NORMAL_VERTICAL_BAND` | `0.25` | `src/config.py` | Intended to represent a strong vertical-normal cutoff. In the current codebase it is also defined but not used. |

## Furniture Geometry Limits

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `FURNITURE_MIN_HEIGHT_RATIO` | `0.01` | `src/config.py` | Minimum normalized object height. Increasing it rejects very short clusters, while lowering it allows flatter objects. |
| `FURNITURE_MAX_HEIGHT_RATIO` | `0.90` | `src/config.py` | Maximum normalized object height. Lower values reject tall clusters sooner, while higher values allow taller candidates. |
| `FURNITURE_MIN_FOOTPRINT_RATIO` | `0.0001` | `src/config.py` | Minimum normalized footprint for furniture evidence. Higher values reject tiny clusters, while lower values allow them. |
| `FURNITURE_MAX_FOOTPRINT_RATIO` | `0.45` | `src/config.py` | Maximum normalized footprint for furniture evidence. Lower values reject large spread-out clusters sooner, while higher values are more tolerant. |
| `FURNITURE_MIN_WIDTH` | `0.04` | `src/config.py` | Minimum physical width for an object candidate. Increasing it removes thinner clusters from consideration. |
| `FURNITURE_MIN_DEPTH` | `0.04` | `src/config.py` | Minimum physical depth for an object candidate. Increasing it makes object validation stricter. |
| `FURNITURE_MIN_HEIGHT` | `0.03` | `src/config.py` | Minimum physical height for an object candidate. Increasing it removes flatter clusters. |
| `FURNITURE_MAX_WIDTH` | `4.00` | `src/config.py` | Maximum physical width for an object candidate. Lower values reject wide clusters earlier. |
| `FURNITURE_MAX_DEPTH` | `4.00` | `src/config.py` | Maximum physical depth for an object candidate. Lower values reject deeper clusters earlier. |
| `FURNITURE_MAX_HEIGHT` | `2.50` | `src/config.py` | Maximum physical height for an object candidate. Lower values reject tall clusters earlier. |

## Floor and Ceiling Proximity

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `FURNITURE_FLOOR_DISTANCE_MAX` | `0.50` | `src/config.py` | Maximum allowed gap from floor for a cluster to still look floor-supported. Higher values allow more raised clusters, while lower values prefer floor-near objects. |
| `FURNITURE_CEILING_CLEARANCE_MIN` | `0.04` | `src/config.py` | Minimum clearance below ceiling for furniture-like clusters. Higher values reject near-ceiling clusters more strongly. |

## Wall Handling

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `WALL_MIN_RELATIVE_SIZE` | `0.45` | `src/config.py` | Keeps only wall candidates large enough relative to the biggest wall. Higher values keep fewer walls, while lower values allow more vertical planes. |
| `WALL_NEAR_DISTANCE_MAX` | `0.05` | `src/config.py` | Defines when a cluster is considered close to a wall. Higher values widen the wall-adjacent rejection zone. |
| `WALL_PROTRUSION_MIN` | `0.04` | `src/config.py` | Defines how far a cluster should protrude from a wall to gain object evidence. Higher values demand stronger separation from the wall. |

## Structural Rejection

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `STRUCT_TOO_TALL_RATIO` | `0.98` | `src/config.py` | Rejects clusters that are almost room-height. Lower values make tall-cluster rejection stricter. |
| `STRUCT_TOO_LARGE_FOOTPRINT_RATIO` | `0.75` | `src/config.py` | Rejects clusters that cover too much floor area. Lower values reject spread-out leftovers more aggressively. |
| `STRUCT_WALL_THINNESS_MAX` | `0.02` | `src/config.py` | Helps detect thin wall-like remnants. Higher values reject more thin vertical fragments. |
| `STRUCT_WALL_HEIGHT_RATIO_MIN` | `0.70` | `src/config.py` | Minimum height for wall-remnant rejection. Lower values make thin vertical rejection easier to trigger. |
| `STRUCT_NEAR_CEILING_DISTANCE_MAX` | `0.02` | `src/config.py` | Rejects tall clusters too close to the ceiling. Higher values widen the rejection band near the ceiling. |
| `STRUCT_VERTICAL_ONLY_FRACTION` | `0.999` | `src/config.py` | Detects clusters that are almost fully vertical. Lower values reject vertical remnants more aggressively. |
| `STRUCT_HORIZONTAL_SUPPORT_MIN` | `0.005` | `src/config.py` | Minimum tolerated horizontal support before a vertical cluster looks structural. Higher values make rejection easier. |

## Furniture Scoring

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `CONFIDENT_FURNITURE_SCORE` | `2` | `src/config.py` | Intended as a stronger furniture-score threshold. In the current codebase it is defined but not used. |
| `FALLBACK_FURNITURE_SCORE` | `1` | `src/config.py` | Minimum score for relaxed furniture acceptance. Higher values make relaxed furniture labeling stricter. |
| `MIN_FALLBACK_POINTS` | `15` | `src/config.py` | Minimum points needed for furniture decision logic. Higher values remove smaller clusters from consideration. |

## Compactness

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `COMPACTNESS_MAX` | `100000.0` | `src/config.py` | Maximum compactness allowed to count as object-like evidence. Lower values make this check stricter. |

## Mini-Plane Probing

| Parameter | Default | Location | Explanation |
|---|---|---|---|
| `MINI_PLANE_MIN_POINTS` | `90` | `src/config.py` | Minimum cluster size required before mini-plane fitting is attempted. Higher values skip this step for more clusters. |
| `MINI_PLANE_MAX_FITS` | `2` | `src/config.py` | Maximum number of mini-planes fitted per cluster. Higher values may capture more internal structure at extra cost. |
| `MINI_PLANE_DISTANCE_THRESHOLD` | `0.025` | `src/config.py` | Inlier threshold for mini-plane fitting. Higher values allow noisier local planes. |
| `MINI_PLANE_MIN_INLIER_RATIO` | `0.12` | `src/config.py` | Minimum inlier fraction required to accept a mini-plane. Higher values make mini-plane evidence stricter. |

## Output Files

| File | Meaning |
|---|---|
| `preprocessed.ply` | Denoised and downsampled cloud. |
| `planes_only.ply` | Structural plane output with semantic colors. |
| `residual_clustered.ply` | Residual cloud with cluster labels and noise. |
| `semantic_labeled.ply` | Final full-scene semantic output. |
| `cluster_decisions.csv` | Detailed cluster-level reasoning log. |

## Summary

The codebase follows a clear structure-first, objects-second strategy. Most behavior is controlled from `src/config.py`, while the real semantic decisions are implemented in `src/label_rules.py`.
