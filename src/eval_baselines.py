"""Evaluation baselines for SpatialLens.

Codes follow ``visualize.SEMANTIC_LABEL_IDS``: 0 floor, 1 ceiling, 2 wall,
3 furniture, 4 unknown, 5 noise. No function here reads annotations or any
other ground-truth data.
"""

import importlib

import numpy as np

try:
    from .features import compute_indices_features
except ImportError:  # flat import from the CLI, e.g. `python src/evaluate.py`
    from features import compute_indices_features


LABEL_CODES = {
    "floor": 0,
    "ceiling": 1,
    "wall": 2,
    "furniture": 3,
    "unknown": 4,
    "noise": 5,
}

# Same wall side-length cutoff as label_rules.classify_planes.
_WALL_LONG_SIDE_RATIO = 0.18


def _src_import(name):
    """Import a sibling module from either a flat or a `src` package import."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return importlib.import_module("." + name, __package__)


def validate_code_array(codes, n=None):
    """Check label codes and return them as a uint8 array of shape (n,).

    Integer arrays (and integer sequences) are accepted; float, bool and
    other dtypes are rejected so that out-of-range values cannot wrap
    silently when cast to uint8.
    """
    values = np.asarray(codes)
    if values.ndim != 1:
        raise ValueError("codes must be a 1-D array")

    if values.dtype.kind not in "iu":
        raise ValueError("codes must contain integers")

    if n is not None:
        if (
            not isinstance(n, (int, np.integer))
            or isinstance(n, (bool, np.bool_))
            or int(n) < 0
        ):
            raise ValueError("n must be a non-negative integer")
        if values.size != int(n):
            raise ValueError(f"expected {int(n)} codes, got {values.size}")

    if np.any((values < 0) | (values > 5)):
        raise ValueError("codes must be in 0..5")

    return values.astype(np.uint8, copy=False)


def floor_only(n):
    """Lower-bound baseline: predict floor (code 0) for all n points."""
    if (
        not isinstance(n, (int, np.integer))
        or isinstance(n, (bool, np.bool_))
        or int(n) < 0
    ):
        raise ValueError("n must be a non-negative integer")

    return validate_code_array(np.zeros(int(n), dtype=np.uint8), int(n))


def _ensure_normals(pcd, cfg):
    """Estimate normals in place only if the cloud does not already have them."""
    has_normals = getattr(pcd, "has_normals", None)
    if has_normals is not None:
        if has_normals():
            return
    elif hasattr(pcd, "normals") and np.asarray(pcd.normals).size:
        return

    preprocess = _src_import("preprocess")  # imports open3d lazily
    preprocess.estimate_normals(
        pcd,
        radius=cfg.NORMAL_RADIUS,
        max_nn=cfg.NORMAL_MAX_NN,
    )


def whole_cloud_dbscan(pcd, cfg, global_stats):
    """Label the full cloud by DBSCAN clusters, without RANSAC plane removal.

    cluster_dbscan uses the object thresholds from cfg on the entire cloud.
    Cluster geometry is classified with compute_indices_features and the same
    z-zone / footprint / thinness / orientation conventions as the plane and
    residual rules in label_rules. DBSCAN noise stays noise; any cluster that
    is not clearly a floor, ceiling or wall becomes furniture.
    """
    points = np.asarray(pcd.points)
    n = len(points)
    if n == 0:
        return validate_code_array(np.zeros(0, dtype=np.uint8), 0)

    _ensure_normals(pcd, cfg)
    normals = np.asarray(pcd.normals)
    dbscan_labels = np.asarray(
        pcd.cluster_dbscan(
            eps=cfg.OBJECT_DBSCAN_EPS,
            min_points=cfg.OBJECT_DBSCAN_MIN_POINTS,
        ),
        dtype=int,
    )

    codes = np.full(n, LABEL_CODES["unknown"], dtype=np.uint8)
    codes[dbscan_labels == -1] = LABEL_CODES["noise"]

    z_min = float(global_stats["global_z_min"])
    z_max = float(global_stats["global_z_max"])
    scene_height = float(global_stats["scene_height"])
    scene_long_side = max(
        float(global_stats["scene_width"]), float(global_stats["scene_depth"])
    )
    low_zone_max = z_min + cfg.LOW_ZONE_RATIO * scene_height
    high_zone_min = z_max - cfg.HIGH_ZONE_RATIO * scene_height
    thin_max = cfg.THIN_STRUCT_RATIO * scene_height

    for cluster_id in np.unique(dbscan_labels):
        if cluster_id < 0:
            continue

        indices = np.flatnonzero(dbscan_labels == cluster_id)
        feat = compute_indices_features(points, normals, indices, global_stats)

        if (
            feat["horizontal_score"] >= cfg.HORIZONTAL_SCORE_THRESH
            and feat["height"] <= thin_max
            and feat["footprint_ratio"] >= cfg.LARGE_FOOTPRINT_RATIO
            and feat["z_center"] <= low_zone_max
        ):
            label = LABEL_CODES["floor"]
        elif (
            feat["horizontal_score"] >= cfg.HORIZONTAL_SCORE_THRESH
            and feat["height"] <= thin_max
            and feat["footprint_ratio"] >= cfg.LARGE_FOOTPRINT_RATIO
            and feat["z_center"] >= high_zone_min
        ):
            label = LABEL_CODES["ceiling"]
        elif (
            feat["horizontal_score"] <= cfg.VERTICAL_SCORE_THRESH
            and feat["height_ratio"] >= cfg.TALL_STRUCT_RATIO
            and max(feat["width"], feat["depth"])
            > _WALL_LONG_SIDE_RATIO * scene_long_side
        ):
            label = LABEL_CODES["wall"]
        else:
            label = LABEL_CODES["furniture"]

        codes[indices] = label

    return validate_code_array(codes, n)


def pipeline_no_rules(pcd, cfg, global_stats):
    """Ablation with the real plane predictions but no residual rule engine.

    Signature: ``pipeline_no_rules(pcd, cfg, global_stats)``, mirroring
    ``whole_cloud_dbscan``. ``pcd`` is the full preprocessed cloud; planes are
    re-extracted with the cfg thresholds and classified by
    ``label_rules.classify_planes``. Residual DBSCAN noise stays noise and
    clusters below cfg.MIN_OBJECT_CLUSTER_SIZE stay unknown, while every
    retained residual cluster is forced to furniture. No annotations are read.
    """
    points = np.asarray(pcd.points)
    n = len(points)
    if n == 0:
        return validate_code_array(np.zeros(0, dtype=np.uint8), 0)

    _ensure_normals(pcd, cfg)

    planes = _src_import("planes")
    label_rules = _src_import("label_rules")
    segment = _src_import("segment")

    plane_segments, residual_pcd, residual_original_indices = (
        planes.extract_planes_iteratively(
            pcd,
            global_stats=global_stats,
            max_planes=cfg.MAX_PLANES,
            distance_threshold=cfg.PLANE_DISTANCE_THRESHOLD,
            ransac_n=cfg.PLANE_RANSAC_N,
            num_iterations=cfg.PLANE_NUM_ITERATIONS,
            min_plane_size=cfg.MIN_PLANE_SIZE,
        )
    )
    plane_labels = label_rules.classify_planes(plane_segments, global_stats, cfg)

    codes = np.full(n, LABEL_CODES["unknown"], dtype=np.uint8)
    for seg in plane_segments:
        label = plane_labels.get(seg["plane_id"], "unknown")
        codes[np.asarray(seg["indices"], dtype=int)] = LABEL_CODES[label]

    residual_dbscan_labels = segment.cluster_residual_objects(
        residual_pcd,
        eps=cfg.OBJECT_DBSCAN_EPS,
        min_points=cfg.OBJECT_DBSCAN_MIN_POINTS,
    )
    clusters = segment.get_cluster_indices(residual_dbscan_labels)
    clusters = segment.filter_small_clusters(
        clusters, min_cluster_size=cfg.MIN_OBJECT_CLUSTER_SIZE
    )

    noise_indices = residual_original_indices[residual_dbscan_labels == -1]
    codes[noise_indices] = LABEL_CODES["noise"]
    for local_indices in clusters.values():
        original_indices = residual_original_indices[np.asarray(local_indices, dtype=int)]
        codes[original_indices] = LABEL_CODES["furniture"]

    return validate_code_array(codes, n)
