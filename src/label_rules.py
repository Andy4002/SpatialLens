import math

import numpy as np
import open3d as o3d

from features import compute_indices_features


def classify_planes(plane_segments, global_stats, cfg):
    """
    Labels extracted planes as floor / ceiling / wall / unknown.

    Policy:
    - floor = largest low horizontal plane
    - ceiling = largest high horizontal plane
    - walls = only strongest vertical planes
    - smaller / mixed planes stay unknown and can later become furniture
    """
    global_z_min = global_stats["global_z_min"]
    global_z_max = global_stats["global_z_max"]
    scene_height = global_stats["scene_height"]
    scene_long_side = max(global_stats["scene_width"], global_stats["scene_depth"])

    low_zone_max = global_z_min + cfg.LOW_ZONE_RATIO * scene_height
    high_zone_min = global_z_max - cfg.HIGH_ZONE_RATIO * scene_height
    thin_max = cfg.THIN_STRUCT_RATIO * scene_height

    plane_labels = {seg["plane_id"]: "unknown" for seg in plane_segments}

    floor_candidates = []
    ceiling_candidates = []
    wall_candidates = []

    for seg in plane_segments:
        feat = seg["features"]

        is_horizontal = feat["horizontal_score"] >= cfg.HORIZONTAL_SCORE_THRESH
        is_vertical = feat["horizontal_score"] <= cfg.VERTICAL_SCORE_THRESH
        is_thin = feat["height"] <= thin_max
        large_footprint = feat["footprint_ratio"] >= cfg.LARGE_FOOTPRINT_RATIO
        low_enough = feat["z_center"] <= low_zone_max
        high_enough = feat["z_center"] >= high_zone_min
        tall_enough = feat["height_ratio"] >= cfg.TALL_STRUCT_RATIO
        long_side = max(feat["width"], feat["depth"])

        if is_horizontal and is_thin and large_footprint and low_enough:
            floor_candidates.append(seg)

        if is_horizontal and is_thin and large_footprint and high_enough:
            ceiling_candidates.append(seg)

        if (
            is_vertical
            and tall_enough
            and long_side > 0.18 * scene_long_side
            and feat["size"] > 500
        ):
            wall_candidates.append(seg)

    if floor_candidates:
        best_floor = max(floor_candidates, key=lambda s: s["features"]["size"])
        plane_labels[best_floor["plane_id"]] = "floor"

    if ceiling_candidates:
        best_ceiling = max(ceiling_candidates, key=lambda s: s["features"]["size"])
        if plane_labels[best_ceiling["plane_id"]] == "unknown":
            plane_labels[best_ceiling["plane_id"]] = "ceiling"

    if wall_candidates:
        max_wall_size = max(seg["features"]["size"] for seg in wall_candidates)
        min_wall_size = cfg.WALL_MIN_RELATIVE_SIZE * max_wall_size

        for seg in wall_candidates:
            if seg["features"]["size"] >= min_wall_size:
                pid = seg["plane_id"]
                if plane_labels[pid] == "unknown":
                    plane_labels[pid] = "wall"

    return plane_labels


def _infer_scene_references(plane_segments, plane_labels, global_stats):
    floor_z = global_stats["global_z_min"]
    ceiling_z = global_stats["global_z_max"]
    wall_planes = []

    for seg in plane_segments or []:
        label = plane_labels.get(seg["plane_id"], "unknown")
        if label == "floor":
            floor_z = float(seg["features"]["z_center"])
        elif label == "ceiling":
            ceiling_z = float(seg["features"]["z_center"])
        elif label == "wall":
            wall_planes.append(seg["plane_model"])

    if ceiling_z <= floor_z:
        floor_z = global_stats["global_z_min"]
        ceiling_z = global_stats["global_z_max"]

    room_height = max(ceiling_z - floor_z, global_stats["scene_height"], 1e-8)
    return {
        "floor_z": floor_z,
        "ceiling_z": ceiling_z,
        "room_height": room_height,
        "wall_planes": wall_planes,
    }


def _percentile_distance_to_plane(points, plane_model, percentile=15.0):
    a, b, c, d = plane_model
    denom = math.sqrt(a * a + b * b + c * c)
    if denom <= 1e-8:
        return float("inf")
    distances = np.abs(points @ np.array([a, b, c]) + d) / denom
    return float(np.percentile(distances, percentile))


def _compute_wall_distance(cluster_points, wall_planes):
    if not wall_planes:
        return float("inf")
    return min(_percentile_distance_to_plane(cluster_points, plane) for plane in wall_planes)


def _fit_cluster_mini_planes(cluster_points, cfg):
    result = {
        "mini_plane_count": 0,
        "mini_horizontal_plane_count": 0,
        "mini_vertical_plane_count": 0,
        "has_horizontal_mini_plane": False,
        "has_vertical_mini_plane": False,
        "has_mixed_mini_planes": False,
    }

    if cfg is None or len(cluster_points) < cfg.MINI_PLANE_MIN_POINTS:
        return result

    working = o3d.geometry.PointCloud()
    working.points = o3d.utility.Vector3dVector(cluster_points)

    for _ in range(cfg.MINI_PLANE_MAX_FITS):
        if len(working.points) < cfg.MINI_PLANE_MIN_POINTS:
            break

        plane_model, inliers = working.segment_plane(
            distance_threshold=cfg.MINI_PLANE_DISTANCE_THRESHOLD,
            ransac_n=3,
            num_iterations=300,
        )

        min_inliers = max(20, int(cfg.MINI_PLANE_MIN_INLIER_RATIO * len(working.points)))
        if len(inliers) < min_inliers:
            break

        inliers = np.asarray(inliers, dtype=int)
        a, b, c, _ = plane_model
        orientation_score = abs(c) / max(math.sqrt(a * a + b * b + c * c), 1e-8)

        result["mini_plane_count"] += 1
        if orientation_score >= 0.70:
            result["mini_horizontal_plane_count"] += 1
            result["has_horizontal_mini_plane"] = True
        elif orientation_score <= 0.30:
            result["mini_vertical_plane_count"] += 1
            result["has_vertical_mini_plane"] = True

        working = working.select_by_index(inliers.tolist(), invert=True)

    result["has_mixed_mini_planes"] = (
        result["has_horizontal_mini_plane"] and result["has_vertical_mini_plane"]
    )
    return result


def compute_residual_cluster_features(
    points,
    normals,
    residual_original_indices,
    residual_clusters,
    global_stats,
    plane_segments=None,
    plane_labels=None,
    cfg=None,
):
    scene_refs = _infer_scene_references(
        plane_segments or [],
        plane_labels or {},
        global_stats,
    )

    features = {}
    for cid, local_indices in residual_clusters.items():
        original_indices = residual_original_indices[local_indices]
        feat = compute_indices_features(points, normals, original_indices, global_stats)
        cluster_points = points[original_indices]

        floor_distance = max(0.0, feat["z_min"] - scene_refs["floor_z"])
        ceiling_distance = max(0.0, scene_refs["ceiling_z"] - feat["z_max"])
        wall_distance = _compute_wall_distance(cluster_points, scene_refs["wall_planes"])

        feat.update({
            "cluster_id": int(cid),
            "floor_z": float(scene_refs["floor_z"]),
            "ceiling_z": float(scene_refs["ceiling_z"]),
            "room_height_ref": float(scene_refs["room_height"]),
            "floor_distance": float(floor_distance),
            "ceiling_distance": float(ceiling_distance),
            "wall_distance": float(wall_distance),
            "height_ratio_ref": float(feat["height"] / max(scene_refs["room_height"], 1e-8)),
        })

        feat.update(_fit_cluster_mini_planes(cluster_points, cfg))
        features[cid] = feat

    return features


def _detect_furniture_subtype(feat, cfg):
    if feat["floor_distance"] > cfg.FURNITURE_FLOOR_DISTANCE_MAX:
        return "raised_or_unclear"

    if feat["height_ratio_ref"] <= 0.25 and feat["footprint_ratio"] >= 0.01:
        return "low_wide"
    if feat["height_ratio_ref"] >= 0.30 and feat["footprint_ratio"] <= 0.10:
        return "tall"

    return "general_object"


def _passes_dimension_ranges(feat, cfg):
    return (
        cfg.FURNITURE_MIN_WIDTH <= feat["width"] <= cfg.FURNITURE_MAX_WIDTH
        and cfg.FURNITURE_MIN_DEPTH <= feat["depth"] <= cfg.FURNITURE_MAX_DEPTH
        and cfg.FURNITURE_MIN_HEIGHT <= feat["height"] <= cfg.FURNITURE_MAX_HEIGHT
    )


def _evaluate_structural_rejection(feat, cfg):
    """
    Reject only very obvious structural leftovers.
    """
    reasons = []

    if feat["height_ratio_ref"] > cfg.STRUCT_TOO_TALL_RATIO:
        reasons.append("too_tall")

    if feat["footprint_ratio"] > cfg.STRUCT_TOO_LARGE_FOOTPRINT_RATIO:
        reasons.append("too_large_footprint")

    if (
        feat["thin_to_long_ratio"] < cfg.STRUCT_WALL_THINNESS_MAX
        and feat["height_ratio_ref"] > cfg.STRUCT_WALL_HEIGHT_RATIO_MIN
        and feat["wall_distance"] < cfg.WALL_NEAR_DISTANCE_MAX
    ):
        reasons.append("thin_wall_remnant")

    if (
        feat["vertical_fraction"] > cfg.STRUCT_VERTICAL_ONLY_FRACTION
        and feat["horizontal_fraction"] < cfg.STRUCT_HORIZONTAL_SUPPORT_MIN
        and feat["height_ratio_ref"] > 0.45
    ):
        reasons.append("pure_vertical_structure")

    if (
        feat["ceiling_distance"] < cfg.STRUCT_NEAR_CEILING_DISTANCE_MAX
        and feat["height_ratio_ref"] > 0.30
    ):
        reasons.append("near_ceiling_structure")

    return reasons


def _compute_furniture_score(feat, cfg):
    score = 0
    hits = []

    if feat["floor_distance"] >= 0.0 and feat["ceiling_distance"] >= cfg.FURNITURE_CEILING_CLEARANCE_MIN:
        score += 1
        hits.append("between_floor_and_ceiling")

    if feat["floor_distance"] <= cfg.FURNITURE_FLOOR_DISTANCE_MAX:
        score += 1
        hits.append("floor_supported")

    if cfg.FURNITURE_MIN_HEIGHT_RATIO <= feat["height_ratio_ref"] <= cfg.FURNITURE_MAX_HEIGHT_RATIO:
        score += 1
        hits.append("moderate_height")

    if cfg.FURNITURE_MIN_FOOTPRINT_RATIO <= feat["footprint_ratio"] <= cfg.FURNITURE_MAX_FOOTPRINT_RATIO:
        score += 1
        hits.append("moderate_spread")

    if feat["mixed_fraction"] >= 0.08:
        score += 1
        hits.append("mixed_surface")

    if feat["horizontal_fraction"] >= 0.02:
        score += 1
        hits.append("horizontal_support")

    if feat["vertical_fraction"] >= 0.03:
        score += 1
        hits.append("vertical_support")

    if feat["has_horizontal_mini_plane"] or feat["has_vertical_mini_plane"] or feat["has_mixed_mini_planes"]:
        score += 1
        hits.append("mini_plane_structure")

    if feat["wall_distance"] > cfg.WALL_PROTRUSION_MIN and feat["height_ratio_ref"] < 0.90:
        score += 1
        hits.append("protrudes_from_wall")

    if feat["compactness"] <= cfg.COMPACTNESS_MAX and feat["size"] >= cfg.MIN_FALLBACK_POINTS:
        score += 1
        hits.append("object_compactness")

    # locally volumetric, not just thin remnants
    if (
        feat["thin_to_long_ratio"] >= 0.02
        and feat["mid_to_long_ratio"] >= 0.05
        and feat["height"] >= cfg.FURNITURE_MIN_HEIGHT
        and feat["width"] >= cfg.FURNITURE_MIN_WIDTH
        and feat["depth"] >= cfg.FURNITURE_MIN_DEPTH
    ):
        score += 1
        hits.append("locally_volumetric")

    # distributed point mass in 3D
    if feat["size"] >= cfg.MIN_FALLBACK_POINTS and feat["volume_proxy"] > 0.001:
        score += 1
        hits.append("distributed_mass")

    # complex object-like geometry
    if (
        feat["mixed_fraction"] > 0.06
        or (feat["horizontal_fraction"] > 0.02 and feat["vertical_fraction"] > 0.02)
    ):
        score += 1
        hits.append("complex_geometry")

    return score, hits


def classify_residual_clusters(cluster_features, global_stats, cfg):
    """
    Sample-optimized policy:
    - reject only clear structure
    - anything between floor and ceiling with object-like geometry becomes furniture
    """
    labels = {}

    for cid, feat in cluster_features.items():
        feat["furniture_subtype"] = _detect_furniture_subtype(feat, cfg)
        feat["structural_reasons"] = _evaluate_structural_rejection(feat, cfg)
        feat["dimensions_ok"] = _passes_dimension_ranges(feat, cfg)

        score, score_hits = _compute_furniture_score(feat, cfg)
        feat["furniture_score"] = int(score)
        feat["score_hits"] = score_hits

        between_floor_and_ceiling = (
            feat["z_min"] >= feat["floor_z"] - 0.12
            and feat["z_max"] <= feat["ceiling_z"] - cfg.FURNITURE_CEILING_CLEARANCE_MIN
        )

        simple_furniture = (
            not feat["structural_reasons"]
            and feat["dimensions_ok"]
            and between_floor_and_ceiling
            and feat["size"] >= cfg.MIN_FALLBACK_POINTS
            and (
                feat["floor_distance"] <= cfg.FURNITURE_FLOOR_DISTANCE_MAX
                or feat["wall_distance"] > cfg.WALL_PROTRUSION_MIN
            )
            and cfg.FURNITURE_MIN_HEIGHT_RATIO <= feat["height_ratio_ref"] <= cfg.FURNITURE_MAX_HEIGHT_RATIO
        )

        relaxed_furniture = (
            not feat["structural_reasons"]
            and feat["dimensions_ok"]
            and between_floor_and_ceiling
            and feat["size"] >= cfg.MIN_FALLBACK_POINTS
            and (
                feat["furniture_score"] >= cfg.FALLBACK_FURNITURE_SCORE
                or "locally_volumetric" in feat["score_hits"]
                or "complex_geometry" in feat["score_hits"]
                or "distributed_mass" in feat["score_hits"]
            )
        )

        if feat["structural_reasons"]:
            labels[cid] = "unknown"
            feat["decision_tier"] = "rejected_structure"
        elif simple_furniture:
            labels[cid] = "furniture"
            feat["decision_tier"] = "simple_geometry"
        elif relaxed_furniture:
            labels[cid] = "furniture"
            feat["decision_tier"] = "relaxed_geometry"
        else:
            labels[cid] = "unknown"
            feat["decision_tier"] = "unresolved"

        feat["final_label"] = labels[cid]

    return labels
