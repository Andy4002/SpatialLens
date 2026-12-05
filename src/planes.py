import numpy as np
import open3d as o3d

from features import compute_indices_features


def extract_planes_iteratively(
    pcd,
    global_stats,
    max_planes=12,
    distance_threshold=0.03,
    ransac_n=3,
    num_iterations=1200,
    min_plane_size=600,
):
    """
    Iteratively segments dominant planes from the point cloud.
    Returns:
        plane_segments: list of dicts
        residual_pcd: point cloud after removing plane inliers
        residual_indices_original: indices of residual points in original downsampled cloud
    """
    working_pcd = o3d.geometry.PointCloud(pcd)
    all_points = np.asarray(pcd.points)
    all_normals = np.asarray(pcd.normals)

    residual_indices_original = np.arange(len(all_points))
    plane_segments = []

    for plane_id in range(max_planes):
        if len(working_pcd.points) < min_plane_size:
            break

        plane_model, inliers_local = working_pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )

        if len(inliers_local) < min_plane_size:
            break

        inliers_local = np.asarray(inliers_local, dtype=int)
        inliers_original = residual_indices_original[inliers_local]

        feat = compute_indices_features(
            all_points,
            all_normals,
            inliers_original,
            global_stats,
        )

        a, b, c, d = plane_model
        plane_segments.append({
            "plane_id": plane_id,
            "plane_model": plane_model,
            "indices": inliers_original,
            "features": feat,
        })

        keep_mask = np.ones(len(residual_indices_original), dtype=bool)
        keep_mask[inliers_local] = False

        residual_indices_original = residual_indices_original[keep_mask]
        working_pcd = working_pcd.select_by_index(inliers_local.tolist(), invert=True)

    residual_pcd = pcd.select_by_index(residual_indices_original.tolist())
    return plane_segments, residual_pcd, residual_indices_original


def summarize_planes(plane_segments):
    print("\nExtracted Planes:")
    print("-" * 120)
    print(
        f"{'PID':<6}{'Size':<10}{'z_min':<10}{'z_max':<10}"
        f"{'Height':<10}{'Horiz':<10}{'Foot%':<10}{'Type?':<10}"
    )
    print("-" * 120)

    for seg in plane_segments:
        feat = seg["features"]
        rough_type = "horizontal" if feat["horizontal_score"] > 0.75 else (
            "vertical" if feat["horizontal_score"] < 0.35 else "mixed"
        )
        print(
            f"{seg['plane_id']:<6}"
            f"{feat['size']:<10}"
            f"{feat['z_min']:<10.2f}"
            f"{feat['z_max']:<10.2f}"
            f"{feat['height']:<10.2f}"
            f"{feat['horizontal_score']:<10.2f}"
            f"{100*feat['footprint_ratio']:<10.2f}"
            f"{rough_type:<10}"
        )