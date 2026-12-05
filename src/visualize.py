import numpy as np
import open3d as o3d


SEMANTIC_COLORS = {
    "floor": [0.0, 1.0, 0.0],       # green
    "ceiling": [1.0, 0.0, 0.0],     # red
    "wall": [0.0, 0.0, 1.0],        # blue
    "furniture": [1.0, 1.0, 0.0],   # yellow
    "unknown": [0.5, 0.5, 0.5],     # gray
    "noise": [0.0, 0.0, 0.0],       # black
}


def color_planes_only(pcd, plane_segments, plane_labels):
    colors = np.full((len(pcd.points), 3), SEMANTIC_COLORS["unknown"], dtype=float)

    for seg in plane_segments:
        pid = seg["plane_id"]
        label = plane_labels.get(pid, "unknown")
        colors[seg["indices"]] = SEMANTIC_COLORS[label]

    out = o3d.geometry.PointCloud(pcd)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out


def color_residual_clusters(residual_pcd, residual_labels, residual_clusters, dbscan_labels):
    colors = np.full((len(residual_pcd.points), 3), SEMANTIC_COLORS["unknown"], dtype=float)
    colors[dbscan_labels == -1] = SEMANTIC_COLORS["noise"]

    for cid, idx in residual_clusters.items():
        label = residual_labels.get(cid, "unknown")
        colors[idx] = SEMANTIC_COLORS[label]

    out = o3d.geometry.PointCloud(residual_pcd)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out


def color_full_scene(
    full_pcd,
    plane_segments,
    plane_labels,
    residual_original_indices,
    residual_clusters,
    residual_labels,
    residual_dbscan_labels,
):
    colors = np.full((len(full_pcd.points), 3), SEMANTIC_COLORS["unknown"], dtype=float)

    # Color planes
    for seg in plane_segments:
        pid = seg["plane_id"]
        label = plane_labels.get(pid, "unknown")
        colors[seg["indices"]] = SEMANTIC_COLORS[label]

    # Start residual as noise/unknown/furniture
    colors[residual_original_indices[residual_dbscan_labels == -1]] = SEMANTIC_COLORS["noise"]

    for cid, local_indices in residual_clusters.items():
        original_indices = residual_original_indices[local_indices]
        label = residual_labels.get(cid, "unknown")
        colors[original_indices] = SEMANTIC_COLORS[label]

    out = o3d.geometry.PointCloud(full_pcd)
    out.colors = o3d.utility.Vector3dVector(colors)
    return out
