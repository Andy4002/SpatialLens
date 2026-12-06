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

SEMANTIC_LABEL_IDS = {
    name: i
    for i, name in enumerate(("floor", "ceiling", "wall", "furniture", "unknown", "noise"))
}
SEMANTIC_COLOR_TOLERANCE = 0.02


def decode_semantic_colors(colors, tol=SEMANTIC_COLOR_TOLERANCE):
    """Map RGB colors to the nearest semantic label ID.

    Accepts float colors in [0, 1] or byte colors in [0, 255].
    """
    values = np.asarray(colors, dtype=np.float64)
    if values.size == 0:
        return np.zeros(0, dtype=np.uint8)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"Expected colors with shape (N, 3), got {values.shape}")

    # PLY files often store colors as bytes, so 0.5 may read back as 0.50196.
    if values.max() > 1.0:
        values = values / 255.0

    palette = np.zeros((len(SEMANTIC_LABEL_IDS), 3), dtype=np.float64)
    for name, label_id in SEMANTIC_LABEL_IDS.items():
        palette[label_id] = SEMANTIC_COLORS[name]

    distances = np.linalg.norm(values[:, None, :] - palette[None, :, :], axis=2)
    label_ids = np.argmin(distances, axis=1)
    nearest = distances[np.arange(len(values)), label_ids]
    bad = np.flatnonzero(nearest > tol)
    if bad.size:
        idx = int(bad[0])
        raise ValueError(
            f"Color at index {idx} {values[idx].tolist()} does not match any semantic color "
            f"(nearest distance {nearest[idx]:.4f} exceeds tol {tol})"
        )

    return label_ids.astype(np.uint8)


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
