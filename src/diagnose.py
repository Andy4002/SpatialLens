import os
import numpy as np
import open3d as o3d

import config as cfg
from preprocess import load_point_cloud, remove_noise, downsample, estimate_normals
from features import compute_global_stats
from planes import extract_planes_iteratively, summarize_planes
from segment import cluster_residual_objects, get_cluster_indices, filter_small_clusters
from label_rules import classify_planes, compute_residual_cluster_features, classify_residual_clusters


DEBUG_DIR = "outputs_debug"


def print_header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def scene_stats(pcd, name="Point Cloud"):
    points = np.asarray(pcd.points)
    min_bound = points.min(axis=0)
    max_bound = points.max(axis=0)
    dims = max_bound - min_bound

    print_header(f"{name} Stats")
    print(f"Total points         : {len(points)}")
    print(f"Min bound            : {min_bound}")
    print(f"Max bound            : {max_bound}")
    print(f"Scene dimensions     : width={dims[0]:.3f}, depth={dims[1]:.3f}, height={dims[2]:.3f}")
    print(f"Z range              : {min_bound[2]:.3f} to {max_bound[2]:.3f}")


def analyze_normals(pcd):
    normals = np.asarray(pcd.normals)
    abs_nz = np.abs(normals[:, 2])

    horizontal_like = np.sum(abs_nz > 0.8)
    vertical_like = np.sum(abs_nz < 0.3)
    mixed_like = len(abs_nz) - horizontal_like - vertical_like

    print_header("Normal Orientation Analysis")
    print(f"Total normals         : {len(normals)}")
    print(f"Mean |normal_z|       : {abs_nz.mean():.4f}")
    print(f"Horizontal-like (>0.8): {horizontal_like} ({100.0 * horizontal_like / len(abs_nz):.2f}%)")
    print(f"Vertical-like   (<0.3): {vertical_like} ({100.0 * vertical_like / len(abs_nz):.2f}%)")
    print(f"Mixed            else : {mixed_like} ({100.0 * mixed_like / len(abs_nz):.2f}%)")


def print_plane_semantics(plane_segments, plane_labels):
    print_header("Plane Semantic Analysis")
    print(f"{'PID':<6}{'Size':<10}{'z_center':<12}{'Height':<10}{'Horiz':<10}{'Foot%':<10}{'Label':<12}")
    print("-" * 100)
    for seg in plane_segments:
        feat = seg["features"]
        print(
            f"{seg['plane_id']:<6}"
            f"{feat['size']:<10}"
            f"{feat['z_center']:<12.2f}"
            f"{feat['height']:<10.2f}"
            f"{feat['horizontal_score']:<10.2f}"
            f"{100*feat['footprint_ratio']:<10.2f}"
            f"{plane_labels[seg['plane_id']]:<12}"
        )


def print_residual_analysis(cluster_features, residual_labels, dbscan_labels):
    print_header("Residual Cluster Analysis")
    print(f"Residual noise points : {np.sum(dbscan_labels == -1)}")
    print(f"{'CID':<6}{'Size':<10}{'z_min':<10}{'z_max':<10}{'Height':<10}{'Horiz':<10}{'Foot%':<10}{'Label':<12}")
    print("-" * 110)

    for cid, feat in sorted(cluster_features.items(), key=lambda x: x[1]["size"], reverse=True):
        print(
            f"{cid:<6}"
            f"{feat['size']:<10}"
            f"{feat['z_min']:<10.2f}"
            f"{feat['z_max']:<10.2f}"
            f"{feat['height']:<10.2f}"
            f"{feat['horizontal_score']:<10.2f}"
            f"{100*feat['footprint_ratio']:<10.2f}"
            f"{residual_labels[cid]:<12}"
        )


def main():
    os.makedirs(DEBUG_DIR, exist_ok=True)

    raw = load_point_cloud(cfg.INPUT_PATH)
    scene_stats(raw, "Raw Point Cloud")

    cleaned = remove_noise(
        raw,
        nb_neighbors=cfg.OUTLIER_NB_NEIGHBORS,
        std_ratio=cfg.OUTLIER_STD_RATIO,
    )
    scene_stats(cleaned, "After Denoising")

    down = downsample(cleaned, voxel_size=cfg.VOXEL_SIZE)
    scene_stats(down, "After Downsampling")

    cleaned_path = os.path.join(DEBUG_DIR, "cleaned.ply")
    down_path = os.path.join(DEBUG_DIR, "downsampled.ply")
    o3d.io.write_point_cloud(cleaned_path, cleaned)
    o3d.io.write_point_cloud(down_path, down)

    down = estimate_normals(
        down,
        radius=cfg.NORMAL_RADIUS,
        max_nn=cfg.NORMAL_MAX_NN,
    )
    analyze_normals(down)

    points = np.asarray(down.points)
    normals = np.asarray(down.normals)
    global_stats = compute_global_stats(points)

    plane_segments, residual_pcd, residual_original_indices = extract_planes_iteratively(
        down,
        global_stats=global_stats,
        max_planes=cfg.MAX_PLANES,
        distance_threshold=cfg.PLANE_DISTANCE_THRESHOLD,
        ransac_n=cfg.PLANE_RANSAC_N,
        num_iterations=cfg.PLANE_NUM_ITERATIONS,
        min_plane_size=cfg.MIN_PLANE_SIZE,
    )

    print_header("Plane Extraction")
    print(f"Planes extracted      : {len(plane_segments)}")
    print(f"Residual points       : {len(residual_pcd.points)}")
    summarize_planes(plane_segments)

    plane_labels = classify_planes(plane_segments, global_stats, cfg)
    print_plane_semantics(plane_segments, plane_labels)

    residual_dbscan_labels = cluster_residual_objects(
        residual_pcd,
        eps=cfg.OBJECT_DBSCAN_EPS,
        min_points=cfg.OBJECT_DBSCAN_MIN_POINTS,
    )
    residual_clusters = get_cluster_indices(residual_dbscan_labels)
    residual_clusters = filter_small_clusters(
        residual_clusters,
        min_cluster_size=cfg.MIN_OBJECT_CLUSTER_SIZE,
    )

    residual_cluster_features = compute_residual_cluster_features(
        points,
        normals,
        residual_original_indices,
        residual_clusters,
        global_stats,
    )
    residual_labels = classify_residual_clusters(
        residual_cluster_features,
        global_stats,
        cfg,
    )
    print_residual_analysis(residual_cluster_features, residual_labels, residual_dbscan_labels)

    print_header("Diagnosis Hints")
    print("1. If no large horizontal plane is labeled floor, lower MIN_PLANE_SIZE or PLANE_DISTANCE_THRESHOLD slightly.")
    print("2. If too many planes are tiny fragments, increase MIN_PLANE_SIZE or voxel size slightly.")
    print("3. If residual clusters are still huge and merged, reduce OBJECT_DBSCAN_EPS.")
    print("4. If residual clusters become too noisy, increase OBJECT_DBSCAN_EPS or lower OBJECT_DBSCAN_MIN_POINTS slightly.")
    print("5. This pipeline should generalize better than whole-scene DBSCAN because planes are extracted first.")


if __name__ == "__main__":
    main()