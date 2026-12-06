import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d

import config as cfg
from features import compute_global_stats
from label_rules import (
    classify_planes,
    classify_residual_clusters,
    compute_residual_cluster_features,
)
from planes import extract_planes_iteratively, summarize_planes
from preprocess import downsample, estimate_normals, load_point_cloud, remove_noise
from segment import (
    cluster_residual_objects,
    filter_small_clusters,
    get_cluster_indices,
)
from visualize import (
    SEMANTIC_COLOR_TOLERANCE,
    SEMANTIC_COLORS,
    SEMANTIC_LABEL_IDS,
    color_full_scene,
    color_planes_only,
    color_residual_clusters,
    decode_semantic_colors,
)


def print_scene_stats(points, title="Scene Stats"):
    min_b = points.min(axis=0)
    max_b = points.max(axis=0)
    dims = max_b - min_b
    print(f"\n{title}")
    print("-" * 80)
    print(f"Points       : {len(points)}")
    print(f"Min bound    : {min_b}")
    print(f"Max bound    : {max_b}")
    print(f"Dimensions   : width={dims[0]:.3f}, depth={dims[1]:.3f}, height={dims[2]:.3f}")


def print_plane_labels(plane_segments, plane_labels):
    print("\nPlane Semantic Labels:")
    print("-" * 100)
    print(f"{'PID':<6}{'Size':<10}{'Horiz':<10}{'z_center':<12}{'Foot%':<10}{'Label':<12}")
    print("-" * 100)
    for seg in plane_segments:
        feat = seg["features"]
        print(
            f"{seg['plane_id']:<6}"
            f"{feat['size']:<10}"
            f"{feat['horizontal_score']:<10.2f}"
            f"{feat['z_center']:<12.2f}"
            f"{100 * feat['footprint_ratio']:<10.2f}"
            f"{plane_labels[seg['plane_id']]:<12}"
        )


def _fmt_distance(value):
    if not np.isfinite(value):
        return "n/a"
    return f"{value:.2f}"


def print_residual_summary(cluster_features, residual_labels, dbscan_labels):
    print("\nResidual Cluster Summary:")
    print("-" * 170)
    print(f"Noise points: {np.sum(dbscan_labels == -1)}")
    print(
        f"{'CID':<6}{'Size':<8}{'z_min':<8}{'z_max':<8}{'Hgt':<8}{'Floor':<8}"
        f"{'Foot%':<8}{'H/V/M':<18}{'Compact':<10}{'Wall':<8}{'Score':<7}"
        f"{'Tier':<18}{'Subtype':<16}{'Label':<12}"
    )
    print("-" * 170)
    for cid, feat in sorted(cluster_features.items(), key=lambda x: x[1]["size"], reverse=True):
        hvy = (
            f"{feat['horizontal_fraction']:.2f}/"
            f"{feat['vertical_fraction']:.2f}/"
            f"{feat['mixed_fraction']:.2f}"
        )
        print(
            f"{cid:<6}"
            f"{feat['size']:<8}"
            f"{feat['z_min']:<8.2f}"
            f"{feat['z_max']:<8.2f}"
            f"{feat['height']:<8.2f}"
            f"{feat['floor_distance']:<8.2f}"
            f"{100 * feat['footprint_ratio']:<8.2f}"
            f"{hvy:<18}"
            f"{feat['compactness']:<10.1f}"
            f"{_fmt_distance(feat['wall_distance']):<8}"
            f"{feat['furniture_score']:<7}"
            f"{feat['decision_tier']:<18}"
            f"{feat['furniture_subtype']:<16}"
            f"{residual_labels[cid]:<12}"
        )


def save_cluster_decision_log(cluster_features, path):
    fieldnames = [
        "cluster_id",
        "size",
        "z_min",
        "z_max",
        "z_center",
        "height",
        "width",
        "depth",
        "footprint",
        "volume_proxy",
        "horizontal_score",
        "horizontal_fraction",
        "vertical_fraction",
        "mixed_fraction",
        "floor_distance",
        "ceiling_distance",
        "wall_distance",
        "compactness",
        "height_ratio_ref",
        "footprint_ratio",
        "thin_dim",
        "mid_dim",
        "long_dim",
        "thin_to_long_ratio",
        "mid_to_long_ratio",
        "height_to_width_ratio",
        "height_to_depth_ratio",
        "width_to_depth_ratio",
        "mini_plane_count",
        "mini_horizontal_plane_count",
        "mini_vertical_plane_count",
        "has_horizontal_mini_plane",
        "has_vertical_mini_plane",
        "has_mixed_mini_planes",
        "furniture_subtype",
        "furniture_score",
        "decision_tier",
        "final_label",
        "dimensions_ok",
        "structural_reasons",
        "score_hits",
    ]

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for cid, feat in sorted(cluster_features.items()):
            row = {key: feat.get(key, "") for key in fieldnames}
            row["cluster_id"] = cid
            row["structural_reasons"] = ";".join(feat.get("structural_reasons", []))
            row["score_hits"] = ";".join(feat.get("score_hits", []))
            writer.writerow(row)


def build_scene_paths(scene_output_dir):
    return {
        "preprocessed": os.path.join(scene_output_dir, "preprocessed.ply"),
        "planes_only": os.path.join(scene_output_dir, "planes_only.ply"),
        "residual_clustered": os.path.join(scene_output_dir, "residual_clustered.ply"),
        "semantic": os.path.join(scene_output_dir, "semantic_labeled.ply"),
        "label_ids": os.path.join(scene_output_dir, "semantic_label_ids.npy"),
        "label_map": os.path.join(scene_output_dir, "label_map.json"),
        "cluster_log": os.path.join(scene_output_dir, "cluster_decisions.csv"),
    }


def process_scene(scene_path, visualize=False):
    scene_name = Path(scene_path).stem
    scene_output_dir = os.path.join(cfg.OUTPUT_DIR, scene_name)
    os.makedirs(scene_output_dir, exist_ok=True)
    paths = build_scene_paths(scene_output_dir)

    print(f"\n{'=' * 100}")
    print(f"Processing Scene: {scene_name}")
    print(f"Input Path      : {scene_path}")
    print(f"Output Folder   : {scene_output_dir}")
    print(f"{'=' * 100}")

    pcd = load_point_cloud(scene_path)
    print(f"Loaded point cloud with {len(pcd.points)} points")
    print_scene_stats(np.asarray(pcd.points), "Raw Scene Stats")

    pcd = remove_noise(
        pcd,
        nb_neighbors=cfg.OUTLIER_NB_NEIGHBORS,
        std_ratio=cfg.OUTLIER_STD_RATIO,
    )
    print(f"After denoising: {len(pcd.points)} points")

    pcd = downsample(pcd, voxel_size=cfg.VOXEL_SIZE)
    print(f"After downsampling: {len(pcd.points)} points")
    o3d.io.write_point_cloud(paths["preprocessed"], pcd)
    print(f"Saved preprocessed cloud to {paths['preprocessed']}")

    pcd = estimate_normals(
        pcd,
        radius=cfg.NORMAL_RADIUS,
        max_nn=cfg.NORMAL_MAX_NN,
    )

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    global_stats = compute_global_stats(points)

    plane_segments, residual_pcd, residual_original_indices = extract_planes_iteratively(
        pcd,
        global_stats=global_stats,
        max_planes=cfg.MAX_PLANES,
        distance_threshold=cfg.PLANE_DISTANCE_THRESHOLD,
        ransac_n=cfg.PLANE_RANSAC_N,
        num_iterations=cfg.PLANE_NUM_ITERATIONS,
        min_plane_size=cfg.MIN_PLANE_SIZE,
    )

    print(f"\nPlanes extracted: {len(plane_segments)}")
    summarize_planes(plane_segments)

    plane_labels = classify_planes(plane_segments, global_stats, cfg)
    print_plane_labels(plane_segments, plane_labels)

    planes_only_colored = color_planes_only(pcd, plane_segments, plane_labels)
    o3d.io.write_point_cloud(paths["planes_only"], planes_only_colored)
    print(f"Saved plane-only semantic cloud to {paths['planes_only']}")

    print(f"\nResidual points after plane removal: {len(residual_pcd.points)}")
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
    print(f"Residual clusters after filtering: {len(residual_clusters)}")

    residual_cluster_features = compute_residual_cluster_features(
        points,
        normals,
        residual_original_indices,
        residual_clusters,
        global_stats,
        plane_segments=plane_segments,
        plane_labels=plane_labels,
        cfg=cfg,
    )
    residual_labels = classify_residual_clusters(
        residual_cluster_features,
        global_stats,
        cfg,
    )
    print_residual_summary(residual_cluster_features, residual_labels, residual_dbscan_labels)

    save_cluster_decision_log(residual_cluster_features, paths["cluster_log"])
    print(f"Saved cluster decision log to {paths['cluster_log']}")

    residual_clustered_vis = color_residual_clusters(
        residual_pcd,
        residual_labels,
        residual_clusters,
        residual_dbscan_labels,
    )
    o3d.io.write_point_cloud(paths["residual_clustered"], residual_clustered_vis)
    print(f"Saved residual clustered cloud to {paths['residual_clustered']}")

    full_semantic = color_full_scene(
        pcd,
        plane_segments,
        plane_labels,
        residual_original_indices,
        residual_clusters,
        residual_labels,
        residual_dbscan_labels,
    )

    # Decode the in-memory colors used for the PLY export to avoid byte-rounding drift.
    label_ids = decode_semantic_colors(
        np.asarray(full_semantic.colors), tol=SEMANTIC_COLOR_TOLERANCE
    )
    np.save(paths["label_ids"], label_ids)
    print(f"Saved semantic label IDs to {paths['label_ids']}")

    label_map = {
        "id_to_name": {str(label_id): name for name, label_id in SEMANTIC_LABEL_IDS.items()},
        "name_to_id": dict(SEMANTIC_LABEL_IDS),
        "colors": {name: list(color) for name, color in SEMANTIC_COLORS.items()},
        "tolerance": SEMANTIC_COLOR_TOLERANCE,
    }
    with open(paths["label_map"], "w", encoding="utf-8") as handle:
        json.dump(label_map, handle, indent=2)
    print(f"Saved label map to {paths['label_map']}")

    o3d.io.write_point_cloud(paths["semantic"], full_semantic)
    print(f"Saved final semantic labeled cloud to {paths['semantic']}")

    summary = {
        "scene": scene_name,
        "planes": len(plane_segments),
        "walls": sum(1 for label in plane_labels.values() if label == "wall"),
        "floor": sum(1 for label in plane_labels.values() if label == "floor"),
        "ceiling": sum(1 for label in plane_labels.values() if label == "ceiling"),
        "residual_clusters": len(residual_clusters),
        "furniture_clusters": sum(1 for label in residual_labels.values() if label == "furniture"),
        "unknown_clusters": sum(1 for label in residual_labels.values() if label == "unknown"),
        "noise_points": int(np.sum(residual_dbscan_labels == -1)),
        "label_ids_file": paths["label_ids"],
        "label_map_file": paths["label_map"],
        "output_dir": scene_output_dir,
    }

    print("\nScene Validation Summary:")
    print("-" * 80)
    for key, value in summary.items():
        print(f"{key:<20}: {value}")

    if visualize:
        o3d.visualization.draw_geometries([full_semantic])

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Indoor semantic segmentation pipeline with smarter furniture rules.")
    parser.add_argument(
        "--scene",
        action="append",
        default=[],
        help="Path to a .ply scene. Repeat the flag to run multiple scenes.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open the final semantic point cloud in an Open3D viewer.",
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip the Open3D viewer even if visualization is enabled by default.",
    )
    parser.add_argument(
        "--validate-all",
        action="store_true",
        help="Run the pipeline on all configured validation scenes instead of just the default input scene.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.scene:
        scene_paths = args.scene
    elif args.validate_all:
        scene_paths = cfg.VALIDATION_INPUT_PATHS
    else:
        scene_paths = [cfg.INPUT_PATH]

    visualize = (cfg.ENABLE_VISUALIZATION or args.visualize) and not args.no_visualize

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    summaries = []
    for scene_path in scene_paths:
        summaries.append(process_scene(scene_path, visualize=visualize))

    print(f"\n{'=' * 100}")
    print("Cross-Scene Validation Summary")
    print(f"{'=' * 100}")
    for summary in summaries:
        print(
            f"{summary['scene']:<18}"
            f"floor={summary['floor']:<3}"
            f"ceiling={summary['ceiling']:<3}"
            f"walls={summary['walls']:<3}"
            f"residual={summary['residual_clusters']:<4}"
            f"furniture={summary['furniture_clusters']:<4}"
            f"unknown={summary['unknown_clusters']:<4}"
            f"noise={summary['noise_points']:<6}"
        )


if __name__ == "__main__":
    main()
