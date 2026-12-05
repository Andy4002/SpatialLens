#!/usr/bin/env python3
"""
Generate a 2D top-down map by projecting residual clusters onto the ground plane.

This script reuses the existing pipeline modules in `src/`:
- preprocessing
- plane extraction
- residual clustering

The output is a simple XY projection that helps visualize where clustered objects
sit in the room from a bird's-eye view.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config as cfg  # noqa: E402
from features import compute_global_stats  # noqa: E402
from planes import extract_planes_iteratively  # noqa: E402
from preprocess import downsample, estimate_normals, load_point_cloud, remove_noise  # noqa: E402
from segment import cluster_residual_objects, filter_small_clusters, get_cluster_indices  # noqa: E402


def _default_scene() -> str:
    return str(ROOT / cfg.INPUT_PATH)


def _default_output(scene_path: Path) -> str:
    output_dir = ROOT / "EXTRA" / "top_down_maps"
    return str(output_dir / f"{scene_path.stem}_top_down_map.png")


def build_top_down_clusters(scene_path: str):
    pcd = load_point_cloud(scene_path)
    pcd = remove_noise(
        pcd,
        nb_neighbors=cfg.OUTLIER_NB_NEIGHBORS,
        std_ratio=cfg.OUTLIER_STD_RATIO,
    )
    pcd = downsample(pcd, voxel_size=cfg.VOXEL_SIZE)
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

    return {
        "points": points,
        "normals": normals,
        "plane_segments": plane_segments,
        "residual_original_indices": residual_original_indices,
        "residual_clusters": residual_clusters,
    }


def render_top_down_map(data, output_path: str, scene_title: str, show: bool = True):
    points = data["points"]
    residual_original_indices = data["residual_original_indices"]
    residual_clusters = data["residual_clusters"]

    fig, ax = plt.subplots(figsize=(10, 8))

    # Background: all processed points in very light gray.
    ax.scatter(points[:, 0], points[:, 1], s=1, c="#d9d9d9", alpha=0.25, linewidths=0)

    if residual_clusters:
        cmap = plt.get_cmap("tab20", max(1, len(residual_clusters)))
        for plot_idx, (cluster_id, local_indices) in enumerate(sorted(residual_clusters.items())):
            original_indices = residual_original_indices[local_indices]
            cluster_points = points[original_indices]
            color = cmap(plot_idx)

            ax.scatter(
                cluster_points[:, 0],
                cluster_points[:, 1],
                s=6,
                color=color,
                alpha=0.8,
                linewidths=0,
            )

            min_xy = cluster_points[:, :2].min(axis=0)
            max_xy = cluster_points[:, :2].max(axis=0)
            centroid = cluster_points[:, :2].mean(axis=0)

            rect = Rectangle(
                (min_xy[0], min_xy[1]),
                max_xy[0] - min_xy[0],
                max_xy[1] - min_xy[1],
                fill=False,
                edgecolor=color,
                linewidth=1.5,
                alpha=0.9,
            )
            ax.add_patch(rect)
            ax.text(
                centroid[0],
                centroid[1],
                f"C{cluster_id}",
                fontsize=8,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
            )

    ax.set_title(f"Top-Down Cluster Map: {scene_title}")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=220)

    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a 2D top-down map by projecting residual clusters onto the ground plane."
    )
    parser.add_argument(
        "--scene",
        default=_default_scene(),
        help="Path to the source .ply scene. Defaults to the configured input scene.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to the output PNG file. Defaults to EXTRA/top_down_maps/<scene_stem>_top_down_map.png.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the map without opening the matplotlib window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scene_path = Path(args.scene).resolve()
    output_path = args.output or _default_output(scene_path)

    data = build_top_down_clusters(str(scene_path))
    show = not args.no_show
    render_top_down_map(data, output_path, scene_path.stem, show=show)

    print(f"Top-down map saved to: {Path(output_path).resolve()}")
    print(f"Clusters projected: {len(data['residual_clusters'])}")
    if show:
        print("Matplotlib viewer opened for interactive preview.")
    else:
        print("Preview window skipped because --no-show was used.")


if __name__ == "__main__":
    main()
