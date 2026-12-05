import numpy as np


def compute_global_stats(points):
    min_bound = points.min(axis=0)
    max_bound = points.max(axis=0)
    dims = max_bound - min_bound
    scene_width = float(dims[0])
    scene_depth = float(dims[1])
    scene_height = float(dims[2])
    scene_floor_area = max(scene_width * scene_depth, 1e-8)
    scene_volume = max(scene_floor_area * scene_height, 1e-8)

    return {
        "global_min": min_bound,
        "global_max": max_bound,
        "global_z_min": float(min_bound[2]),
        "global_z_max": float(max_bound[2]),
        "scene_width": scene_width,
        "scene_depth": scene_depth,
        "scene_height": scene_height,
        "scene_floor_area": scene_floor_area,
        "scene_volume": scene_volume,
    }


def compute_indices_features(points, normals, indices, global_stats):
    pts = points[indices]
    nrm = normals[indices]

    min_bound = pts.min(axis=0)
    max_bound = pts.max(axis=0)
    centroid = pts.mean(axis=0)
    dims = max_bound - min_bound

    mean_normal = np.mean(nrm, axis=0)
    norm = np.linalg.norm(mean_normal)
    if norm > 1e-8:
        mean_normal = mean_normal / norm

    abs_nz = np.abs(nrm[:, 2])
    horizontal_score = float(np.mean(abs_nz))
    vertical_score = float(1.0 - horizontal_score)

    horizontal_fraction = float(np.mean(abs_nz >= 0.75))
    vertical_fraction = float(np.mean(abs_nz <= 0.25))
    mixed_fraction = float(
        1.0 - horizontal_fraction - vertical_fraction
    )

    width = float(dims[0])
    depth = float(dims[1])
    height = float(dims[2])
    footprint = max(width * depth, 1e-8)
    volume_proxy = max(footprint * max(height, 1e-6), 1e-8)
    vertical_face_area = height * max(width, depth)
    compactness = float(len(indices) / volume_proxy)

    sorted_dims = np.sort(np.array([width, depth, height], dtype=float))
    thin_dim, mid_dim, long_dim = [float(v) for v in sorted_dims]

    scene_height = max(global_stats["scene_height"], 1e-8)
    scene_floor_area = max(global_stats["scene_floor_area"], 1e-8)
    scene_volume = max(global_stats["scene_volume"], 1e-8)

    return {
        "size": int(len(indices)),
        "indices": indices,
        "centroid": centroid,
        "min_bound": min_bound,
        "max_bound": max_bound,
        "dims": dims,
        "width": width,
        "depth": depth,
        "height": height,
        "z_min": float(min_bound[2]),
        "z_max": float(max_bound[2]),
        "z_center": float(centroid[2]),
        "mean_normal": mean_normal,
        "horizontal_score": horizontal_score,
        "vertical_score": vertical_score,
        "horizontal_fraction": horizontal_fraction,
        "vertical_fraction": vertical_fraction,
        "mixed_fraction": mixed_fraction,
        "footprint": float(footprint),
        "volume_proxy": float(volume_proxy),
        "vertical_face_area": float(vertical_face_area),
        "compactness": compactness,
        "height_ratio": float(height / scene_height),
        "footprint_ratio": float(footprint / scene_floor_area),
        "volume_ratio": float(volume_proxy / scene_volume),
        "sorted_dims": sorted_dims,
        "thin_dim": thin_dim,
        "mid_dim": mid_dim,
        "long_dim": long_dim,
        "thin_to_long_ratio": float(thin_dim / max(long_dim, 1e-8)),
        "mid_to_long_ratio": float(mid_dim / max(long_dim, 1e-8)),
        "height_to_width_ratio": float(height / max(width, 1e-8)),
        "height_to_depth_ratio": float(height / max(depth, 1e-8)),
        "width_to_depth_ratio": float(width / max(depth, 1e-8)),
    }
