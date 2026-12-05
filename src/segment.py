import numpy as np


def cluster_residual_objects(pcd, eps=0.10, min_points=20, print_progress=False):
    labels = np.array(
        pcd.cluster_dbscan(
            eps=eps,
            min_points=min_points,
            print_progress=print_progress
        )
    )
    return labels


def get_cluster_indices(labels):
    clusters = {}
    for label in np.unique(labels):
        if label == -1:
            continue
        clusters[int(label)] = np.where(labels == label)[0]
    return clusters


def filter_small_clusters(clusters, min_cluster_size=80):
    filtered = {}
    for cid, idx in clusters.items():
        if len(idx) >= min_cluster_size:
            filtered[cid] = idx
    return filtered


def _axis_gap(min_a, max_a, min_b, max_b):
    if max_a < min_b:
        return float(min_b - max_a)
    if max_b < min_a:
        return float(min_a - max_b)
    return 0.0


def merge_nearby_clusters(
    clusters,
    points,
    horizontal_gap=0.22,
    vertical_gap=0.30,
    floor_gap=0.18,
    centroid_gap=0.75,
    floor_z=None,
    max_cluster_height=None,
    max_cluster_footprint=None,
    max_floor_distance=None,
):
    if not clusters:
        return {}

    cluster_items = []
    for cid, idx in clusters.items():
        pts = points[idx]
        min_b = pts.min(axis=0)
        max_b = pts.max(axis=0)
        centroid = pts.mean(axis=0)
        cluster_items.append({
            "cid": cid,
            "idx": idx,
            "min": min_b,
            "max": max_b,
            "centroid": centroid,
            "height": float(max_b[2] - min_b[2]),
            "footprint": float(max(0.0, (max_b[0] - min_b[0]) * (max_b[1] - min_b[1]))),
        })

    parent = list(range(len(cluster_items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(cluster_items)):
        a = cluster_items[i]
        for j in range(i + 1, len(cluster_items)):
            b = cluster_items[j]

            xy_gap = max(
                _axis_gap(a["min"][0], a["max"][0], b["min"][0], b["max"][0]),
                _axis_gap(a["min"][1], a["max"][1], b["min"][1], b["max"][1]),
            )
            z_gap = _axis_gap(a["min"][2], a["max"][2], b["min"][2], b["max"][2])
            floor_delta = abs(a["min"][2] - b["min"][2])
            centroid_dist = float(np.linalg.norm(a["centroid"] - b["centroid"]))

            if floor_z is not None and max_floor_distance is not None:
                a_floor_supported = (a["min"][2] - floor_z) <= max_floor_distance
                b_floor_supported = (b["min"][2] - floor_z) <= max_floor_distance
                if not (a_floor_supported and b_floor_supported):
                    continue

            if max_cluster_height is not None:
                if a["height"] > max_cluster_height or b["height"] > max_cluster_height:
                    continue

            if max_cluster_footprint is not None:
                if a["footprint"] > max_cluster_footprint or b["footprint"] > max_cluster_footprint:
                    continue

            if (
                xy_gap <= horizontal_gap
                and z_gap <= vertical_gap
                and floor_delta <= floor_gap
                and centroid_dist <= centroid_gap
            ):
                union(i, j)

    merged = {}
    for i, item in enumerate(cluster_items):
        root = find(i)
        merged.setdefault(root, []).append(item["idx"])

    out = {}
    for new_cid, parts in enumerate(merged.values()):
        out[new_cid] = np.unique(np.concatenate(parts))

    return out


def refine_clusters_by_geometry(
    clusters,
    points,
    split_eps=0.08,
    split_min_points=12,
    min_cluster_size=24,
    trigger_size=2500,
    trigger_footprint=2.20,
    trigger_height=1.80,
    max_depth=2,
):
    if not clusters:
        return {}

    def should_split(idx):
        pts = points[idx]
        min_b = pts.min(axis=0)
        max_b = pts.max(axis=0)
        dims = max_b - min_b
        footprint = float(max(0.0, dims[0] * dims[1]))
        height = float(dims[2])
        return (
            len(idx) >= trigger_size
            or footprint >= trigger_footprint
            or height >= trigger_height
        )

    pending = [(np.asarray(idx, dtype=int), 0) for idx in clusters.values()]
    refined = []

    while pending:
        idx, depth = pending.pop(0)

        if depth >= max_depth or not should_split(idx):
            refined.append(np.unique(idx))
            continue

        pts = points[idx]
        if len(pts) < split_min_points:
            refined.append(np.unique(idx))
            continue

        # Re-cluster only the oversized blob with a tighter radius to recover object parts.
        labels = np.full(len(idx), -1, dtype=int)
        visited = np.zeros(len(idx), dtype=bool)
        cluster_id = 0

        for seed in range(len(idx)):
            if visited[seed]:
                continue
            visited[seed] = True

            distances = np.linalg.norm(pts - pts[seed], axis=1)
            neighbors = np.where(distances <= split_eps)[0]
            if len(neighbors) < split_min_points:
                continue

            labels[seed] = cluster_id
            queue = list(neighbors)

            while queue:
                current = queue.pop()
                if not visited[current]:
                    visited[current] = True
                    current_distances = np.linalg.norm(pts - pts[current], axis=1)
                    current_neighbors = np.where(current_distances <= split_eps)[0]
                    if len(current_neighbors) >= split_min_points:
                        queue.extend(current_neighbors.tolist())

                if labels[current] == -1:
                    labels[current] = cluster_id

            cluster_id += 1

        child_clusters = []
        for child_id in np.unique(labels):
            if child_id == -1:
                continue
            child_idx = idx[labels == child_id]
            if len(child_idx) >= min_cluster_size:
                child_clusters.append(np.unique(child_idx))

        # Keep the original blob if reclustering does not meaningfully separate it.
        if len(child_clusters) <= 1:
            refined.append(np.unique(idx))
            continue

        covered_points = sum(len(child) for child in child_clusters)
        if covered_points < 0.45 * len(idx):
            refined.append(np.unique(idx))
            continue

        for child_idx in child_clusters:
            pending.append((child_idx, depth + 1))

    out = {}
    for new_cid, idx in enumerate(refined):
        out[new_cid] = np.unique(idx)
    return out
