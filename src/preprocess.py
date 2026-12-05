import open3d as o3d


def load_point_cloud(path):
    pcd = o3d.io.read_point_cloud(path)
    if pcd.is_empty():
        raise ValueError(f"Failed to load point cloud or file is empty: {path}")
    return pcd


def remove_noise(pcd, nb_neighbors=20, std_ratio=2.0):
    cleaned_pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )
    return cleaned_pcd


def downsample(pcd, voxel_size=0.03):
    return pcd.voxel_down_sample(voxel_size=voxel_size)


def estimate_normals(pcd, radius=0.15, max_nn=50):
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius,
            max_nn=max_nn
        )
    )
    return pcd