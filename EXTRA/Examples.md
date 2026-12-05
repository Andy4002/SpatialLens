# SpatialLens — Minimal Pipeline Examples

These self-contained snippets demonstrate the three building blocks behind the interactive explorer in `src/explorer.py`: loading a raw scan, preprocessing it, and clustering it with DBSCAN. Run them from the project root with the virtual environment active. For the full semantic pipeline, use `python src/main.py --no-visualize`.

---

## 1. Loading and visualizing a raw scan

```python 
import open3d as o3d
import os

INPUT_PATH = os.path.join("data", "SampleRoomScan.ply")

def main():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Loaded point cloud with {len(pcd.points)} points")
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    main()
``` 

<br>

---

## 2. Denoising and voxel downsampling

```python
import open3d as o3d
import os

INPUT_PATH = os.path.join("data", "SampleRoomScan.ply") #Path to Point Cloud File
PREPROCESSED_PATH = os.path.join("outputs", "preprocessed.ply")

def main():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Original points: {len(pcd.points)}")

    # Remove noise
    pcd_clean, ind = pcd.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0
    )
    print(f"After denoising: {len(pcd_clean.points)}")

    # Downsample
    pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.05)
    print(f"After downsampling: {len(pcd_down.points)}")

    os.makedirs("outputs", exist_ok=True)
    o3d.io.write_point_cloud(PREPROCESSED_PATH, pcd_down)
    print(f"Saved preprocessed cloud to: {PREPROCESSED_PATH}")

    o3d.visualization.draw_geometries([pcd_down])

if __name__ == "__main__":
    main()
```

<br>

---

## 3. DBSCAN clustering of the preprocessed cloud
```python
import open3d as o3d
import numpy as np
import os

INPUT_PATH = os.path.join("data", "SampleRoomScan.ply")
PREPROCESSED_PATH = os.path.join("outputs", "preprocessed.ply")
CLUSTERED_PATH = os.path.join("outputs", "clustered.ply")

def main():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Original points: {len(pcd.points)}")

    # Denoise
    pcd_clean, ind = pcd.remove_statistical_outlier(
        nb_neighbors=30,
        std_ratio=1.5
    )

    # Downsample
    pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.04)

    # Clustering
    labels = np.array(
        pcd_down.cluster_dbscan(
            eps=0.10,
            min_points=30,
            print_progress=True
        )
    )

    max_label = labels.max()
    noise_count = np.sum(labels == -1)

    print(f"Clusters found: {max_label + 1}")
    print(f"Noise points: {noise_count}")

    if max_label >= 0:
        colors = np.random.rand(max_label + 1, 3)
        cluster_colors = np.zeros((len(labels), 3))
        valid_mask = labels >= 0
        cluster_colors[valid_mask] = colors[labels[valid_mask]]
        cluster_colors[~valid_mask] = [0, 0, 0]
        pcd_down.colors = o3d.utility.Vector3dVector(cluster_colors)

    o3d.io.write_point_cloud(CLUSTERED_PATH, pcd_down)
    print(f"Saved clustered cloud to: {CLUSTERED_PATH}")

    o3d.visualization.draw_geometries([pcd_down])

if __name__ == "__main__":
    main()
```