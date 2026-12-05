
import os
import tkinter as tk

import numpy as np
import open3d as o3d

INPUT_PATH = os.path.join("data", "SampleRoomScan.ply")  #Add Path of appropriate ply file
PREPROCESSED_PATH = os.path.join("outputs", "preprocessed.ply")
CLUSTERED_PATH = os.path.join("outputs", "clustered.ply")

# Code for RAW Point Cloud Data Loading without Pre-Processing for Visualization
def run_raw():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Loaded point cloud with {len(pcd.points)} points")
    o3d.visualization.draw_geometries([pcd])

# Code for Pre-Processing Loaded data using Voxel Downsampling
def run_preprocessing():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Original points: {len(pcd.points)}")

    pcd_clean, _ = pcd.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0
    )
    print(f"After denoising: {len(pcd_clean.points)}")

    pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.05)
    print(f"After downsampling: {len(pcd_down.points)}")

    os.makedirs("outputs", exist_ok=True)
    o3d.io.write_point_cloud(PREPROCESSED_PATH, pcd_down)
    print(f"Saved preprocessed cloud to: {PREPROCESSED_PATH}")

    o3d.visualization.draw_geometries([pcd_down])

# Code for Adding DBSCAN Clustering to the Pre-Processed Data
def run_clustering():
    pcd = o3d.io.read_point_cloud(INPUT_PATH)

    if pcd.is_empty():
        print("Failed to load point cloud or file is empty.")
        return

    print(f"Original points: {len(pcd.points)}")

    pcd_clean, _ = pcd.remove_statistical_outlier(
        nb_neighbors=30,
        std_ratio=1.5
    )

    pcd_down = pcd_clean.voxel_down_sample(voxel_size=0.04)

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

    os.makedirs("outputs", exist_ok=True)
    o3d.io.write_point_cloud(CLUSTERED_PATH, pcd_down)
    print(f"Saved clustered cloud to: {CLUSTERED_PATH}")

    o3d.visualization.draw_geometries([pcd_down])


def run_selected_option():
    option = selected_option.get()

    if option == "raw":
        run_raw()
    elif option == "preprocess":
        run_preprocessing()
    elif option == "cluster":
        run_clustering()
    elif option =="None":
        quit()


window = tk.Tk()
window.title("Point Cloud Selector")
window.geometry("320x200")
window.resizable(False, False)

selected_option = tk.StringVar(value="raw")

tk.Label(window, text="Select one option").pack(pady=10)
tk.Radiobutton(window, text="Raw View", variable=selected_option, value="raw").pack(anchor="w", padx=30)
tk.Radiobutton(window, text="Preprocess", variable=selected_option, value="preprocess").pack(anchor="w", padx=30)
tk.Radiobutton(window, text="DBSCAN Cluster", variable=selected_option, value="cluster").pack(anchor="w", padx=30)
tk.Radiobutton(window, text="None", variable=selected_option, value="None").pack(anchor="w", padx=30)
tk.Button(window, text="Run", width=14, command=run_selected_option).pack(pady=15)

window.mainloop()

