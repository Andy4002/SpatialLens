#!/usr/bin/env python3
"""
Interactive Open3D viewer for manual inspection and point labeling.

Usage:
    ./venv/bin/python EXTRA/interactive_viewer.py --input outputs/SampleRoomScan/semantic_labeled.ply

Controls:
    - Rotate / pan / zoom with normal Open3D mouse controls
    - Hold CTRL and left-click to paint nearby points with the selected label
    - Use the side panel to choose label, brush radius, and point size
    - Save annotations to a JSON file for later review
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering


SEMANTIC_COLORS = {
    "floor": [0.0, 1.0, 0.0],
    "ceiling": [1.0, 0.0, 0.0],
    "wall": [0.0, 0.0, 1.0],
    "furniture": [1.0, 1.0, 0.0],
    "unknown": [0.5, 0.5, 0.5],
    "noise": [0.0, 0.0, 0.0],
    "erase": None,
}


def resolve_default_input() -> str:
    candidates = [
        Path("outputs/SampleRoomScan/semantic_labeled.ply"),
        Path("outputs/semantic_labeled.ply"),
        Path("data/SampleRoomScan.ply"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


class InteractiveLabelViewer:
    def __init__(self, input_path: str, labels_output: str):
        self.input_path = str(Path(input_path).resolve())
        self.labels_output = str(Path(labels_output).resolve())
        self.current_label = "furniture"
        self.brush_radius = 0.05
        self.point_size = 3
        self.geometry_name = "scene_cloud"
        self.manual_labels = {}

        self.pcd = o3d.io.read_point_cloud(self.input_path)
        if self.pcd.is_empty():
            raise ValueError(f"Failed to load point cloud or file is empty: {self.input_path}")

        self.points = np.asarray(self.pcd.points)
        if len(self.pcd.colors) == len(self.pcd.points):
            self.base_colors = np.asarray(self.pcd.colors).copy()
        else:
            self.base_colors = np.full((len(self.points), 3), [0.7, 0.7, 0.7], dtype=float)
            self.pcd.colors = o3d.utility.Vector3dVector(self.base_colors)

        self.kdtree = o3d.geometry.KDTreeFlann(self.pcd)

        app = gui.Application.instance
        app.initialize()
        self.window = app.create_window("Interactive Point Cloud Viewer", 1400, 900)
        self.window.set_on_layout(self._on_layout)

        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        self.scene.set_on_mouse(self._on_mouse)

        self.panel = gui.Vert(0, gui.Margins(10, 10, 10, 10))
        self.info_label = gui.Label(
            "CTRL + Left Click to label points.\nRotate / zoom normally for inspection."
        )
        self.status_label = gui.Label("Ready")

        self.label_selector = gui.Combobox()
        for label in SEMANTIC_COLORS:
            self.label_selector.add_item(label)
        self.label_selector.set_on_selection_changed(self._on_label_changed)
        self.label_selector.selected_text = self.current_label

        self.radius_slider = gui.Slider(gui.Slider.DOUBLE)
        self.radius_slider.set_limits(0.01, 0.30)
        self.radius_slider.double_value = self.brush_radius
        self.radius_slider.set_on_value_changed(self._on_radius_changed)

        self.size_slider = gui.Slider(gui.Slider.INT)
        self.size_slider.set_limits(1, 10)
        self.size_slider.int_value = self.point_size
        self.size_slider.set_on_value_changed(self._on_point_size_changed)

        self.save_button = gui.Button("Save Labels")
        self.save_button.set_on_clicked(self._save_annotations)

        self.reset_button = gui.Button("Reset Session")
        self.reset_button.set_on_clicked(self._reset_session)

        self.export_button = gui.Button("Export Colored PLY")
        self.export_button.set_on_clicked(self._export_colored_cloud)

        self.panel.add_child(gui.Label(f"Source File:\n{self.input_path}"))
        self.panel.add_fixed(8)
        self.panel.add_child(self.info_label)
        self.panel.add_fixed(8)
        self.panel.add_child(gui.Label("Current Label"))
        self.panel.add_child(self.label_selector)
        self.panel.add_fixed(8)
        self.panel.add_child(gui.Label("Brush Radius (meters)"))
        self.panel.add_child(self.radius_slider)
        self.panel.add_fixed(8)
        self.panel.add_child(gui.Label("Point Size"))
        self.panel.add_child(self.size_slider)
        self.panel.add_fixed(12)
        self.panel.add_child(self.save_button)
        self.panel.add_child(self.export_button)
        self.panel.add_child(self.reset_button)
        self.panel.add_fixed(12)
        self.panel.add_child(gui.Label(f"Labels JSON:\n{self.labels_output}"))
        self.panel.add_fixed(8)
        self.panel.add_child(self.status_label)

        self.window.add_child(self.scene)
        self.window.add_child(self.panel)

        self._refresh_scene()
        bounds = self.pcd.get_axis_aligned_bounding_box()
        self.scene.setup_camera(60.0, bounds, bounds.get_center())

    def _on_layout(self, layout_context):
        content_rect = self.window.content_rect
        panel_width = 320
        self.panel.frame = gui.Rect(
            content_rect.get_right() - panel_width,
            content_rect.y,
            panel_width,
            content_rect.height,
        )
        self.scene.frame = gui.Rect(
            content_rect.x,
            content_rect.y,
            content_rect.width - panel_width,
            content_rect.height,
        )

    def _make_material(self):
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = float(self.point_size)
        return material

    def _refresh_scene(self):
        colors = self.base_colors.copy()
        for point_index, label in self.manual_labels.items():
            color = SEMANTIC_COLORS.get(label)
            if color is not None:
                colors[point_index] = color

        display_pcd = o3d.geometry.PointCloud(self.pcd)
        display_pcd.colors = o3d.utility.Vector3dVector(colors)

        self.scene.scene.clear_geometry()
        self.scene.scene.add_geometry(self.geometry_name, display_pcd, self._make_material())
        self.scene.scene.set_background([1.0, 1.0, 1.0, 1.0])

    def _set_status(self, text: str):
        self.status_label.text = text

    def _on_label_changed(self, selected_text: str, selected_index: int):
        del selected_index
        self.current_label = selected_text
        self._set_status(f"Current label: {self.current_label}")

    def _on_radius_changed(self, value: float):
        self.brush_radius = float(value)
        self._set_status(f"Brush radius set to {self.brush_radius:.3f} m")

    def _on_point_size_changed(self, value: int):
        self.point_size = int(value)
        self._refresh_scene()
        self._set_status(f"Point size set to {self.point_size}")

    def _paint_near_point(self, world_xyz: np.ndarray):
        count, indices, _ = self.kdtree.search_radius_vector_3d(world_xyz, self.brush_radius)
        if count == 0:
            count, indices, _ = self.kdtree.search_knn_vector_3d(world_xyz, 1)

        painted = 0
        for index in indices:
            idx = int(index)
            if self.current_label == "erase":
                self.manual_labels.pop(idx, None)
            else:
                self.manual_labels[idx] = self.current_label
            painted += 1

        self._refresh_scene()
        self._set_status(f"Updated {painted} point(s) as '{self.current_label}'")

    def _on_mouse(self, event):
        if (
            event.type == gui.MouseEvent.Type.BUTTON_DOWN
            and event.is_button_down(gui.MouseButton.LEFT)
            and event.is_modifier_down(gui.KeyModifier.CTRL)
        ):
            x = event.x - self.scene.frame.x
            y = event.y - self.scene.frame.y
            width = self.scene.frame.width
            height = self.scene.frame.height

            if x < 0 or y < 0 or x >= width or y >= height:
                return gui.Widget.EventCallbackResult.HANDLED

            def depth_callback(depth_image):
                depth = np.asarray(depth_image)[int(y), int(x)]
                if depth >= 1.0:
                    gui.Application.instance.post_to_main_thread(
                        self.window,
                        lambda: self._set_status("No point found under cursor"),
                    )
                    return

                world = self.scene.scene.camera.unproject(x, y, depth, width, height)
                world_xyz = np.array([world[0], world[1], world[2]], dtype=float)
                gui.Application.instance.post_to_main_thread(
                    self.window,
                    lambda: self._paint_near_point(world_xyz),
                )

            self.scene.scene.scene.render_to_depth_image(depth_callback)
            return gui.Widget.EventCallbackResult.HANDLED

        return gui.Widget.EventCallbackResult.IGNORED

    def _group_annotations(self):
        grouped = {}
        for point_index, label in sorted(self.manual_labels.items()):
            grouped.setdefault(label, []).append(int(point_index))
        return grouped

    def _save_annotations(self):
        payload = {
            "source_point_cloud": self.input_path,
            "labels_output": self.labels_output,
            "brush_radius": self.brush_radius,
            "point_count": int(len(self.points)),
            "annotated_points": int(len(self.manual_labels)),
            "labels": self._group_annotations(),
        }

        output = Path(self.labels_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._set_status(f"Saved labels to {output}")

    def _export_colored_cloud(self):
        output = Path(self.labels_output).with_suffix(".ply")
        colors = self.base_colors.copy()
        for point_index, label in self.manual_labels.items():
            color = SEMANTIC_COLORS.get(label)
            if color is not None:
                colors[point_index] = color

        export_pcd = o3d.geometry.PointCloud(self.pcd)
        export_pcd.colors = o3d.utility.Vector3dVector(colors)
        output.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(output), export_pcd)
        self._set_status(f"Exported labeled point cloud to {output}")

    def _reset_session(self):
        self.manual_labels.clear()
        self._refresh_scene()
        self._set_status("Manual labels cleared")

    def run(self):
        gui.Application.instance.run()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Interactive Open3D GUI for manual point cloud inspection and labeling."
    )
    parser.add_argument(
        "--input",
        default=resolve_default_input(),
        help="Path to the input .ply file. Defaults to an existing semantic output if available.",
    )
    parser.add_argument(
        "--labels-out",
        default="EXTRA/manual_labels.json",
        help="Path to save manual label annotations as JSON.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    viewer = InteractiveLabelViewer(args.input, args.labels_out)
    viewer.run()


if __name__ == "__main__":
    main()
