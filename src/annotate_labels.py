"""Build annotation canvases and propagate manual labels for SpatialLens.

Protocol v1.0 (see annotations/README.md): ground truth is defined on the
saved ``outputs/<scene>/preprocessed.ply`` cloud, in that exact point order.

Commands (from the repository root, with the venv active)::

    python src/annotate_labels.py --scene NAME --make-canvas --canvas-voxel 0.12
    python src/annotate_labels.py --scene NAME --propagate --holdout 0.2 --seed 42

Open3D is imported only inside the functions that need it, so this module can
be imported for syntax checks in interpreters without Open3D installed.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
ANNOTATIONS_DIR = REPO_ROOT / "annotations"

LABEL_NAMES = ("floor", "ceiling", "wall", "furniture", "unknown", "noise")
LABEL_TO_CODE = {name: code for code, name in enumerate(LABEL_NAMES)}
EVAL_LABELS = LABEL_NAMES[:4]
UNPAINTED_CODE = LABEL_TO_CODE["unknown"]
PROTOCOL_VERSION = "1.0"
MAX_MATCH_DISTANCE = 1e-6
TARGET_CANVAS_MIN, TARGET_CANVAS_MAX = 3000, 8000
ALLOWED_CANVAS_MIN, ALLOWED_CANVAS_MAX = 1500, 12000


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for canvas creation and propagation. "
            "Use a Python 3.8-3.12 venv with open3d 0.19.0 (pip install -r requirements.txt)."
        ) from exc
    return o3d


def _check_scene_name(scene):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", scene):
        raise ValueError(f"Invalid scene name {scene!r}: use letters, digits, '-' or '_' only")
    return scene


def _normalize_scene(value):
    """Accept either a scene name or a path like data/<scene>.ply."""
    text = str(value).strip()
    path = Path(text.replace("\\", "/"))
    if path.suffix.lower() == ".ply":
        scene = path.stem
        if scene != text:
            print(f"Note: using scene {scene!r} from {text!r}; "
                  f"you can pass --scene {scene} directly.")
        return _check_scene_name(scene)
    return _check_scene_name(text)


def _load_full_cloud(scene, o3d):
    path = OUTPUTS_DIR / scene / "preprocessed.ply"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the pipeline first from the repository root:\n"
            f"  python src/main.py --no-visualize --scene data/{scene}.ply"
        )
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty() or len(pcd.points) == 0:
        raise ValueError(f"Preprocessed cloud is empty: {path}")
    return pcd


def _voxel_representatives(points, voxel):
    """Pick one original point per voxel, preserving exact full-cloud indices.

    Open3D's ``voxel_down_sample`` returns voxel centroids, which cannot be
    mapped back to a source point within the 1e-6 tolerance required by the
    annotation protocol. Selecting a representative from the same voxel keeps
    the canvas deterministic and makes the index mapping exact.
    """
    keys = np.floor(points / voxel).astype(np.int64)
    _, first_indices = np.unique(keys, axis=0, return_index=True)
    return np.sort(first_indices.astype(np.int64))


def _choose_voxel(pcd, requested_voxel):
    """Increase voxel size until a one-point-per-voxel canvas is acceptable."""
    if not np.isfinite(requested_voxel) or requested_voxel <= 0.0:
        raise ValueError(f"--canvas-voxel must be positive and finite, got {requested_voxel!r}")

    points = np.asarray(pcd.points)
    base_voxel = float(requested_voxel)
    candidates = [base_voxel * (1.25 ** step) for step in range(32)]
    candidates += [base_voxel * (0.8 ** step) for step in range(1, 32)]
    fallback = None
    attempts = []
    for voxel in candidates:
        indices = _voxel_representatives(points, voxel)
        count = len(indices)
        attempts.append(f"{voxel:.6f} m -> {count} points")
        if ALLOWED_CANVAS_MIN <= count <= ALLOWED_CANVAS_MAX:
            if TARGET_CANVAS_MIN <= count <= TARGET_CANVAS_MAX:
                return voxel, indices
            if fallback is None:
                fallback = (voxel, indices)

    if fallback is not None:
        return fallback
    raise ValueError(
        "Could not produce a canvas of at least 1500 points (target 3000-8000) "
        f"from {len(pcd.points)} preprocessed points. Attempts: " + "; ".join(attempts[:16])
    )


def _map_canvas_to_full(o3d, full_pcd, canvas_points):
    """Map canvas points back to distinct full-cloud indices via KDTreeFlann."""
    full_points = np.asarray(full_pcd.points)
    tree = o3d.geometry.KDTreeFlann(full_pcd)
    indices = np.empty(len(canvas_points), dtype=np.int64)
    max_distance = 0.0
    for position, query in enumerate(canvas_points):
        count, neighbours, _ = tree.search_knn_vector_3d(query, 1)
        if count < 1:
            raise RuntimeError(f"No full-cloud neighbour found for canvas point {position}")
        index = int(neighbours[0])
        indices[position] = index
        # Compute the distance directly: Open3D distance units vary by API/version.
        max_distance = max(max_distance, float(np.linalg.norm(full_points[index] - query)))

    if max_distance >= MAX_MATCH_DISTANCE:
        raise RuntimeError(
            f"Canvas-to-cloud mapping distance {max_distance:.3e} exceeds {MAX_MATCH_DISTANCE:.0e}; "
            "the canvas and preprocessed cloud do not match"
        )
    if indices.min() < 0 or indices.max() >= len(full_pcd.points):
        raise RuntimeError("Canvas-to-cloud mapping produced an out-of-range full-cloud index")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError("Canvas-to-cloud mapping reused a full-cloud index; mapping must be one-to-one")
    return indices, max_distance


def make_canvas(scene, voxel_size):
    """Write the downsampled canvas PLY and its exact full-cloud indices."""
    o3d = _import_open3d()
    full_pcd = _load_full_cloud(scene, o3d)
    voxel_used, selected_indices = _choose_voxel(full_pcd, float(voxel_size))
    canvas_pcd = full_pcd.select_by_index(selected_indices.tolist())
    canvas_points = np.asarray(canvas_pcd.points)

    indices, max_distance = _map_canvas_to_full(o3d, full_pcd, canvas_points)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    canvas_path = ANNOTATIONS_DIR / f"{scene}_canvas.ply"
    indices_path = ANNOTATIONS_DIR / f"{scene}_canvas_indices.npy"
    if not o3d.io.write_point_cloud(str(canvas_path), canvas_pcd):
        raise RuntimeError(f"Failed to write canvas PLY: {canvas_path}")
    np.save(indices_path, indices.astype(np.int64, copy=False))

    print(f"Scene                 : {scene}")
    print(f"Full-cloud points     : {len(full_pcd.points)}")
    print(f"Requested voxel size  : {float(voxel_size):.6f} m")
    print(f"Voxel size used       : {voxel_used:.6f} m")
    print(f"Canvas points         : {len(canvas_points)}")
    print(f"Max mapping distance  : {max_distance:.3e} m (limit {MAX_MATCH_DISTANCE:.0e})")
    print(f"Distinct full indices : {len(np.unique(indices))}")
    print(f"Canvas PLY            : {canvas_path}")
    print(f"Canvas indices (int64): {indices_path}")


def _decode_paint(scene, canvas_size, warnings):
    """Decode viewer paint JSON into codes; unpainted/erased points become 4."""
    path = ANNOTATIONS_DIR / f"{scene}_paint.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Paint the canvas first from the repository root:\n"
            "  python EXTRA/interactive_viewer.py "
            f"--input annotations/{scene}_canvas.ply "
            f"--labels-out annotations/{scene}_paint.json"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("labels"), dict):
        raise ValueError(f"{path} must be a JSON object with a 'labels' object")

    declared_count = payload.get("point_count")
    if isinstance(declared_count, int) and declared_count != canvas_size:
        warnings.append(
            f"Paint JSON declares {declared_count} points but the canvas has {canvas_size}"
        )
    source_name = Path(str(payload.get("source_point_cloud", ""))).name
    expected_name = f"{scene}_canvas.ply"
    if source_name and source_name != expected_name:
        warnings.append(
            f"Paint JSON source_point_cloud is {source_name!r}; expected {expected_name!r}"
        )

    codes = np.full(canvas_size, UNPAINTED_CODE, dtype=np.uint8)
    painted_mask = np.zeros(canvas_size, dtype=bool)
    for name, raw_indices in payload["labels"].items():
        if name == "erase":
            # The viewer removes erased points from its label map on save.
            continue
        if name not in LABEL_TO_CODE:
            raise ValueError(
                f"Unknown label {name!r} in {path}; expected one of "
                f"{', '.join(LABEL_NAMES)} (or 'erase', which is ignored)"
            )
        if not isinstance(raw_indices, list):
            raise ValueError(f"Label {name!r} in {path} must contain a JSON list of canvas indices")
        code = LABEL_TO_CODE[name]
        for raw_index in raw_indices:
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise ValueError(f"Label {name!r} contains a non-integer canvas index: {raw_index!r}")
            if raw_index < 0 or raw_index >= canvas_size:
                raise ValueError(
                    f"Canvas index {raw_index} for label {name!r} is outside 0..{canvas_size - 1}"
                )
            if painted_mask[raw_index] and codes[raw_index] != code:
                warnings.append(
                    f"Canvas index {raw_index} was labelled twice; keeping the last label {name!r}"
                )
            codes[raw_index] = code
            painted_mask[raw_index] = True
    return codes, painted_mask


def _stratified_split(codes, painted_indices, holdout_fraction, rng, warnings):
    """Seeded per-class split of painted canvas indices."""
    train, held_out = [], []
    for code, name in enumerate(LABEL_NAMES):
        members = painted_indices[codes[painted_indices] == code]
        if members.size == 0:
            continue
        if members.size < 2:
            warnings.append(
                f"Class {name!r} has only {members.size} painted point(s); "
                "all were kept in training and none were held out"
            )
            train.extend(members.tolist())
            continue
        shuffled = rng.permutation(members)
        n_held = int(np.clip(round(members.size * holdout_fraction), 1, members.size - 1))
        held_out.extend(shuffled[:n_held].tolist())
        train.extend(shuffled[n_held:].tolist())
    return np.asarray(train, dtype=np.int64), np.asarray(held_out, dtype=np.int64)


def _nearest_labels(o3d, source_points, source_codes, target_points):
    """Propagate source codes to targets with Open3D KDTreeFlann nearest neighbours."""
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(source_points, dtype=float))
    tree = o3d.geometry.KDTreeFlann(source_pcd)
    result = np.empty(len(target_points), dtype=np.uint8)
    for position, query in enumerate(target_points):
        count, neighbours, _ = tree.search_knn_vector_3d(query, 1)
        if count < 1:
            raise RuntimeError(f"No nearest neighbour found for target point {position}")
        result[position] = source_codes[int(neighbours[0])]
    return result


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def propagate(scene, holdout_fraction, seed):
    """Run holdout QA, then propagate all painted labels to the full cloud."""
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"--holdout must be between 0 and 1, got {holdout_fraction!r}")

    o3d = _import_open3d()
    full_pcd = _load_full_cloud(scene, o3d)
    full_points = np.asarray(full_pcd.points)
    canvas_path = ANNOTATIONS_DIR / f"{scene}_canvas.ply"
    indices_path = ANNOTATIONS_DIR / f"{scene}_canvas_indices.npy"
    for path in (canvas_path, indices_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Create the canvas first:\n"
                f"  python src/annotate_labels.py --scene {scene} --make-canvas --canvas-voxel 0.12"
            )

    canvas_pcd = o3d.io.read_point_cloud(str(canvas_path))
    if canvas_pcd.is_empty() or len(canvas_pcd.points) == 0:
        raise ValueError(f"Canvas cloud is empty: {canvas_path}")
    canvas_points = np.asarray(canvas_pcd.points)
    canvas_indices = np.load(indices_path, allow_pickle=False)
    if not np.issubdtype(canvas_indices.dtype, np.integer):
        raise ValueError(f"{indices_path} must contain integer full-cloud indices")
    canvas_indices = canvas_indices.astype(np.int64, copy=False)
    if canvas_indices.shape != (len(canvas_points),):
        raise ValueError(
            f"{indices_path} has shape {canvas_indices.shape}; expected {(len(canvas_points),)}"
        )
    if canvas_indices.min() < 0 or canvas_indices.max() >= len(full_points):
        raise ValueError(f"{indices_path} contains a full-cloud index out of range")
    if len(np.unique(canvas_indices)) != len(canvas_indices):
        raise ValueError(f"{indices_path} contains duplicate full-cloud indices")

    warnings = []
    codes, painted_mask = _decode_paint(scene, len(canvas_points), warnings)
    painted_indices = np.flatnonzero(painted_mask)
    if painted_indices.size == 0:
        raise ValueError(f"No painted canvas points found for scene {scene}; nothing to propagate")

    rng = np.random.default_rng(seed)
    train_indices, held_out_indices = _stratified_split(
        codes, painted_indices, holdout_fraction, rng, warnings
    )
    if train_indices.size == 0:
        raise ValueError("Stratified split left no training points")

    accuracy = None
    if held_out_indices.size == 0:
        warnings.append("No held-out points were available; holdout accuracy is null")
    else:
        predicted = _nearest_labels(
            o3d, canvas_points[train_indices], codes[train_indices], canvas_points[held_out_indices]
        )
        accuracy = float(np.mean(predicted == codes[held_out_indices]))
        if accuracy < 0.90:
            warnings.append(
                f"Holdout nearest-neighbour accuracy {accuracy:.3f} is below 0.90; "
                "review the painted canvas for inconsistent labels"
            )

    full_labels = _nearest_labels(
        o3d, canvas_points[painted_indices], codes[painted_indices], full_points
    )
    # Points deliberately left unpainted (or erased) stay unknown rather than
    # inheriting the label of the nearest painted point.
    full_labels[canvas_indices[~painted_mask]] = UNPAINTED_CODE
    if len(full_labels) != len(full_pcd.points):
        raise RuntimeError(
            f"Label count {len(full_labels)} differs from preprocessed point count "
            f"{len(full_pcd.points)}; refusing to write mismatched ground truth"
        )
    if full_labels.min() < 0 or full_labels.max() >= len(LABEL_NAMES):
        raise RuntimeError("Propagated labels contain an out-of-range semantic code")

    propagated_counts = {name: int(np.count_nonzero(full_labels == code)) for code, name in enumerate(LABEL_NAMES)}
    for name in EVAL_LABELS:
        if propagated_counts[name] < 100:
            warnings.append(
                f"Metric class {name!r} has only {propagated_counts[name]} propagated points (<100)"
            )

    qa = {
        "scene": scene,
        "annotation_protocol_version": PROTOCOL_VERSION,
        "seed": int(seed),
        "holdout_fraction": float(holdout_fraction),
        "canvas_point_count": int(len(canvas_points)),
        "painted_count": int(painted_indices.size),
        "training_count": int(train_indices.size),
        "holdout_count": int(held_out_indices.size),
        "holdout_accuracy": accuracy,
        "painted_per_class": {
            name: int(np.count_nonzero(codes[painted_indices] == code))
            for code, name in enumerate(LABEL_NAMES)
        },
        "propagated_counts": propagated_counts,
        "warnings": warnings,
    }

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    labels_path = ANNOTATIONS_DIR / f"{scene}_labels.npy"
    qa_path = ANNOTATIONS_DIR / f"{scene}_qa.json"
    np.save(labels_path, full_labels.astype(np.uint8, copy=False))
    _write_json(qa_path, qa)

    accuracy_text = "n/a" if accuracy is None else f"{accuracy:.3f}"
    print(f"Scene                 : {scene}")
    print(f"Canvas points         : {len(canvas_points)} (painted {painted_indices.size})")
    print(f"Train / holdout       : {train_indices.size} / {held_out_indices.size}")
    print(f"Holdout accuracy      : {accuracy_text}")
    print(f"Propagated label count: {len(full_labels)}")
    print(f"Propagated counts     : {propagated_counts}")
    print(f"Warnings              : {len(warnings)}")
    print(f"Labels (uint8)        : {labels_path}")
    print(f"QA JSON               : {qa_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scene", required=True,
        help="Scene name, e.g. SampleRoomScan, or path to data/<scene>.ply",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--make-canvas", action="store_true", help="Create a deterministic annotation canvas")
    mode.add_argument("--propagate", action="store_true", help="Propagate paint JSON and write QA")
    parser.add_argument("--canvas-voxel", type=float, default=0.12, help="Initial voxel size in metres")
    parser.add_argument("--holdout", type=float, default=0.2, help="Stratified holdout fraction for QA")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the stratified split")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    scene = _normalize_scene(args.scene)
    if args.make_canvas:
        make_canvas(scene, args.canvas_voxel)
    else:
        propagate(scene, args.holdout, args.seed)


if __name__ == "__main__":
    main()
