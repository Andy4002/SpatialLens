"""Generate a deterministic synthetic room point cloud for SpatialLens evaluation.

NumPy only (no Open3D). A fixed seed produces a small ASCII PLY at
data/SyntheticRoom.ply containing a floor, ceiling, four walls, four box-like
furniture items and a handful of sparse sensor-noise returns. Re-running the
script reproduces the same coordinates, which keeps the held-out scene stable
across evaluation runs.
"""

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "data" / "SyntheticRoom.ply"
SEED = 20261205

X_MIN, X_MAX = -2.2, 2.2
Y_MIN, Y_MAX = -2.0, 2.0
FLOOR_Z, CEILING_Z = 0.0, 2.8

# (center x, center y, width, depth, height, surface samples)
FURNITURE_BOXES = (
    (-1.10, 0.60, 1.10, 0.65, 0.72, 1200),
    (1.35, -1.15, 0.55, 0.55, 1.40, 1200),
    (0.75, 1.05, 0.50, 0.50, 0.90, 1200),
    (-1.35, -1.15, 1.20, 0.35, 1.60, 1200),
)

N_FLOOR = 11000
N_CEILING = 9000
N_WALL_X = 2500  # per wall at x = X_MIN / X_MAX
N_WALL_Y = 2900  # per wall at y = Y_MIN / Y_MAX
N_NOISE = 220
JITTER = 0.004


def _horizontal_surface(rng, x0, x1, y0, y1, z, count):
    points = np.empty((count, 3), dtype=np.float64)
    points[:, 0] = rng.uniform(x0, x1, count)
    points[:, 1] = rng.uniform(y0, y1, count)
    points[:, 2] = z + rng.normal(0.0, JITTER, count)
    return points


def _vertical_surface(rng, axis, fixed, lo, hi, z_min, z_max, count):
    points = np.empty((count, 3), dtype=np.float64)
    points[:, axis] = fixed + rng.normal(0.0, JITTER, count)
    points[:, 1 - axis] = rng.uniform(lo, hi, count)
    points[:, 2] = rng.uniform(z_min, z_max, count)
    return points


def _box_surface(rng, box):
    cx, cy, width, depth, height, count = box
    x0, x1 = cx - width / 2.0, cx + width / 2.0
    y0, y1 = cy - depth / 2.0, cy + depth / 2.0
    per_face = np.full(6, count // 6, dtype=int)
    per_face[: count % 6] += 1

    faces = [
        _horizontal_surface(rng, x0, x1, y0, y1, 0.01, per_face[0]),
        _horizontal_surface(rng, x0, x1, y0, y1, height, per_face[1]),
        _vertical_surface(rng, 0, x0, y0, y1, 0.01, height, per_face[2]),
        _vertical_surface(rng, 0, x1, y0, y1, 0.01, height, per_face[3]),
        _vertical_surface(rng, 1, y0, x0, x1, 0.01, height, per_face[4]),
        _vertical_surface(rng, 1, y1, x0, x1, 0.01, height, per_face[5]),
    ]
    return np.concatenate(faces, axis=0)


def generate_points():
    """Return the synthetic room as an (N, 3) float array with unique rows."""
    rng = np.random.default_rng(SEED)
    surfaces = [
        _horizontal_surface(rng, X_MIN, X_MAX, Y_MIN, Y_MAX, FLOOR_Z, N_FLOOR),
        _horizontal_surface(rng, X_MIN, X_MAX, Y_MIN, Y_MAX, CEILING_Z, N_CEILING),
        _vertical_surface(rng, 0, X_MIN, Y_MIN, Y_MAX, FLOOR_Z, CEILING_Z, N_WALL_X),
        _vertical_surface(rng, 0, X_MAX, Y_MIN, Y_MAX, FLOOR_Z, CEILING_Z, N_WALL_X),
        _vertical_surface(rng, 1, Y_MIN, X_MIN, X_MAX, FLOOR_Z, CEILING_Z, N_WALL_Y),
        _vertical_surface(rng, 1, Y_MAX, X_MIN, X_MAX, FLOOR_Z, CEILING_Z, N_WALL_Y),
    ]
    surfaces.extend(_box_surface(rng, box) for box in FURNITURE_BOXES)
    structural = np.concatenate(surfaces, axis=0)

    anchors = structural[rng.choice(len(structural), size=N_NOISE, replace=False)]
    noise = anchors + rng.normal(0.0, 0.05, size=(N_NOISE, 3))
    points = np.round(np.concatenate((structural, noise), axis=0), 8)

    if points.shape[0] != np.unique(points, axis=0).shape[0]:
        raise RuntimeError("Synthetic room generator produced duplicate coordinates")
    return points


def write_ascii_ply(path, points):
    """Write an ASCII PLY containing only x/y/z vertex properties."""
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
        "end_header",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(header) + "\n")
        np.savetxt(handle, points, fmt="%.8f")


def main():
    points = generate_points()
    write_ascii_ply(OUTPUT_PATH, points)
    print(f"Wrote {len(points)} synthetic room points to {OUTPUT_PATH}")
    print(f"Bounds min={points.min(axis=0)} max={points.max(axis=0)}")


if __name__ == "__main__":
    main()
