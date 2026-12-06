# Annotation protocol (frozen 2026-12-05)

This directory holds the ground-truth protocol and artifacts for SpatialLens
evaluation. `manifest.json` is frozen: scene membership, held-out flags, class
codes and the ignore policy must not change after metrics have been measured.
`src/config.py` and the segmentation rules must also stay untouched while
results are collected; if a bug forces a code change, rerun the entire
protocol rather than re-measuring only favorable scenes.

Annotator: Ayush Anand Dongare. No labels are shipped with this commit: paint
files, propagated label arrays and QA JSON are produced by the human and the
scripts below, and the manifest's per-class counts remain `null` until then.

## Annotation space

Ground truth is defined on the **saved preprocessed cloud**
`outputs/<scene>/preprocessed.ply`, not on the raw scan and not on a fresh
preprocessing run. Predictions are generated on that same point ordering, so
`annotations/<scene>_labels.npy[i]` describes point `i` of that file.
Plane extraction is stochastic (Open3D's RANSAC has no fixed seed), so never
replace a saved preprocessed cloud after results exist.

## Classes and ignore policy

| Code | Name | Role |
|---|---|---|
| 0 | floor | metric class |
| 1 | ceiling | metric class |
| 2 | wall | metric class |
| 3 | furniture | metric class |
| 4 | unknown | ignored in the 4-class metrics; visible in the secondary 6-class metric |
| 5 | noise | ignored in the 4-class metrics; visible in the secondary 6-class metric |

The 4-class IoU/mIoU exclude every point whose ground-truth code is 4 or 5.
A prediction of `unknown`/`noise` on a valid ground-truth surface still counts
as an error (it contributes to the prediction-side union). The secondary
6-class mIoU is reported for transparency.

## Held-out scene

`SyntheticRoom` is marked `held_out: true` in the manifest: it is only for
final measurement and must not inform threshold tuning or annotation choices.
`SampleRoomScan` and `SampleRoomScan2` are marked `held_out: false` and are the
development scenes on which the existing geometric thresholds were tuned. No
config edits are permitted after metrics are first computed.

## Painting workflow

1. Produce the saved preprocessed cloud if it is missing:
   `python src/main.py --no-visualize --scene data/<scene>.ply`.
2. Build a reproducible 3k–8k point canvas:
   `python src/annotate_labels.py --scene <scene> --make-canvas --canvas-voxel 0.12`.
   This writes `annotations/<scene>_canvas.ply` and
   `annotations/<scene>_canvas_indices.npy`; the latter maps each canvas point
   back to its exact full-cloud index (verified nearest-neighbor distance < 1e-6).
3. Paint the canvas in the existing viewer:
   `python EXTRA/interactive_viewer.py --input annotations/<scene>_canvas.ply --labels-out annotations/<scene>_paint.json`.
   Use a brush radius of 0.08–0.20 m, `erase` for mistakes, and paint all
   visible surfaces and furniture. Ambiguous geometry is `unknown`; obvious
   sensor artifacts are `noise`. Aim for ≥90% of canvas points painted and at
   least 200 painted points per structural/furniture class present.
4. Propagate and check quality:
   `python src/annotate_labels.py --scene <scene> --propagate --holdout 0.2 --seed 42`.
   This writes `annotations/<scene>_labels.npy` (uint8, one code per
   preprocessed point) and `annotations/<scene>_qa.json` (holdout accuracy,
   class counts, warnings). Warnings flag accuracy below 0.90 or any metric
   class with fewer than 100 propagated points; investigate before using the
   labels. Canvas points left unpainted or erased are forced back to `unknown`
   (code 4) in the final labels so nearest-neighbor propagation cannot overwrite
   withheld regions.

### Paint JSON schema

The viewer writes:

```json
{
  "source_point_cloud": "annotations/<scene>_canvas.ply",
  "labels_output": "annotations/<scene>_paint.json",
  "brush_radius": 0.12,
  "point_count": 5000,
  "annotated_points": 4800,
  "labels": {
    "floor": [0, 1, 2],
    "ceiling": [3, 4],
    "wall": [5, 6],
    "furniture": [7, 8],
    "unknown": [9],
    "noise": [10],
    "erase": [11]
  }
}
```

Only the six semantic keys are decoded; `erase` entries are ignored because
the viewer already removes those points from its annotation state. Any canvas
point absent from all six lists is decoded as `unknown` (4). Indices are
zero-based canvas positions (not full-cloud indices) and must be in range.

## Provenance

See `SOURCES.md` for third-party credits/licenses and the repo-generated
synthetic room. No result numbers belong in this directory until evaluation
is run.
