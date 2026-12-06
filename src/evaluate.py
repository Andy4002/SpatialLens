#!/usr/bin/env python3
"""Evaluate SpatialLens predictions against manually painted point labels.

Run from the repository root, for example:

    python src/evaluate.py --all --systems spatiallens floor_only whole_dbscan --out results

Only ``eval_metrics`` is imported at module scope (it is pure NumPy). Open3D,
the baseline implementations and the visualization helpers are imported lazily
so that ``--help`` and ``--dry-run`` work on machines without Open3D.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval_metrics  # pure-NumPy metrics, safe to import anywhere
from eval_metrics import EVAL_CLASSES, LABELS

SYSTEMS = ("spatiallens", "floor_only", "whole_dbscan", "pipeline_no_rules")
SYSTEM_TITLES = {
    "spatiallens": "SpatialLens",
    "floor_only": "Floor only",
    "whole_dbscan": "Whole-cloud DBSCAN",
    "pipeline_no_rules": "No-rules ablation",
}
SYSTEM_ORDER = {
    "spatiallens": 0,
    "whole_dbscan": 1,
    "floor_only": 2,
    "pipeline_no_rules": 3,
}
TABLE_HEADER = (
    "| Scene | System | mIoU (4) | floor | ceiling | wall | furniture "
    "| mIoU (6) | OA | valid pts |"
)
TABLE_RULE = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
CSV_HEADER = [
    "Scene",
    "System",
    "held_out",
    "mIoU (4)",
    "floor",
    "ceiling",
    "wall",
    "furniture",
    "mIoU (6)",
    "OA",
    "valid pts",
]
METRIC_COLUMNS = (
    "mIoU (4)",
    "floor",
    "ceiling",
    "wall",
    "furniture",
    "mIoU (6)",
    "OA",
    "valid pts",
)
MARKER_START = "<!-- EVAL_RESULTS_START -->"
MARKER_END = "<!-- EVAL_RESULTS_END -->"
README_PATH = REPO_ROOT / "README.md"
CONFIG_PATH = SRC_DIR / "config.py"
N_CLASSES = len(LABELS)

PROTOCOL_TEXT = """Protocol: 3–5 small indoor scans, manually labeled on the saved preprocessed point cloud.
We report point-level IoU for `floor`, `ceiling`, `wall`, and `furniture`; GT `unknown` and
`noise` points are treated as ignore regions. Baselines use only the point cloud and
`src/config.py` — no ground truth."""

REPRODUCE_TEXT = (
    "Reproduce: `python src/evaluate.py --all --systems spatiallens floor_only "
    "whole_dbscan --out results`"
)

RANSAC_CAVEAT = (
    "RANSAC stochasticity caveat: Open3D's `segment_plane` has no exposed fixed seed, "
    "so re-runs can vary; evaluation is performed on one saved preprocessed cloud per scene."
)

LIMITATIONS_TEXT = """Limitations: small manually labeled set; thresholds were tuned on the first two scans,
so the held-out rows are the least optimistic estimate; RANSAC is stochastic in Open3D;
labels were painted on a downsampled canvas and propagated to the full cloud. GT `unknown`
and `noise` are ignored as regions (codes 4/5), while predicting those codes on valid GT
still counts as an error. Always read mIoU together with `valid pts` and per-class support.
""" + RANSAC_CAVEAT

STATUS_TEXT = (
    "Status: evaluation code is implemented; manual painting and measured results "
    "are pending. Every number in the table stays `TBD` until `src/evaluate.py` is "
    "run with real labels."
)


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def _resolve(path: str | Path) -> Path:
    value = Path(str(path)).expanduser()
    return value if value.is_absolute() else REPO_ROOT / value


def _sha256(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions(include_open3d: bool = True) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("numpy", "matplotlib"):
        try:
            module = importlib.import_module(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            versions[name] = None
    if include_open3d:
        try:
            module = importlib.import_module("open3d")
            versions["open3d"] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            versions["open3d"] = None
    return versions


def _load_manifest(gt_dir: Path) -> dict:
    path = gt_dir / "manifest.json"
    if not path.is_file():
        _warn(f"no manifest at {path}; use --ground-truth-dir or add scene entries manually")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("scenes"), list):
        _warn(f"manifest {path} has no 'scenes' list")
        return {}
    return data


def _select_scenes(manifest: dict, requested: list[str], gt_dir: Path) -> list[dict]:
    declared = {}
    for item in manifest.get("scenes", []):
        if isinstance(item, dict) and item.get("name"):
            declared[str(item["name"])] = item

    if requested:
        chosen: list[dict] = []
        for name in requested:
            item = declared.get(name)
            if item is None:
                _warn(f"scene {name} is not in manifest.json; treating it as not held out")
                item = {"name": name}
            chosen.append(item)
    else:
        chosen = list(declared.values())

    scenes = []
    for item in chosen:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        output_value = item.get("output_dir") or item.get("prediction_dir")
        output_dir = _resolve(output_value) if output_value else REPO_ROOT / "outputs" / name
        preprocessed_value = item.get("preprocessed_path") or str(output_dir / "preprocessed.ply")
        scenes.append(
            {
                "name": name,
                "held_out": bool(item.get("held_out", False)),
                "annotation_status": str(item.get("annotation_status", "unknown")),
                "gt_path": gt_dir / f"{name}_labels.npy",
                "output_dir": output_dir,
                "preprocessed_path": _resolve(preprocessed_value),
                "manifest_entry": item,
            }
        )
    return scenes


def _load_ground_truth(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"ground-truth labels not found: {path}")
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1:
        raise ValueError(f"ground truth must be 1-D, got shape {values.shape}")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"ground truth must contain integer codes, got dtype {values.dtype}")
    codes = values.astype(np.int64, copy=False)
    if np.any(codes < 0) or np.any(codes >= N_CLASSES):
        raise ValueError(f"ground-truth codes must be in 0..{N_CLASSES - 1}")
    return codes


def _validate_prediction(codes, n_gt: int, source: str, validator=None) -> np.ndarray:
    values = np.asarray(codes)
    if values.ndim != 1 or values.shape[0] != n_gt:
        raise ValueError(
            f"{source}: prediction must have shape ({n_gt},), got {values.shape}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{source}: prediction must contain integer codes, got {values.dtype}")
    result = values.astype(np.int64, copy=False)
    if np.any(result < 0) or np.any(result >= N_CLASSES):
        raise ValueError(f"{source}: prediction codes must be in 0..{N_CLASSES - 1}")
    if validator is not None:
        try:
            validator(result, n=n_gt)
        except TypeError:
            validator(result)
    return result


def _spatiallens_prediction(scene: dict, n_gt: int) -> tuple[np.ndarray, Path]:
    ids_path = scene["output_dir"] / "semantic_label_ids.npy"
    if ids_path.is_file():
        return np.load(ids_path, allow_pickle=False), ids_path

    ply_path = scene["output_dir"] / "semantic_labeled.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(
            f"neither {ids_path} nor {ply_path} exists; run src/main.py to export predictions"
        )
    # T5 fallback: decode the saved PLY colors using the shared decoder.
    try:
        o3d = importlib.import_module("open3d")
        from visualize import decode_semantic_colors
    except Exception as exc:
        raise RuntimeError(
            "PLY fallback requires Open3D and visualize.decode_semantic_colors; "
            "install the pinned requirements in a Python 3.12 venv or export "
            "semantic_label_ids.npy"
        ) from exc
    pcd = o3d.io.read_point_cloud(str(ply_path))
    if pcd.is_empty() or len(pcd.colors) != len(pcd.points):
        raise ValueError(f"cannot read colors from {ply_path}")
    colors = np.asarray(pcd.colors)
    decoded = np.asarray(decode_semantic_colors(colors, tol=0.02))
    if decoded.shape[0] != len(colors):
        raise ValueError("decode_semantic_colors returned the wrong number of labels")
    return decoded, ply_path


def _load_input_cloud(scene: dict) -> tuple[object, dict]:
    o3d = importlib.import_module("open3d")
    from features import compute_global_stats

    path = scene["preprocessed_path"]
    if not path.is_file():
        raise FileNotFoundError(f"preprocessed cloud not found: {path}")
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"empty preprocessed cloud: {path}")
    stats = compute_global_stats(np.asarray(pcd.points))
    return pcd, stats



def _baseline_prediction(system: str, scene: dict, n_gt: int):
    baselines = importlib.import_module("eval_baselines")
    validator = getattr(baselines, "validate_code_array", None)

    if system == "floor_only":
        codes = baselines.floor_only(n_gt)
        return codes, None, validator

    if system in ("whole_dbscan", "pipeline_no_rules"):
        try:
            import config as cfg
        except ImportError as exc:
            raise RuntimeError("src/config.py is required for cloud-based baselines") from exc
        # Both cloud-based baselines work from the saved preprocessed cloud. Missing
        # input files are reported by the caller as a skipped scene/system pair.
        pcd, global_stats = _load_input_cloud(scene)
        function = (
            baselines.whole_cloud_dbscan
            if system == "whole_dbscan"
            else baselines.pipeline_no_rules
        )
        codes = function(pcd, cfg, global_stats)
        return codes, scene["preprocessed_path"], validator

    raise ValueError(f"unknown system: {system}")


def _make_record(scene: dict, system: str, metrics: dict, source_path: Path | None) -> dict:
    iou = [None if value is None else float(value) for value in metrics["iou"]]
    record = {
        "scene": scene["name"],
        "system": system,
        "system_title": SYSTEM_TITLES[system],
        "held_out": scene["held_out"],
        "annotation_status": scene["annotation_status"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {
            "cm": np.asarray(metrics["cm"], dtype=int).tolist(),
            "n_valid": int(metrics["n_valid"]),
            "iou": iou,
            "miou_4": metrics["miou_4"],
            "miou_6": metrics["miou_6"],
            "overall_accuracy": float(metrics["overall_accuracy"]),
            "support": [int(value) for value in metrics["support"]],
            "accuracy": [
                None if value is None else float(value) for value in metrics["accuracy"]
            ],
        },
        "labels": list(LABELS),
        "eval_classes": list(EVAL_CLASSES),
        "hashes": {
            "config": _sha256(CONFIG_PATH),
            "ground_truth": _sha256(scene["gt_path"]),
            "prediction": _sha256(source_path),
        },
        "versions": _package_versions(),
        "prediction_path": str(source_path) if source_path else None,
    }
    return record


def _write_result(out_dir: Path, record: dict) -> Path:
    path = out_dir / f"{record['scene']}__{record['system']}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def _order_records(records: list[dict], scene_order=None, system_order=None) -> list[dict]:
    scene_rank = {name: index for index, name in enumerate(scene_order or [])}
    system_rank = SYSTEM_ORDER

    def key(record):
        scene = record.get("scene", "")
        system = record.get("system", "")
        return (
            scene_rank.get(scene, len(scene_rank)),
            system_rank.get(system, len(system_rank)),
            scene,
            system,
        )

    return sorted(records, key=key)


def collect_results(
    out_dir: Path, new_records: list[dict] | None = None, scene_order=None, system_order=None
) -> list[dict]:
    """Merge freshly computed records with existing JSON results in ``out_dir``."""
    found: dict[tuple[str, str], dict] = {}
    if out_dir.is_dir():
        for path in sorted(out_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                _warn(f"ignoring unreadable result file {path}")
                continue
            if not isinstance(data, dict) or "metrics" not in data or "system" not in data:
                continue
            key = (str(data.get("scene", path.stem)), str(data["system"]))
            found[key] = data
    for record in new_records or []:
        found[(record["scene"], record["system"])] = record
    return _order_records(list(found.values()), scene_order, system_order)


def _mean_or_none(values):
    numbers = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                numbers.append(number)
    return sum(numbers) / len(numbers) if numbers else None


def _metric_values(record: dict) -> dict[str, float | int | None]:
    raw_metrics = record.get("metrics")
    metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
    iou = metrics.get("iou") or []
    return {
        "mIoU (4)": metrics.get("miou_4"),
        "floor": iou[0] if len(iou) > 0 else None,
        "ceiling": iou[1] if len(iou) > 1 else None,
        "wall": iou[2] if len(iou) > 2 else None,
        "furniture": iou[3] if len(iou) > 3 else None,
        "mIoU (6)": metrics.get("miou_6"),
        "OA": metrics.get("overall_accuracy"),
        "valid pts": metrics.get("n_valid"),
    }


def _fmt_cell(value, placeholder="n/a") -> str:
    if value is None:
        return placeholder
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.4f}"


def _mean_values(rows: list[dict]) -> dict[str, float | int | None]:
    values = {
        column: _mean_or_none([_metric_values(row)[column] for row in rows])
        for column in METRIC_COLUMNS
    }
    count = values["valid pts"]
    if count is not None and float(count).is_integer():
        values["valid pts"] = int(count)
    return values


def _mean_row(label: str, system: str, rows: list[dict]) -> dict:
    selected = [row for row in rows if row.get("system") == system]
    return {
        "scene": label,
        "system": system,
        "values": _mean_values(selected),
        "count": len(selected),
    }


def _system_title(system) -> str:
    name = str(system or "?")
    return SYSTEM_TITLES.get(name, name)


def _table_rows(records: list[dict], systems) -> list[dict]:
    rows = []
    for record in records:
        title = _system_title(record.get("system"))
        rows.append(
            {
                "scene": str(record.get("scene") or "?"),
                "system": title,
                "values": _metric_values(record),
            }
        )
    return rows


def _write_summary_csv(out_dir: Path, records: list[dict], systems) -> Path:
    path = out_dir / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)

        def emit(label, system, values, held_out=""):
            writer.writerow(
                [label, system, held_out] + [_fmt_cell(values[name]) for name in METRIC_COLUMNS]
            )

        for record in records:
            values = _metric_values(record)
            emit(
                str(record.get("scene") or "?"),
                _system_title(record.get("system")),
                values,
                "true" if record.get("held_out") else "false",
            )
        for system in systems:
            for label, only_held_out in (("MEAN", False), ("MEAN (held-out)", True)):
                selected = [
                    row
                    for row in records
                    if row.get("system") == system
                    and (not only_held_out or bool(row.get("held_out")))
                ]
                values = _mean_values(selected)
                emit(
                    label,
                    _system_title(system),
                    values,
                    "true" if only_held_out else "mixed",
                )
    return path


def _write_confusion_figure(out_dir: Path, records: list[dict], systems) -> Path | None:
    try:
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
    except ImportError:
        _warn("matplotlib is not installed; skipping confusion_matrices.png")
        return None

    measured_systems = [system for system in systems if any(r.get("system") == system for r in records)]
    if not measured_systems:
        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.axis("off")
        ax.text(0.5, 0.5, "No evaluation results yet", ha="center", va="center", fontsize=14)
        fig.savefig(out_dir / "confusion_matrices.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        return out_dir / "confusion_matrices.png"

    fig, axes = plt.subplots(
        1, len(measured_systems), figsize=(4.6 * len(measured_systems), 4.4), squeeze=False
    )
    for ax, system in zip(axes[0], measured_systems):
        total = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
        selected = [row for row in records if row.get("system") == system]
        for row in selected:
            cm = np.asarray(row.get("metrics", {}).get("cm"), dtype=int)
            if cm.shape == (N_CLASSES, N_CLASSES):
                total += cm
        n_valid = int(sum(int(row.get("metrics", {}).get("n_valid", 0) or 0) for row in selected))
        image = ax.imshow(total, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{SYSTEM_TITLES.get(system, system)}\n{n_valid} valid pts", fontsize=10)
        ax.set_xticks(range(N_CLASSES), LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(N_CLASSES), LABELS, fontsize=8)
        ax.set_xlabel("predicted")
        ax.set_ylabel("ground truth")
        for row in range(N_CLASSES):
            for col in range(N_CLASSES):
                ax.text(col, row, str(total[row, col]), ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Confusion matrices (GT codes 4/5 ignored; summed over scenes)", fontsize=11)
    fig.tight_layout()
    path = out_dir / "confusion_matrices.png"
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _markdown_row(
    label: str, system: str, values: Mapping[str, object], placeholder="n/a"
) -> str:
    return "| " + " | ".join(
        [label, system] + [_fmt_cell(values[name], placeholder) for name in METRIC_COLUMNS]
    ) + " |"


def build_readme_section(
    records: list[dict], systems, scenes: list[dict] | None = None
) -> str:
    """Build the text that lives between the two EVAL_RESULTS markers."""
    records = _order_records(records, [s["name"] for s in (scenes or [])], systems)
    ordered_systems = sorted(systems, key=lambda system: SYSTEM_ORDER.get(system, 99))
    lines = ["## Evaluation", "", PROTOCOL_TEXT, ""]

    if not records:
        scene_names = [scene["name"] for scene in (scenes or [])] or [
            "SampleRoomScan",
            "SampleRoomScan2",
            "SyntheticRoom",
        ]
        lines.append(STATUS_TEXT)
        lines.append("")
        lines.append(TABLE_HEADER)
        lines.append(TABLE_RULE)
        for name in scene_names:
            for system in ordered_systems:
                values = {column: "TBD" for column in METRIC_COLUMNS}
                lines.append(_markdown_row(name, SYSTEM_TITLES[system], values, "TBD"))
        for system in ordered_systems:
            values = {column: "TBD" for column in METRIC_COLUMNS}
            lines.append(_markdown_row("MEAN (held-out scenes)", SYSTEM_TITLES[system], values, "TBD"))
    else:
        lines.append(TABLE_HEADER)
        lines.append(TABLE_RULE)
        for row in _table_rows(records, systems):
            lines.append(_markdown_row(row["scene"], row["system"], row["values"]))
        for system in ordered_systems:
            if not any(record.get("system") == system for record in records):
                continue
            overall = _mean_row("MEAN", system, records)
            held_out = _mean_row(
                "MEAN (held-out scenes)",
                system,
                [row for row in records if row.get("held_out")],
            )
            lines.append(_markdown_row(overall["scene"], SYSTEM_TITLES[system], overall["values"]))
            lines.append(_markdown_row(held_out["scene"], SYSTEM_TITLES[system], held_out["values"]))

    lines.extend(["", REPRODUCE_TEXT, "", LIMITATIONS_TEXT.rstrip(), ""])
    return "\n".join(lines)


def replace_readme_section(section: str, readme_path: Path | None = None) -> bool:
    """Replace only the text between the markers; preserve the markers themselves."""
    path = readme_path or README_PATH
    text = path.read_text(encoding="utf-8")
    if text.count(MARKER_START) != 1 or text.count(MARKER_END) != 1:
        raise RuntimeError(f"{path}: expected exactly one start and one end marker")
    start = text.index(MARKER_START) + len(MARKER_START)
    end = text.index(MARKER_END)
    if end < start:
        raise RuntimeError(f"{path}: EVAL_RESULTS markers are out of order")
    updated = text[:start] + "\n" + section.strip("\n") + "\n" + text[end:]
    path.write_text(updated, encoding="utf-8")
    return updated != text


def run(args) -> dict:
    gt_dir = _resolve(args.ground_truth_dir)
    out_dir = _resolve(args.out)
    manifest = _load_manifest(gt_dir)
    scenes = _select_scenes(manifest, args.scene if not args.all else [], gt_dir)
    if not scenes:
        _warn("no scenes selected; pass --scene NAME or --all with a manifest")
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    new_records: list[dict] = []
    for scene in scenes:
        if not scene["gt_path"].is_file():
            _warn(
                f"skipping {scene['name']}: no labels at {scene['gt_path']} "
                f"(annotation_status={scene['annotation_status']})"
            )
            continue
        if args.dry_run:
            for system in args.systems:
                _warn(f"would evaluate {scene['name']}/{system} (dry run)")
            continue
        try:
            gt = _load_ground_truth(scene["gt_path"])
        except Exception as exc:
            _warn(f"skipping {scene['name']}: invalid ground truth: {exc}")
            continue

        for system in args.systems:
            try:
                if system == "spatiallens":
                    prediction, source_path = _spatiallens_prediction(scene, len(gt))
                    validator = None
                else:
                    prediction, source_path, validator = _baseline_prediction(
                        system, scene, len(gt)
                    )
                prediction = _validate_prediction(
                    prediction, len(gt), f"{scene['name']}/{system}", validator
                )
                metrics = eval_metrics.evaluate(gt, prediction)
                record = _make_record(scene, system, metrics, source_path)
            except Exception as exc:
                _warn(f"skipping {scene['name']}/{system}: {exc}")
                continue

            new_records.append(record)
            path = _write_result(out_dir, record)
            print(f"wrote {path}")

    records = collect_results(
        out_dir,
        [] if args.dry_run else new_records,
        [scene["name"] for scene in scenes],
        args.systems,
    )
    if not args.dry_run:
        summary_path = _write_summary_csv(out_dir, records, args.systems)
        figure_path = _write_confusion_figure(out_dir, records, args.systems)
        print(f"wrote {summary_path}")
        if figure_path:
            print(f"wrote {figure_path}")

    section = build_readme_section(records, args.systems, scenes)
    if args.dry_run:
        print(section)
    elif args.write_readme:
        changed = replace_readme_section(section)
        print(f"{'updated' if changed else 'unchanged'} results section in {README_PATH}")
    return {"scenes": scenes, "new_records": new_records, "records": records, "section": section}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate SpatialLens and baselines against manually painted labels."
    )
    parser.add_argument("--scene", action="append", default=[], metavar="NAME",
                        help="Evaluate one named scene; repeat for several scenes.")
    parser.add_argument("--all", action="store_true", help="Evaluate every scene in the manifest.")
    parser.add_argument(
        "--systems", nargs="+", choices=SYSTEMS,
        default=["spatiallens", "floor_only", "whole_dbscan"],
        help="Systems to evaluate (default: spatiallens floor_only whole_dbscan).",
    )
    parser.add_argument(
        "--ground-truth-dir", default="annotations",
        help="Directory with manifest.json and <scene>_labels.npy (default: annotations).",
    )
    parser.add_argument("--out", default="results", help="Result directory (default: results).")
    parser.add_argument(
        "--write-readme", action="store_true",
        help="Replace the README section between the EVAL_RESULTS markers.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print planned work and the README replacement without writing any files.",
    )
    args = parser.parse_args(argv)
    if not args.all and not args.scene:
        parser.error("provide --scene NAME or --all")
    return args


def main(argv=None) -> int:
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
