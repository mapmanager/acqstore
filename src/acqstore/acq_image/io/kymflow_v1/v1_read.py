"""Read-only accessors for kymflow v1 on-disk artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from acqstore.acq_image.io.kymflow_v1.discover import source_tif_path


def stem_json_path(source_dir: Path, rel_tif: str) -> Path:
    """Return v1 ``<stem>.json`` path beside the source TIFF.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute stem JSON path.
    """
    return source_tif_path(source_dir, rel_tif).with_suffix(".json")


def flow_analysis_json_path(source_dir: Path, rel_tif: str) -> Path:
    """Return ``flow-analysis/<stem>_kymanalysis.json`` path.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute flow-analysis JSON path.
    """
    src_tif = source_tif_path(source_dir, rel_tif)
    return src_tif.parent / "flow-analysis" / f"{src_tif.stem}_kymanalysis.json"


def flow_analysis_csv_path(source_dir: Path, rel_tif: str) -> Path:
    """Return ``flow-analysis/<stem>_kymanalysis.csv`` path.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Absolute flow-analysis CSV path.
    """
    src_tif = source_tif_path(source_dir, rel_tif)
    return src_tif.parent / "flow-analysis" / f"{src_tif.stem}_kymanalysis.csv"


def _load_json_object(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk.

    Args:
        path: JSON file path.

    Returns:
        Parsed object.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If the JSON is not an object.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 JSON must be an object: {path}")
    return raw


def load_experiment_metadata(source_dir: Path, rel_tif: str) -> dict[str, Any]:
    """Load ``experiment_metadata`` from v1 stem JSON.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Experiment metadata mapping (empty when the key is absent).

    Raises:
        FileNotFoundError: If the stem JSON is missing.
        ValueError: If JSON shape is invalid.
    """
    raw = _load_json_object(stem_json_path(source_dir, rel_tif))
    meta = raw.get("experiment_metadata")
    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise ValueError(
            f"v1 experiment_metadata must be an object: "
            f"{stem_json_path(source_dir, rel_tif)}"
        )
    return dict(meta)


def load_rois_raw(source_dir: Path, rel_tif: str) -> list[dict[str, Any]]:
    """Load the raw ``rois`` list from v1 stem JSON.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        List of raw ROI dictionaries.

    Raises:
        FileNotFoundError: If the stem JSON is missing.
        ValueError: If ``rois`` is missing or not a list of objects.
    """
    path = stem_json_path(source_dir, rel_tif)
    raw = _load_json_object(path)
    rois = raw.get("rois")
    if rois is None:
        return []
    if not isinstance(rois, list):
        raise ValueError(f"v1 rois must be a list: {path}")
    if any(not isinstance(item, dict) for item in rois):
        raise ValueError(f"v1 rois entries must be objects: {path}")
    return [dict(item) for item in rois]


def load_file_accepted(source_dir: Path, rel_tif: str) -> bool | None:
    """Load file-level ``accepted`` from flow-analysis JSON when present.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Accepted flag, or ``None`` when the flow-analysis JSON is missing.

    Raises:
        ValueError: If JSON is present but ``accepted`` is missing/invalid.
    """
    path = flow_analysis_json_path(source_dir, rel_tif)
    if not path.is_file():
        return None
    raw = _load_json_object(path)
    if "accepted" not in raw:
        raise ValueError(f"v1 flow-analysis JSON missing 'accepted': {path}")
    accepted = raw["accepted"]
    if not isinstance(accepted, bool):
        raise ValueError(
            f"v1 flow-analysis 'accepted' must be bool, "
            f"got {type(accepted).__name__}: {path}"
        )
    return accepted


def load_flow_analysis_metadata(
    source_dir: Path,
    rel_tif: str,
) -> dict[int, dict[str, Any]] | None:
    """Load per-ROI ``analysis_metadata`` from flow-analysis JSON.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Mapping ``roi_id -> metadata``, or ``None`` when the JSON is missing.

    Raises:
        ValueError: If JSON shape is invalid.
    """
    path = flow_analysis_json_path(source_dir, rel_tif)
    if not path.is_file():
        return None
    raw = _load_json_object(path)
    meta_obj = raw.get("analysis_metadata")
    if not isinstance(meta_obj, dict):
        raise ValueError(f"v1 flow-analysis missing analysis_metadata object: {path}")

    out: dict[int, dict[str, Any]] = {}
    for key, value in meta_obj.items():
        if not isinstance(value, dict):
            raise ValueError(f"analysis_metadata[{key!r}] must be an object: {path}")
        if "roi_id" in value:
            roi_id = int(value["roi_id"])
        else:
            roi_id = int(key)
        out[roi_id] = dict(value)
    return out


def load_flow_analysis_csv(source_dir: Path, rel_tif: str) -> pd.DataFrame | None:
    """Load the flow-analysis CSV when present.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        DataFrame, or ``None`` when the CSV is missing.

    Raises:
        ValueError: If required columns are missing.
    """
    path = flow_analysis_csv_path(source_dir, rel_tif)
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    required = ("roi_id", "channel", "time", "velocity", "delt")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"flow-analysis CSV missing columns {missing}: {path}")
    return frame


def load_velocity_events(
    source_dir: Path,
    rel_tif: str,
) -> dict[int, list[dict[str, Any]]] | None:
    """Load ``velocity_events`` from flow-analysis JSON when present.

    Args:
        source_dir: v1 folder root.
        rel_tif: Relative TIFF path.

    Returns:
        Mapping ``roi_id -> event list``, empty mapping when the key is absent,
        or ``None`` when the JSON file is missing.

    Raises:
        ValueError: If JSON shape is invalid.
    """
    path = flow_analysis_json_path(source_dir, rel_tif)
    if not path.is_file():
        return None
    raw = _load_json_object(path)
    events_obj = raw.get("velocity_events")
    if events_obj is None:
        return {}
    if not isinstance(events_obj, dict):
        raise ValueError(f"v1 velocity_events must be an object: {path}")

    out: dict[int, list[dict[str, Any]]] = {}
    for key, value in events_obj.items():
        if not isinstance(value, list):
            raise ValueError(f"velocity_events[{key!r}] must be a list: {path}")
        if any(not isinstance(item, dict) for item in value):
            raise ValueError(f"velocity_events[{key!r}] entries must be objects: {path}")
        if not value:
            continue
        out[int(key)] = [dict(item) for item in value]
    return out
