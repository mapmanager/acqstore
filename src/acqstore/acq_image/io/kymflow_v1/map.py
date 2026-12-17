"""Pure mapping helpers from kymflow v1 records to AcqStore runtime values."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from acqstore.acq_image.analysis.velocity_analysis.radon_core import (
    velocity_summary_from_array,
)
from acqstore.acq_image.metadata import EXPERIMENT_METADATA_SCHEMA
from acqstore.schema import ValueType
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    KYMFLOW_V1_VELOCITY_SOURCE,
    VELOCITY_SOURCE_SUMMARY_KEY,
)

DEFAULT_CHANNEL_MAP: dict[int, int] = {1: 0}
DEFAULT_POINT_EVENT_DURATION_SEC = 0.1

V1_EVENT_TYPE_TO_V2: dict[str, str] = {
    "baseline_rise": "rise",
    "baseline_drop": "fall",
    "nan_gap": "nan_gap",
    "User Added": "user",
}

RoiMode = Literal["first", "all"]


def _map_v1_metadata_value(value_type: ValueType, value: object) -> object:
    """Convert one lenient v1 metadata value to its strict AcqStore type.

    These are the conversion rules AcqStore applied to all experiment metadata
    before ``ExperimentMetadata`` became a strict pydantic model. They now apply
    only to KymFlow v1 input.

    Args:
        value_type: Target semantic type from ``EXPERIMENT_METADATA_SCHEMA``.
        value: Raw value from v1 JSON.

    Returns:
        Converted value. Types without a v1 conversion rule pass through
        unchanged and are validated strictly by ``ExperimentMetadata``.

    Raises:
        ValueError: If a numeric value cannot be converted.
    """
    if value_type is ValueType.STR:
        return "" if value is None else str(value).strip()
    if value_type not in (ValueType.INT, ValueType.FLOAT):
        return value
    # v1 used None or a blank string for "no value" in numeric fields.
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        float_value = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a number, got {value!r}") from exc
    if value_type is ValueType.FLOAT:
        return float_value
    int_value = int(float_value)
    if float_value != int_value:
        raise ValueError(f"expected an integer, got {value!r}")
    return int_value


def map_v1_experiment_metadata(raw: dict[str, Any]) -> dict[str, Any]:
    """Map v1 ``experiment_metadata`` to strict ``ExperimentMetadata`` values.

    v1 stored metadata loosely (``None`` strings, blank numbers, numbers as
    strings). Known fields are converted to the types ``ExperimentMetadata``
    requires. Unknown keys pass through unchanged, so applying the result as a
    metadata patch still rejects them.

    Args:
        raw: v1 ``experiment_metadata`` mapping.

    Returns:
        New mapping suitable for ``apply_metadata_patch("experiment_metadata", ...)``.

    Raises:
        ValueError: If a known field's value cannot be converted; the message
            names the v1 key.
    """
    fields_by_name = {field.name: field for field in EXPERIMENT_METADATA_SCHEMA.fields}
    mapped: dict[str, Any] = {}
    for key, value in raw.items():
        field = fields_by_name.get(key)
        if field is None:
            mapped[key] = value
            continue
        try:
            mapped[key] = _map_v1_metadata_value(field.value_type, value)
        except ValueError as exc:
            raise ValueError(f"Invalid v1 experiment_metadata field {key!r}: {exc}") from exc
    return mapped


def map_v1_roi_to_rect(raw_roi: dict[str, Any]) -> dict[str, Any]:
    """Map one v1 ROI dict into current rect fields.

    Supports two dialects:

    - Flat: ``id``, ``dim0_*``, ``dim1_*``, ``name``, ``note``
    - XY rect: ``roi_id``, ``roi_type="rect"``, ``data.{x0,x1,y0,y1}``

    Coordinate map for XY dialect (kymograph shape ``[T, X]``):
    ``y -> row (dim0 / time)``, ``x -> col (dim1 / space)``.

    Args:
        raw_roi: One ROI object from v1 ``rois``.

    Returns:
        Dict with ``roi_id``, ``name``, ``note``, ``dim0_start``, ``dim0_stop``,
        ``dim1_start``, ``dim1_stop``, ``dialect``.

    Raises:
        ValueError: If the ROI dialect/fields are unsupported or invalid.
    """
    name = str(raw_roi.get("name", "") or "")
    note = str(raw_roi.get("note", "") or "")

    if "roi_type" in raw_roi or "data" in raw_roi:
        roi_type = raw_roi.get("roi_type")
        if roi_type != "rect":
            raise ValueError(f"Unsupported v1 roi_type {roi_type!r}; expected 'rect'")
        if "roi_id" not in raw_roi:
            raise ValueError("XY v1 ROI missing 'roi_id'")
        data = raw_roi.get("data")
        if not isinstance(data, dict):
            raise ValueError("XY v1 ROI 'data' must be an object")
        required = ("x0", "x1", "y0", "y1")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"XY v1 ROI data missing keys: {missing}")
        return {
            "dialect": "xy_rect",
            "roi_id": int(raw_roi["roi_id"]),
            "name": name,
            "note": note,
            "dim0_start": int(data["y0"]),
            "dim0_stop": int(data["y1"]),
            "dim1_start": int(data["x0"]),
            "dim1_stop": int(data["x1"]),
        }

    required_flat = (
        "id",
        "dim0_start",
        "dim0_stop",
        "dim1_start",
        "dim1_stop",
    )
    missing_flat = [key for key in required_flat if key not in raw_roi]
    if missing_flat:
        raise ValueError(
            f"Unrecognized v1 ROI dialect; missing flat keys {missing_flat} "
            f"and not an XY rect. keys={sorted(raw_roi.keys())}"
        )
    return {
        "dialect": "flat",
        "roi_id": int(raw_roi["id"]),
        "name": name,
        "note": note,
        "dim0_start": int(raw_roi["dim0_start"]),
        "dim0_stop": int(raw_roi["dim0_stop"]),
        "dim1_start": int(raw_roi["dim1_start"]),
        "dim1_stop": int(raw_roi["dim1_stop"]),
    }


def select_roi_ids(
    mapped_rois: list[dict[str, Any]],
    *,
    roi_mode: RoiMode,
) -> tuple[list[int], list[int]]:
    """Select ROI ids to import.

    ``first`` means the minimum v1 ``roi_id``.

    Args:
        mapped_rois: Mapped ROI dicts from :func:`map_v1_roi_to_rect`.
        roi_mode: ``first`` or ``all``.

    Returns:
        Tuple ``(selected_ids, skipped_ids)`` both sorted ascending.

    Raises:
        ValueError: If ``roi_mode`` is unknown or no ROIs are present.
    """
    if not mapped_rois:
        raise ValueError("No v1 ROIs available to select")
    all_ids = sorted({int(item["roi_id"]) for item in mapped_rois})
    if roi_mode == "all":
        return all_ids, []
    if roi_mode == "first":
        first_id = min(all_ids)
        skipped = [roi_id for roi_id in all_ids if roi_id != first_id]
        return [first_id], skipped
    raise ValueError(f"Unsupported roi_mode {roi_mode!r}; expected 'first' or 'all'")


def map_flow_csv_to_radon_tables(
    frame: pd.DataFrame,
    *,
    channel_map: dict[int, int],
    source_label: str,
) -> dict[tuple[int, int], pd.DataFrame]:
    """Map v1 flow-analysis CSV rows into current radon_velocity tables.

    Args:
        frame: Flow-analysis CSV as a DataFrame.
        channel_map: v1 channel label -> AcqStore 0-based channel.
        source_label: Path or label used in error messages.

    Returns:
        Mapping ``(channel_v2, roi_id) -> DataFrame`` with columns
        ``time_s``, ``time_index``, ``theta_deg``, ``velocity``.

    Raises:
        ValueError: If channel mapping or delt values are invalid.
    """
    tables: dict[tuple[int, int], pd.DataFrame] = {}
    for (v1_channel, roi_id), group in frame.groupby(["channel", "roi_id"], sort=True):
        v1_channel_i = int(v1_channel)
        roi_id_i = int(roi_id)
        if v1_channel_i not in channel_map:
            raise ValueError(
                f"Unsupported v1 channel {v1_channel_i} in {source_label}; "
                f"known map={channel_map}"
            )
        channel_v2 = int(channel_map[v1_channel_i])

        time_s = pd.to_numeric(group["time"], errors="coerce")
        delt = pd.to_numeric(group["delt"], errors="coerce")
        if delt.isna().any() or (delt <= 0).any():
            raise ValueError(
                f"Invalid delt values in {source_label} for roi_id={roi_id_i}"
            )
        velocity = pd.to_numeric(group["velocity"], errors="coerce")
        time_index = np.round(
            time_s.to_numpy(dtype=float) / delt.to_numpy(dtype=float)
        )

        table = pd.DataFrame(
            {
                "time_s": time_s.to_numpy(dtype=float),
                "time_index": time_index.astype(float),
                "theta_deg": np.full(len(group), np.nan, dtype=float),
                "velocity": velocity.to_numpy(dtype=float),
            }
        )
        tables[(channel_v2, roi_id_i)] = table.reset_index(drop=True)
    return tables


def parse_analyzed_at_to_summary_fields(analyzed_at: str) -> tuple[str, str]:
    """Convert v1 ISO ``analyzed_at`` into AcqStore summary date/time strings.

    Args:
        analyzed_at: ISO-8601 timestamp from flow-analysis JSON.

    Returns:
        Tuple ``(analysis_date, analysis_time)`` as ``YYMMDD`` and
        ``HH:MM:SS.mmm``.

    Raises:
        ValueError: If ``analyzed_at`` cannot be parsed.
    """
    text = str(analyzed_at).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        when = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid analyzed_at {analyzed_at!r}") from exc
    when = when.replace(tzinfo=None)
    analysis_date = when.strftime("%y%m%d")
    analysis_time = f"{when.strftime('%H:%M:%S')}.{when.microsecond // 1000:03d}"
    return analysis_date, analysis_time


def velocity_summary_from_table(
    table: pd.DataFrame,
    *,
    analyzed_at: str,
    analysis_version: int,
) -> dict[str, Any]:
    """Build a radon_velocity summary dict from an imported table.

    Args:
        table: Mapped radon_velocity table.
        analyzed_at: Original v1 analysis timestamp.
        analysis_version: Current radon analysis version to store.

    Returns:
        Summary dictionary including date/time, version, and velocity stats.
    """
    analysis_date, analysis_time = parse_analyzed_at_to_summary_fields(analyzed_at)
    summary = velocity_summary_from_array(table["velocity"].to_numpy(dtype=float))
    return {
        "analysis_date": analysis_date,
        "analysis_time": analysis_time,
        "analysis_version": analysis_version,
        VELOCITY_SOURCE_SUMMARY_KEY: KYMFLOW_V1_VELOCITY_SOURCE,
        **summary,
    }


def map_v1_event_type(raw_event_type: object) -> str:
    """Map a v1 event_type string to a current EventType value.

    Args:
        raw_event_type: Value from v1 ``event_type``.

    Returns:
        Current EventType string value.

    Raises:
        ValueError: If the v1 type is unknown.
    """
    key = str(raw_event_type)
    if key not in V1_EVENT_TYPE_TO_V2:
        raise ValueError(f"Unsupported v1 event_type: {raw_event_type!r}")
    return V1_EVENT_TYPE_TO_V2[key]


def map_v1_event_to_x_interval(
    raw_event: dict[str, Any],
    *,
    point_event_duration_sec: float,
) -> tuple[float, float]:
    """Map one v1 event to current ``(x0, x1)`` plot-time coordinates.

    Point-like events (``t_end`` null or equal to ``t_start``) expand by
    ``point_event_duration_sec``.

    Args:
        raw_event: One v1 velocity event object.
        point_event_duration_sec: Duration used to expand point events.

    Returns:
        Tuple ``(x0, x1)`` with ``x0 != x1``.

    Raises:
        ValueError: If required times are missing or invalid.
    """
    if "t_start" not in raw_event or raw_event["t_start"] is None:
        raise ValueError(f"v1 event missing t_start: {raw_event!r}")
    x0 = float(raw_event["t_start"])
    t_end = raw_event.get("t_end")
    if t_end is None:
        x1 = x0 + float(point_event_duration_sec)
    else:
        x1 = float(t_end)
        if x1 == x0:
            x1 = x0 + float(point_event_duration_sec)
    if x0 == x1:
        raise ValueError(f"mapped event interval still has x0==x1: {raw_event!r}")
    return x0, x1


def rect_roi_sidecar_dict(mapped: dict[str, Any]) -> dict[str, Any]:
    """Build an AcqStore RectROI ``to_dict`` payload from a mapped v1 ROI.

    Used so ``RoiSet.from_list`` can preserve the original v1 ``roi_id``.

    Args:
        mapped: Output of :func:`map_v1_roi_to_rect`.

    Returns:
        Strict RectROI serialization dictionary.
    """
    return {
        "roi_id": int(mapped["roi_id"]),
        "roi_type": "rectroi",
        "version": "1.0",
        "name": str(mapped["name"]),
        "note": str(mapped["note"]),
        "data": {
            "row_start": int(mapped["dim0_start"]),
            "row_stop": int(mapped["dim0_stop"]),
            "col_start": int(mapped["dim1_start"]),
            "col_stop": int(mapped["dim1_stop"]),
        },
    }
