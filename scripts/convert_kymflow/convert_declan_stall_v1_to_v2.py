"""Convert Declan stall kymflow v1 folder layout into current AcqStore layout.

This is a one-off migration script for a fixed dataset. Paths and pass toggles
are hard-coded below (no CLI). ``SRC_V1`` is read-only; writes go only to
``DST_V2`` (currently the ``declan-stall-v3`` folder).

Pass plan:
  0 - Mirror raw ``*.tif`` and Olympus ``*.txt`` (same relative hierarchy)
  1 - Sidecar shell: experiment metadata (incl. accepted) -> ``*.tif.json`` via AcqImage.save()
  2 - ROIs (``TRANSFER_ROI_ID`` only; drops other v1 ROIs)
  3 - Velocity analysis for ``TRANSFER_ROI_ID`` only (no Radon re-run)
  4 - Event analysis for ``TRANSFER_ROI_ID`` only
  Final - Emit a top-level ``_rel_path`` CSV under ``DST_V2``

Run from the acqstore repo root::

    uv run python scripts/convert_kymflow/convert_declan_stall_v1_to_v2.py
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Hard-coded dataset paths and run config
# ---------------------------------------------------------------------------

SRC_V1 = Path(
    "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v1"
)
DST_V2 = Path(
    "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v3"
)
MANIFEST_CSV = SRC_V1 / "declan-random-v1.csv"

# True: convert only rows in MANIFEST_CSV. False: all ``*.tif`` under SRC_V1.
USE_MANIFEST_ONLY = False

# Only transfer this v1 ROI into the destination (drops ROI 2 geometry/velocity).
TRANSFER_ROI_ID = 1

RUN_PASS0_MIRROR_RAW = True
RUN_PASS1_SIDECAR_SHELL = True
RUN_PASS2_ROIS = True
RUN_PASS3_VELOCITY = True
RUN_PASS4_EVENTS = True
RUN_FINAL_MANIFEST_CSV = False

# v1 flow-analysis uses 1-based channel labels for this 1-channel dataset.
V1_CHANNEL_TO_V2 = {1: 0}

# Point-like v1 events (t_end null) become [t_start, t_start + epsilon].
POINT_EVENT_DURATION_SEC = 0.1

# First-pass type map. Ignores v1 note/machine_type/user_type/score_peak/strength.
V1_EVENT_TYPE_TO_V2 = {
    "baseline_rise": "rise",
    "baseline_drop": "fall",
    "nan_gap": "nan_gap",
    "User Added": "user",
}

# When True, Pass 0 overwrites existing dst tif/txt. When False, skip existing.
PASS0_OVERWRITE = False


def iter_rel_tif_paths(*, use_manifest_only: bool) -> list[str]:
    """Return relative ``*.tif`` paths under ``SRC_V1`` to convert.

    Args:
        use_manifest_only: When true, read ``_rel_path`` from ``MANIFEST_CSV``.
            When false, discover all ``*.tif`` under ``SRC_V1`` (excluding
            nested helper folders that are not acquisition trees).

    Returns:
        Sorted list of relative path strings using ``/`` separators.

    Raises:
        FileNotFoundError: If the manifest is required but missing.
        ValueError: If the manifest is missing ``_rel_path`` or a row is bad.
    """
    if use_manifest_only:
        if not MANIFEST_CSV.is_file():
            raise FileNotFoundError(f"Manifest not found: {MANIFEST_CSV}")
        with MANIFEST_CSV.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "_rel_path" not in reader.fieldnames:
                raise ValueError(f'Manifest missing required column "_rel_path": {MANIFEST_CSV}')
            rel_paths: list[str] = []
            seen: set[str] = set()
            for row_index, row in enumerate(reader, start=2):
                raw = row.get("_rel_path")
                if raw is None or not str(raw).strip():
                    raise ValueError(f"Blank _rel_path at manifest row {row_index}")
                rel = str(raw).strip().replace("\\", "/")
                if rel in seen:
                    continue
                seen.add(rel)
                rel_paths.append(rel)
            return sorted(rel_paths)

    rel_paths = []
    for path in sorted(SRC_V1.rglob("*.tif")):
        if any(part.startswith(".") for part in path.parts):
            continue
        if "cudmore_stalls" in path.parts:
            continue
        rel_paths.append(path.relative_to(SRC_V1).as_posix())
    return rel_paths


def pass0_mirror_raw(rel_tif_paths: list[str], *, overwrite: bool) -> dict[str, int]:
    """Copy ``*.tif`` and sibling ``*.txt`` from ``_v1`` into ``_v2``.

    Does not copy analysis folders, stem ``*.json``, or any other sidecars.

    Args:
        rel_tif_paths: Relative tif paths under ``SRC_V1``.
        overwrite: When true, replace existing destination files.

    Returns:
        Counts: ``tif_copied``, ``tif_skipped``, ``txt_copied``, ``txt_skipped``,
        ``txt_missing``, ``errors``.
    """
    counts = {
        "tif_copied": 0,
        "tif_skipped": 0,
        "txt_copied": 0,
        "txt_skipped": 0,
        "txt_missing": 0,
        "errors": 0,
    }
    DST_V2.mkdir(parents=True, exist_ok=True)

    for rel in rel_tif_paths:
        src_tif = SRC_V1 / rel
        dst_tif = DST_V2 / rel
        src_txt = src_tif.with_suffix(".txt")
        dst_txt = dst_tif.with_suffix(".txt")

        try:
            if not src_tif.is_file():
                print(f"ERROR missing src tif: {src_tif}")
                counts["errors"] += 1
                continue

            dst_tif.parent.mkdir(parents=True, exist_ok=True)

            if dst_tif.exists() and not overwrite:
                counts["tif_skipped"] += 1
            else:
                shutil.copy2(src_tif, dst_tif)
                counts["tif_copied"] += 1
                print(f"copied tif: {rel}")

            if not src_txt.is_file():
                print(f"WARN missing src txt: {src_txt}")
                counts["txt_missing"] += 1
            elif dst_txt.exists() and not overwrite:
                counts["txt_skipped"] += 1
            else:
                shutil.copy2(src_txt, dst_txt)
                counts["txt_copied"] += 1
                print(f"copied txt: {Path(rel).with_suffix('.txt').as_posix()}")
        except OSError as exc:
            print(f"ERROR copying {rel}: {exc}")
            counts["errors"] += 1

    return counts


def _v1_stem_json_path(rel_tif: str) -> Path:
    """Return the v1 sidecar path ``<stem>.json`` next to the source TIFF.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Absolute path to the v1 stem JSON sidecar.
    """
    src_tif = SRC_V1 / rel_tif
    return src_tif.with_suffix(".json")


def _v1_flow_analysis_json_path(rel_tif: str) -> Path:
    """Return the v1 ``flow-analysis/<stem>_kymanalysis.json`` path.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Absolute path to the flow-analysis JSON for this acquisition.
    """
    src_tif = SRC_V1 / rel_tif
    return src_tif.parent / "flow-analysis" / f"{src_tif.stem}_kymanalysis.json"


def _load_v1_experiment_metadata(rel_tif: str) -> dict[str, Any]:
    """Load ``experiment_metadata`` from the v1 ``<stem>.json`` sidecar.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Experiment metadata mapping from the v1 sidecar.

    Raises:
        FileNotFoundError: If the v1 stem JSON is missing.
        ValueError: If the sidecar JSON is malformed or missing metadata.
    """
    path = _v1_stem_json_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 stem JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 stem JSON must be an object: {path}")
    meta = raw.get("experiment_metadata")
    if meta is None:
        return {}
    if not isinstance(meta, dict):
        raise ValueError(f"v1 experiment_metadata must be an object: {path}")
    return dict(meta)


def _load_v1_file_accepted(rel_tif: str) -> bool:
    """Load file-level accepted from v1 ``flow-analysis`` JSON.

    The v1 stem ``<stem>.json`` does not encode accept. File-level accept for
    this dataset lives in ``flow-analysis/<stem>_kymanalysis.json``.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Accepted flag from the flow-analysis JSON.

    Raises:
        FileNotFoundError: If the flow-analysis JSON is missing.
        ValueError: If the JSON is malformed or ``accepted`` is missing/invalid.
    """
    path = _v1_flow_analysis_json_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 flow-analysis JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 flow-analysis JSON must be an object: {path}")
    if "accepted" not in raw:
        raise ValueError(f"v1 flow-analysis JSON missing 'accepted': {path}")
    accepted = raw["accepted"]
    if not isinstance(accepted, bool):
        raise ValueError(
            f"v1 flow-analysis 'accepted' must be bool, got {type(accepted).__name__}: {path}"
        )
    return accepted


def pass1_sidecar_shell(rel_tif_paths: list[str]) -> dict[str, int]:
    """Write current ``*.tif.json`` shells from v1 metadata + flow accepted.

    For each destination TIFF:
      - load with current ``AcqImage`` (no analysis tables)
      - apply ``experiment_metadata`` from v1 ``<stem>.json`` plus
        ``accepted`` from v1 ``flow-analysis/*_kymanalysis.json`` in one patch
      - ``save()`` so current code writes ``<stem>.tif.json``

    ROIs and analysis remain empty in this pass.

    Args:
        rel_tif_paths: Relative tif paths under the dataset root.

    Returns:
        Counts: ``saved``, ``errors``.
    """
    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.io.kymflow_v1.map import map_v1_experiment_metadata

    counts = {"saved": 0, "errors": 0}
    for rel in rel_tif_paths:
        dst_tif = DST_V2 / rel
        try:
            if not dst_tif.is_file():
                raise FileNotFoundError(
                    f"Missing dst tif (run Pass 0 first): {dst_tif}"
                )

            experiment_metadata = map_v1_experiment_metadata(
                _load_v1_experiment_metadata(rel)
            )
            accepted = _load_v1_file_accepted(rel)

            acq_image = AcqImage(
                str(dst_tif),
                load_images=False,
                load_analysis_csv=False,
            )
            # One patch owns all file metadata; the flow-analysis flag wins.
            acq_image.apply_metadata_patch(
                "experiment_metadata",
                {**experiment_metadata, "accepted": accepted},
            )
            acq_image.save()
            counts["saved"] += 1
            print(
                f"saved sidecar: {Path(rel).name}.json "
                f"(accepted={accepted}, treatment={experiment_metadata.get('treatment', '')!r})"
            )
        except Exception as exc:
            print(f"ERROR pass1 {rel}: {exc}")
            counts["errors"] += 1
    return counts


def _load_v1_rois_raw(rel_tif: str) -> list[dict[str, Any]]:
    """Load the raw ``rois`` list from v1 ``<stem>.json`` (pure JSON).

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        List of raw ROI dictionaries from the v1 sidecar.

    Raises:
        FileNotFoundError: If the v1 stem JSON is missing.
        ValueError: If the sidecar JSON is malformed or ``rois`` is invalid.
    """
    path = _v1_stem_json_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 stem JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 stem JSON must be an object: {path}")
    rois = raw.get("rois")
    if not isinstance(rois, list):
        raise ValueError(f"v1 'rois' must be a list: {path}")
    if any(not isinstance(item, dict) for item in rois):
        raise ValueError(f"v1 'rois' entries must be objects: {path}")
    return [dict(item) for item in rois]


def _map_v1_roi_to_rect(raw_roi: dict[str, Any]) -> dict[str, Any]:
    """Map one v1 ROI dict into current rect fields (explicit, no AcqStore load).

    Supports two v1 dialects found in this dataset:

    - Flat: ``id``, ``dim0_*``, ``dim1_*``, ``name``, ``note``
    - XY rect: ``roi_id``, ``roi_type="rect"``, ``data.{x0,x1,y0,y1}``,
      ``name``, ``note``

    Coordinate map for XY dialect (kymograph ``header.shape`` is ``[T, X]``):
    ``y -> row (dim0 / time)``, ``x -> col (dim1 / space)``.

    Extra v1 keys (``channel``, ``z``, ``meta``, ``revision``, image stats)
    are intentionally not mapped into current RectROI.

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

    # Dialect A: transitional XY rect envelope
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

    # Dialect B: flat legacy ROI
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


def pass2_rois(rel_tif_paths: list[str]) -> dict[str, int]:
    """Map v1 ROI dialects into current RectROI objects and save sidecars.

    Loads v1 ROI JSON directly, maps explicitly, then creates ROIs through
    ``AcqImage.rois.create_rect_roi`` and ``save()``. Keeps only
    ``TRANSFER_ROI_ID``. Creates that ROI so its allocated ID matches the v1 ID.

    Args:
        rel_tif_paths: Relative tif paths under the dataset root.

    Returns:
        Counts: ``saved``, ``roi_total``, ``errors``.
    """
    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.roi import RectRoiBounds

    counts = {"saved": 0, "roi_total": 0, "errors": 0}
    for rel in rel_tif_paths:
        dst_tif = DST_V2 / rel
        try:
            if not dst_tif.is_file():
                raise FileNotFoundError(
                    f"Missing dst tif (run Pass 0 first): {dst_tif}"
                )

            mapped = [
                item
                for item in (
                    _map_v1_roi_to_rect(raw) for raw in _load_v1_rois_raw(rel)
                )
                if int(item["roi_id"]) == int(TRANSFER_ROI_ID)
            ]
            mapped.sort(key=lambda item: int(item["roi_id"]))
            if not mapped:
                raise ValueError(
                    f"No v1 ROI with roi_id={TRANSFER_ROI_ID} to transfer: {rel}"
                )

            acq_image = AcqImage(
                str(dst_tif),
                load_images=False,
                load_analysis_csv=False,
            )
            acq_image.rois.clear()
            for item in mapped:
                created = acq_image.rois.create_rect_roi(
                    bounds=RectRoiBounds(
                        dim0_start=int(item["dim0_start"]),
                        dim0_stop=int(item["dim0_stop"]),
                        dim1_start=int(item["dim1_start"]),
                        dim1_stop=int(item["dim1_stop"]),
                    ),
                    name=str(item["name"]),
                    note=str(item["note"]),
                )
                expected_id = int(item["roi_id"])
                if created.roi_id != expected_id:
                    raise ValueError(
                        f"ROI id mismatch for {rel}: created {created.roi_id}, "
                        f"expected v1 id {expected_id}"
                    )
                counts["roi_total"] += 1

            acq_image.save()
            counts["saved"] += 1
            dialects = ",".join(sorted({str(item["dialect"]) for item in mapped}))
            print(
                f"saved rois: {Path(rel).name}.json "
                f"(n={len(mapped)}, ids={[item['roi_id'] for item in mapped]}, "
                f"dialects={dialects})"
            )
        except Exception as exc:
            print(f"ERROR pass2 {rel}: {exc}")
            counts["errors"] += 1
    return counts


def _v1_flow_analysis_csv_path(rel_tif: str) -> Path:
    """Return the v1 ``flow-analysis/<stem>_kymanalysis.csv`` path.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Absolute path to the flow-analysis CSV for this acquisition.
    """
    src_tif = SRC_V1 / rel_tif
    return src_tif.parent / "flow-analysis" / f"{src_tif.stem}_kymanalysis.csv"


def _parse_analyzed_at_to_summary_fields(analyzed_at: str) -> tuple[str, str]:
    """Convert v1 ISO ``analyzed_at`` into current summary date/time strings.

    Args:
        analyzed_at: ISO-8601 timestamp from flow-analysis JSON.

    Returns:
        Tuple ``(analysis_date, analysis_time)`` using current AcqStore formats
        ``YYMMDD`` and ``HH:MM:SS.mmm``.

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
    # Format-only: keep the wall-clock from the string (do not shift timezones).
    when = when.replace(tzinfo=None)
    analysis_date = when.strftime("%y%m%d")
    analysis_time = f"{when.strftime('%H:%M:%S')}.{when.microsecond // 1000:03d}"
    return analysis_date, analysis_time


def _load_v1_flow_analysis_metadata(rel_tif: str) -> dict[int, dict[str, Any]]:
    """Load per-ROI analysis metadata from v1 flow-analysis JSON.

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Mapping ``roi_id -> metadata dict`` (includes ``window_size``,
        ``analyzed_at``, etc.).

    Raises:
        FileNotFoundError: If the flow-analysis JSON is missing.
        ValueError: If the JSON is malformed.
    """
    path = _v1_flow_analysis_json_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 flow-analysis JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 flow-analysis JSON must be an object: {path}")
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


def _map_v1_flow_csv_to_radon_tables(
    rel_tif: str,
) -> dict[tuple[int, int], pd.DataFrame]:
    """Map v1 flow-analysis CSV rows into current radon_velocity tables.

    Mapping:
      - ``time`` -> ``time_s``
      - ``time_index`` ~= ``round(time / delt)``
      - ``theta_deg`` = NaN
      - raw ``velocity`` -> ``velocity`` (blank -> NaN)
      - v1 ``channel`` mapped through ``V1_CHANNEL_TO_V2``

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Mapping ``(channel_v2, roi_id) -> DataFrame`` with columns
        ``time_s``, ``time_index``, ``theta_deg``, ``velocity``.

    Raises:
        FileNotFoundError: If the flow-analysis CSV is missing.
        ValueError: If required columns are missing or values are invalid.
    """
    path = _v1_flow_analysis_csv_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 flow-analysis CSV: {path}")

    frame = pd.read_csv(path)
    required = ("roi_id", "channel", "time", "velocity", "delt")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"flow-analysis CSV missing columns {missing}: {path}")

    tables: dict[tuple[int, int], pd.DataFrame] = {}
    for (v1_channel, roi_id), group in frame.groupby(["channel", "roi_id"], sort=True):
        v1_channel_i = int(v1_channel)
        roi_id_i = int(roi_id)
        if v1_channel_i not in V1_CHANNEL_TO_V2:
            raise ValueError(
                f"Unsupported v1 channel {v1_channel_i} in {path}; "
                f"known map={V1_CHANNEL_TO_V2}"
            )
        channel_v2 = int(V1_CHANNEL_TO_V2[v1_channel_i])

        time_s = pd.to_numeric(group["time"], errors="coerce")
        delt = pd.to_numeric(group["delt"], errors="coerce")
        if delt.isna().any() or (delt <= 0).any():
            raise ValueError(f"Invalid delt values in {path} for roi_id={roi_id_i}")
        velocity = pd.to_numeric(group["velocity"], errors="coerce")
        time_index = np.round(time_s.to_numpy(dtype=float) / delt.to_numpy(dtype=float))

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


def _velocity_summary_from_table(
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
    analysis_date, analysis_time = _parse_analyzed_at_to_summary_fields(analyzed_at)
    velocity = table["velocity"].to_numpy(dtype=float)
    finite = velocity[np.isfinite(velocity)]
    if finite.size:
        mean = float(np.nanmean(finite))
        median = float(np.nanmedian(finite))
        std = float(np.nanstd(finite))
        cv = float(std / mean) if mean != 0.0 and math.isfinite(mean) else float("nan")
    else:
        mean = float("nan")
        median = float("nan")
        cv = float("nan")
    return {
        "analysis_date": analysis_date,
        "analysis_time": analysis_time,
        "analysis_version": analysis_version,
        "num_windows": int(len(table)),
        "velocity_mean": mean,
        "velocity_median": median,
        "velocity_cv": cv,
    }


def pass3_velocity(rel_tif_paths: list[str]) -> dict[str, int]:
    """Import v1 flow-analysis velocity into current radon_velocity and save.

    Loads flow-analysis JSON/CSV from ``_v1`` only (ignores ``{date}-analysis/``),
    maps into ``radon_velocity`` analyses on the destination AcqImage for
    ``TRANSFER_ROI_ID`` only, and saves via current APIs. Does not re-run Radon.

    Args:
        rel_tif_paths: Relative tif paths under the dataset root.

    Returns:
        Counts: ``saved``, ``analysis_total``, ``errors``.
    """
    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
        RadonVelocityAnalysis,
    )

    counts = {"saved": 0, "analysis_total": 0, "errors": 0}
    transfer_roi_id = int(TRANSFER_ROI_ID)
    for rel in rel_tif_paths:
        dst_tif = DST_V2 / rel
        try:
            if not dst_tif.is_file():
                raise FileNotFoundError(
                    f"Missing dst tif (run Pass 0 first): {dst_tif}"
                )

            meta_by_roi = _load_v1_flow_analysis_metadata(rel)
            tables = {
                key: table
                for key, table in _map_v1_flow_csv_to_radon_tables(rel).items()
                if int(key[1]) == transfer_roi_id
            }
            if not tables:
                raise ValueError(
                    f"No velocity rows for roi_id={transfer_roi_id} "
                    f"in flow-analysis CSV for {rel}"
                )

            acq_image = AcqImage(
                str(dst_tif),
                load_images=False,
                load_analysis_csv=False,
            )
            if acq_image.rois.get(transfer_roi_id) is None:
                raise ValueError(
                    f"No dst ROI roi_id={transfer_roi_id} "
                    f"(run Pass 2 first): {rel}"
                )

            for existing in list(acq_image.analysis_set.as_list()):
                acq_image.analysis_set.remove(existing.key)

            for (channel, roi_id), table in sorted(tables.items()):
                if roi_id not in meta_by_roi:
                    raise ValueError(
                        f"flow CSV has roi_id={roi_id} but JSON analysis_metadata "
                        f"does not: {rel}"
                    )
                if acq_image.rois.get(roi_id) is None:
                    raise ValueError(
                        f"flow CSV roi_id={roi_id} not present in dst ROIs: {rel}"
                    )

                meta = meta_by_roi[roi_id]
                if "window_size" not in meta:
                    raise ValueError(
                        f"analysis_metadata for roi_id={roi_id} missing window_size: {rel}"
                    )
                if "analyzed_at" not in meta:
                    raise ValueError(
                        f"analysis_metadata for roi_id={roi_id} missing analyzed_at: {rel}"
                    )

                window_width = int(meta["window_size"])
                analysis = acq_image.analysis_set.create(
                    RadonVelocityAnalysis.analysis_name,
                    channel=channel,
                    roi_id=roi_id,
                    detection_params={"window_width": window_width},
                )
                analysis.result.table = table
                analysis.result.summary = _velocity_summary_from_table(
                    table,
                    analyzed_at=str(meta["analyzed_at"]),
                    analysis_version=int(RadonVelocityAnalysis.analysis_version or 1),
                )
                analysis.set_dirty()
                counts["analysis_total"] += 1

            acq_image.analysis_set.set_dirty()
            acq_image.save()
            counts["saved"] += 1
            print(
                f"saved velocity: {Path(rel).name} "
                f"(analyses={len(tables)}, rows={sum(len(t) for t in tables.values())})"
            )
        except Exception as exc:
            print(f"ERROR pass3 {rel}: {exc}")
            counts["errors"] += 1
    return counts


def _load_v1_velocity_events(
    rel_tif: str,
) -> dict[int, list[dict[str, Any]]]:
    """Load ``velocity_events`` from v1 flow-analysis JSON (pure JSON).

    Args:
        rel_tif: Relative TIFF path under ``SRC_V1``.

    Returns:
        Mapping ``roi_id -> list of raw event dicts``. Empty dict when the key
        is missing or empty.

    Raises:
        FileNotFoundError: If the flow-analysis JSON is missing.
        ValueError: If the JSON is malformed.
    """
    path = _v1_flow_analysis_json_path(rel_tif)
    if not path.is_file():
        raise FileNotFoundError(f"Missing v1 flow-analysis JSON: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"v1 flow-analysis JSON must be an object: {path}")
    events_obj = raw.get("velocity_events")
    if events_obj is None:
        return {}
    if not isinstance(events_obj, dict):
        raise ValueError(f"v1 velocity_events must be an object: {path}")

    out: dict[int, list[dict[str, Any]]] = {}
    for key, value in events_obj.items():
        if value is None:
            continue
        if not isinstance(value, list):
            raise ValueError(f"velocity_events[{key!r}] must be a list: {path}")
        if any(not isinstance(item, dict) for item in value):
            raise ValueError(f"velocity_events[{key!r}] entries must be objects: {path}")
        if not value:
            continue
        out[int(key)] = [dict(item) for item in value]
    return out


def _map_v1_event_type(raw_event_type: object) -> str:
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


def _map_v1_event_to_x_interval(raw_event: dict[str, Any]) -> tuple[float, float]:
    """Map one v1 event to current ``(x0, x1)`` plot-time coordinates.

    Uses ``t_start`` / ``t_end`` in seconds. Point-like events (``t_end`` null
    or equal to ``t_start``) expand to
    ``[t_start, t_start + POINT_EVENT_DURATION_SEC]``.

    Args:
        raw_event: One v1 velocity event object.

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
        x1 = x0 + float(POINT_EVENT_DURATION_SEC)
    else:
        x1 = float(t_end)
        if x1 == x0:
            x1 = x0 + float(POINT_EVENT_DURATION_SEC)
    if x0 == x1:
        raise ValueError(f"mapped event interval still has x0==x1: {raw_event!r}")
    return x0, x1


def pass4_events(rel_tif_paths: list[str]) -> dict[str, int]:
    """Import v1 velocity_events into current event analyses and save.

    Requires Pass 3 ``radon_velocity`` for ``TRANSFER_ROI_ID`` on the destination.
    Imports events for ``TRANSFER_ROI_ID`` only. Point events are expanded by
    ``POINT_EVENT_DURATION_SEC``. First-pass import ignores v1 ``note``,
    ``machine_type``, ``user_type``, ``score_peak``, and ``strength``.

    Args:
        rel_tif_paths: Relative tif paths under the dataset root.

    Returns:
        Counts: ``saved``, ``files_with_events``, ``event_total``, ``errors``.
    """
    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.analysis.event_analysis.event_analysis import (
        EventAnalysis,
        EventType,
    )
    from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
        RadonVelocityAnalysis,
    )

    counts = {
        "saved": 0,
        "files_with_events": 0,
        "event_total": 0,
        "errors": 0,
    }
    transfer_roi_id = int(TRANSFER_ROI_ID)
    for rel in rel_tif_paths:
        dst_tif = DST_V2 / rel
        try:
            if not dst_tif.is_file():
                raise FileNotFoundError(
                    f"Missing dst tif (run Pass 0 first): {dst_tif}"
                )

            events_by_roi = {
                roi_id: raw_events
                for roi_id, raw_events in _load_v1_velocity_events(rel).items()
                if int(roi_id) == transfer_roi_id
            }
            acq_image = AcqImage(
                str(dst_tif),
                load_images=False,
                load_analysis_csv=True,
            )

            # Replace only prior event analyses; keep radon_velocity.
            for existing in list(acq_image.analysis_set.as_list()):
                if existing.key.analysis_name == EventAnalysis.analysis_name:
                    acq_image.analysis_set.remove(existing.key)

            if not events_by_roi:
                acq_image.save()
                counts["saved"] += 1
                print(
                    f"saved events: {Path(rel).name} "
                    f"(no v1 velocity_events for roi_id={transfer_roi_id})"
                )
                continue

            file_event_count = 0
            for roi_id, raw_events in sorted(events_by_roi.items()):
                channel = 0
                parent = acq_image.analysis_set.find_analysis(
                    RadonVelocityAnalysis,
                    channel=channel,
                    roi_id=roi_id,
                )
                if parent is None:
                    raise ValueError(
                        f"v1 events for roi_id={roi_id} but no radon_velocity "
                        f"on dst (run Pass 3 first): {rel}"
                    )
                plot_data = parent.get_plot_data()
                if plot_data is None:
                    raise ValueError(
                        f"radon_velocity has no plot data for "
                        f"channel={channel}, roi_id={roi_id}: {rel}"
                    )

                event_analysis = acq_image.analysis_set.create(
                    EventAnalysis.analysis_name,
                    channel=channel,
                    roi_id=roi_id,
                )
                assert isinstance(event_analysis, EventAnalysis)

                for raw_event in raw_events:
                    x0, x1 = _map_v1_event_to_x_interval(raw_event)
                    event_type = EventType(_map_v1_event_type(raw_event.get("event_type")))
                    event_analysis.add_event(
                        x0,
                        x1,
                        plot_data=plot_data,
                        event_type=event_type,
                    )
                    file_event_count += 1
                    counts["event_total"] += 1

            counts["files_with_events"] += 1
            acq_image.analysis_set.set_dirty()
            acq_image.save()
            counts["saved"] += 1
            print(
                f"saved events: {Path(rel).name} "
                f"(rois={len(events_by_roi)}, events={file_event_count})"
            )
        except Exception as exc:
            print(f"ERROR pass4 {rel}: {exc}")
            counts["errors"] += 1
    return counts


def final_write_manifest_csv(rel_tif_paths: list[str]) -> None:
    """Final placeholder: write a ``_rel_path`` CSV under ``DST_V2``.

    Args:
        rel_tif_paths: Relative tif paths included in the conversion.
    """
    raise NotImplementedError("Final manifest CSV not implemented yet")


def main() -> None:
    """Run enabled conversion passes in order."""
    if not SRC_V1.is_dir():
        raise FileNotFoundError(f"SRC_V1 does not exist: {SRC_V1}")

    rel_tif_paths = iter_rel_tif_paths(use_manifest_only=USE_MANIFEST_ONLY)
    print(f"SRC_V1={SRC_V1}")
    print(f"DST_V2={DST_V2}")
    print(f"USE_MANIFEST_ONLY={USE_MANIFEST_ONLY}")
    print(f"TRANSFER_ROI_ID={TRANSFER_ROI_ID}")
    print(f"files selected: {len(rel_tif_paths)}")

    if RUN_PASS0_MIRROR_RAW:
        print("--- Pass 0: mirror raw tif/txt ---")
        counts = pass0_mirror_raw(rel_tif_paths, overwrite=PASS0_OVERWRITE)
        print(f"Pass 0 done: {counts}")

    if RUN_PASS1_SIDECAR_SHELL:
        print("--- Pass 1: sidecar shell ---")
        counts = pass1_sidecar_shell(rel_tif_paths)
        print(f"Pass 1 done: {counts}")

    if RUN_PASS2_ROIS:
        print("--- Pass 2: ROIs ---")
        counts = pass2_rois(rel_tif_paths)
        print(f"Pass 2 done: {counts}")

    if RUN_PASS3_VELOCITY:
        print("--- Pass 3: velocity ---")
        counts = pass3_velocity(rel_tif_paths)
        print(f"Pass 3 done: {counts}")

    if RUN_PASS4_EVENTS:
        print("--- Pass 4: events ---")
        counts = pass4_events(rel_tif_paths)
        print(f"Pass 4 done: {counts}")

    if RUN_FINAL_MANIFEST_CSV:
        print("--- Final: manifest CSV ---")
        final_write_manifest_csv(rel_tif_paths)


if __name__ == "__main__":
    main()
