"""Import a kymflow v1 folder into a new AcqStore runtime folder (save-as).

Source folder is read-only. Destination receives file-level copies of ``*.tif``
and sibling Olympus ``*.txt``, then AcqStore sidecars/analysis via
``AcqImage.save()``.
"""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from acqstore.acq_image.metadata import ExperimentMetadata
from acqstore.acq_image.io.kymflow_v1.discover import (
    destination_tif_path,
    discover_rel_tif_paths,
    source_tif_path,
    source_txt_path,
)
from acqstore.acq_image.io.kymflow_v1.map import (
    DEFAULT_CHANNEL_MAP,
    DEFAULT_POINT_EVENT_DURATION_SEC,
    RoiMode,
    map_flow_csv_to_radon_tables,
    map_v1_event_to_x_interval,
    map_v1_event_type,
    map_v1_experiment_metadata,
    map_v1_roi_to_rect,
    rect_roi_sidecar_dict,
    select_roi_ids,
    velocity_summary_from_table,
)
from acqstore.acq_image.io.kymflow_v1.report import (
    FileImportStatus,
    ImportProgress,
    KymflowV1ImportReport,
    ProgressCallback,
)
from acqstore.acq_image.io.kymflow_v1 import v1_read


def default_destination_dir(source_dir: Path | str) -> Path:
    """Build a pristine sibling destination path with local date/time stamp.

    Example: ``…/declan-stall-v1-acqstore-20260312-131500``.

    Args:
        source_dir: kymflow v1 source folder.

    Returns:
        Destination path under the source parent.
    """
    source = Path(source_dir).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return source.parent / f"{source.name}-acqstore-{stamp}"


def import_kymflow_v1_folder(
    source_dir: Path | str,
    destination_dir: Path | str | None = None,
    *,
    dry_run: bool = False,
    roi_mode: RoiMode = "first",
    point_event_duration_sec: float = DEFAULT_POINT_EVENT_DURATION_SEC,
    channel_map: dict[int, int] | None = None,
    on_progress: ProgressCallback | None = None,
) -> KymflowV1ImportReport:
    """Import a kymflow v1 folder to a new AcqStore folder, or dry-run a report.

    Args:
        source_dir: Read-only kymflow v1 folder.
        destination_dir: AcqStore save-as root. When ``None``, uses
            :func:`default_destination_dir`.
        dry_run: When true, do not create destination or write files; only report.
        roi_mode: ``first`` imports ``min(roi_id)`` only; ``all`` imports every ROI.
        point_event_duration_sec: Duration used to expand point-like v1 events.
        channel_map: v1 channel label -> AcqStore 0-based channel. Defaults to
            ``{1: 0}``.
        on_progress: Optional progress callback for CLI/GUI feedback. Receives
            :class:`ImportProgress` per file (and phase bookends).

    Returns:
        Structured import report. Check :attr:`KymflowV1ImportReport.succeeded`
        before treating a dry-run as a green light for a real write.

    Raises:
        FileNotFoundError: If the source folder is missing.
        FileExistsError: If the destination already exists (real-run only).
        ValueError: If ``roi_mode`` is invalid.
    """
    if roi_mode not in ("first", "all"):
        raise ValueError(f"Unsupported roi_mode {roi_mode!r}; expected 'first' or 'all'")

    source = Path(source_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"kymflow v1 source folder not found: {source}")

    if destination_dir is None:
        destination = default_destination_dir(source)
    else:
        destination = Path(destination_dir).expanduser().resolve()

    resolved_channel_map = dict(channel_map or DEFAULT_CHANNEL_MAP)
    rel_tif_paths = discover_rel_tif_paths(source)
    total = len(rel_tif_paths)
    phase = "dry_run" if dry_run else "copy_convert"

    report = KymflowV1ImportReport(
        source_dir=str(source),
        destination_dir=str(destination),
        dry_run=bool(dry_run),
        roi_mode=roi_mode,
    )

    if total == 0:
        report.folder_errors.append(f"No *.tif files found under {source}")

    if destination.exists():
        msg = f"Destination already exists (refusing overwrite): {destination}"
        if dry_run:
            report.folder_errors.append(msg)
        else:
            raise FileExistsError(msg)

    _emit_progress(
        on_progress,
        ImportProgress(
            phase=phase,
            index=0,
            total=total,
            rel_tif=None,
            message=f"start {phase}: {total} file(s)",
        ),
    )

    if dry_run:
        for index, rel in enumerate(rel_tif_paths, start=1):
            _emit_progress(
                on_progress,
                ImportProgress(
                    phase=phase,
                    index=index,
                    total=total,
                    rel_tif=rel,
                    message=f"plan {rel}",
                ),
            )
            report.files.append(
                _plan_one_file(
                    source,
                    rel,
                    roi_mode=roi_mode,
                    channel_map=resolved_channel_map,
                    point_event_duration_sec=point_event_duration_sec,
                )
            )
        _emit_progress(
            on_progress,
            ImportProgress(
                phase=phase,
                index=total,
                total=total,
                rel_tif=None,
                message=f"done {phase}: succeeded={report.succeeded}",
            ),
        )
        return report

    if total == 0:
        _emit_progress(
            on_progress,
            ImportProgress(
                phase=phase,
                index=0,
                total=0,
                rel_tif=None,
                message=f"done {phase}: succeeded={report.succeeded}",
            ),
        )
        return report

    destination.mkdir(parents=True, exist_ok=False)

    for index, rel in enumerate(rel_tif_paths, start=1):
        _emit_progress(
            on_progress,
            ImportProgress(
                phase=phase,
                index=index,
                total=total,
                rel_tif=rel,
                message=f"copy/convert {rel}",
            ),
        )
        status = _import_one_file(
            source,
            destination,
            rel,
            roi_mode=roi_mode,
            channel_map=resolved_channel_map,
            point_event_duration_sec=point_event_duration_sec,
        )
        report.files.append(status)

    _emit_progress(
        on_progress,
        ImportProgress(
            phase=phase,
            index=total,
            total=total,
            rel_tif=None,
            message=(
                f"done {phase}: saved={report.saved_count}/{total} "
                f"succeeded={report.succeeded}"
            ),
        ),
    )
    return report


def _emit_progress(
    on_progress: ProgressCallback | None,
    progress: ImportProgress,
) -> None:
    """Invoke an optional progress callback.

    Args:
        on_progress: Caller hook, or ``None``.
        progress: Progress payload.
    """
    if on_progress is not None:
        on_progress(progress)


def _plan_one_file(
    source: Path,
    rel_tif: str,
    *,
    roi_mode: RoiMode,
    channel_map: dict[int, int],
    point_event_duration_sec: float,
) -> FileImportStatus:
    """Build a dry-run status for one acquisition without writing."""
    status = _base_status(source, rel_tif)
    try:
        _fill_roi_and_analysis_plan(
            source,
            rel_tif,
            status,
            roi_mode=roi_mode,
            channel_map=channel_map,
            point_event_duration_sec=point_event_duration_sec,
        )
    except Exception as exc:
        status.errors.append(str(exc))
    return status


def _import_one_file(
    source: Path,
    destination: Path,
    rel_tif: str,
    *,
    roi_mode: RoiMode,
    channel_map: dict[int, int],
    point_event_duration_sec: float,
) -> FileImportStatus:
    """Copy raw files and convert one acquisition into AcqStore runtime on dst."""
    status = _base_status(source, rel_tif)
    try:
        _fill_roi_and_analysis_plan(
            source,
            rel_tif,
            status,
            roi_mode=roi_mode,
            channel_map=channel_map,
            point_event_duration_sec=point_event_duration_sec,
        )
        if status.errors:
            return status

        _copy_raw_pair(source, destination, rel_tif, status)
        if status.errors:
            return status

        _convert_and_save(
            source,
            destination,
            rel_tif,
            status,
            channel_map=channel_map,
            point_event_duration_sec=point_event_duration_sec,
        )
    except Exception as exc:
        status.errors.append(str(exc))
    return status


def _base_status(source: Path, rel_tif: str) -> FileImportStatus:
    """Create a status object with artifact presence flags."""
    return FileImportStatus(
        rel_tif=rel_tif,
        has_txt=source_txt_path(source, rel_tif).is_file(),
        has_stem_json=v1_read.stem_json_path(source, rel_tif).is_file(),
        has_flow_json=v1_read.flow_analysis_json_path(source, rel_tif).is_file(),
        has_flow_csv=v1_read.flow_analysis_csv_path(source, rel_tif).is_file(),
    )


def _record_event_import_failure(status: FileImportStatus, message: str) -> None:
    """Record a fatal selected-ROI event import failure on ``status``.

    Args:
        status: Per-file import status to update.
        message: Failure detail without the standard prefix.
    """
    status.errors.append(f"Failed event import for {status.rel_tif}: {message}")
    status.imported_events = False


def _validate_selected_roi_events(
    source: Path,
    rel_tif: str,
    status: FileImportStatus,
    *,
    point_event_duration_sec: float,
) -> None:
    """Validate that every selected-ROI v1 event can be mapped.

    Args:
        source: Read-only kymflow v1 folder.
        rel_tif: Relative TIFF path.
        status: Per-file status with selected ROI ids already filled.
        point_event_duration_sec: Duration used to expand point-like v1 events.
    """
    events_by_roi = {}
    if status.has_flow_json:
        events_by_roi = v1_read.load_velocity_events(source, rel_tif) or {}

    event_count = 0
    for roi_id in status.selected_roi_ids:
        raw_events = events_by_roi.get(int(roi_id), [])
        event_count += len(raw_events)
        for index, raw_event in enumerate(raw_events, start=1):
            try:
                map_v1_event_to_x_interval(
                    raw_event,
                    point_event_duration_sec=point_event_duration_sec,
                )
                map_v1_event_type(raw_event.get("event_type"))
            except (TypeError, ValueError) as exc:
                _record_event_import_failure(
                    status,
                    f"roi_id={roi_id} event {index} cannot be mapped: {exc}",
                )
    status.event_count = event_count
    if status.errors:
        status.imported_events = False
        return
    if event_count and not status.imported_velocity:
        _record_event_import_failure(
            status,
            f"{event_count} selected-ROI event(s) present but velocity is missing",
        )
        return
    status.imported_events = event_count > 0 and status.imported_velocity


def _build_metadata_patch(source: Path, rel_tif: str) -> tuple[dict[str, object], bool]:
    """Build the validated ``experiment_metadata`` patch for one v1 file.

    Maps loose v1 stem metadata with :func:`map_v1_experiment_metadata`, adds
    the flow-analysis ``accepted`` flag (``True`` when the flow-analysis JSON
    is missing), and validates the result against the strict
    :class:`ExperimentMetadata` model. Dry-run and the real import share this,
    so invalid metadata fails dry-run instead of failing after files are
    copied.

    Args:
        source: Read-only kymflow v1 folder.
        rel_tif: Relative TIFF path.

    Returns:
        ``(patch, accepted_defaulted)``: the patch to apply with
        ``apply_metadata_patch``, and whether ``accepted`` defaulted to
        ``True`` because no flow-analysis flag was found.

    Raises:
        ValueError: If v1 metadata or the ``accepted`` flag is invalid. The
            message names ``rel_tif``.
    """
    try:
        experiment_metadata = map_v1_experiment_metadata(
            v1_read.load_experiment_metadata(source, rel_tif)
        )
        accepted = v1_read.load_file_accepted(source, rel_tif)
        accepted_defaulted = accepted is None
        # ``accepted`` comes last so the v1 flow-analysis flag wins over any
        # stray ``accepted`` key in the v1 stem metadata.
        patch = {
            **experiment_metadata,
            "accepted": True if accepted is None else accepted,
        }
        # Full strict validation, including unknown keys, without an AcqImage.
        ExperimentMetadata.from_dict(patch)
    except ValueError as exc:
        raise ValueError(f"Invalid v1 metadata for {rel_tif}: {exc}") from exc
    return patch, accepted_defaulted


def _fill_roi_and_analysis_plan(
    source: Path,
    rel_tif: str,
    status: FileImportStatus,
    *,
    roi_mode: RoiMode,
    channel_map: dict[int, int],
    point_event_duration_sec: float,
) -> None:
    """Populate ROI selection and planned velocity/event flags on ``status``."""
    if not status.has_stem_json:
        status.errors.append(f"Missing v1 stem JSON for {rel_tif}")
        return

    # Record a metadata error but keep planning, so one dry-run reports every
    # problem in the file.
    try:
        _patch, accepted_defaulted = _build_metadata_patch(source, rel_tif)
    except ValueError as exc:
        status.errors.append(str(exc))
    else:
        if accepted_defaulted:
            status.warnings.append(
                f"No flow-analysis accepted flag for {rel_tif}; defaulting accepted=True"
            )

    raw_rois = v1_read.load_rois_raw(source, rel_tif)
    mapped = [map_v1_roi_to_rect(raw) for raw in raw_rois]
    if not mapped:
        status.errors.append(f"No v1 ROIs in stem JSON for {rel_tif}")
        return

    selected, skipped = select_roi_ids(mapped, roi_mode=roi_mode)
    status.selected_roi_ids = selected
    status.skipped_roi_ids = skipped

    if not status.has_flow_csv or not status.has_flow_json:
        status.warnings.append(
            f"Missing flow-analysis for {rel_tif}; velocity/events will be skipped"
        )
        _validate_selected_roi_events(
            source,
            rel_tif,
            status,
            point_event_duration_sec=point_event_duration_sec,
        )
        return

    frame = v1_read.load_flow_analysis_csv(source, rel_tif)
    if frame is None:
        status.warnings.append(f"flow-analysis CSV missing for {rel_tif}; skip velocity")
        _validate_selected_roi_events(
            source,
            rel_tif,
            status,
            point_event_duration_sec=point_event_duration_sec,
        )
        return

    try:
        tables = map_flow_csv_to_radon_tables(
            frame,
            channel_map=channel_map,
            source_label=str(v1_read.flow_analysis_csv_path(source, rel_tif)),
        )
    except ValueError as exc:
        status.warnings.append(f"Velocity map issue for {rel_tif}: {exc}")
        _validate_selected_roi_events(
            source,
            rel_tif,
            status,
            point_event_duration_sec=point_event_duration_sec,
        )
        return

    selected_set = set(selected)
    velocity_keys = [
        key for key in tables if int(key[1]) in selected_set
    ]
    status.imported_velocity = bool(velocity_keys)
    if not velocity_keys:
        status.warnings.append(
            f"No velocity rows for selected ROI(s) {selected} in {rel_tif}"
        )

    _validate_selected_roi_events(
        source,
        rel_tif,
        status,
        point_event_duration_sec=point_event_duration_sec,
    )


def _copy_raw_pair(
    source: Path,
    destination: Path,
    rel_tif: str,
    status: FileImportStatus,
) -> None:
    """Copy TIFF and optional sibling TXT into the destination tree."""
    src_tif = source_tif_path(source, rel_tif)
    dst_tif = destination_tif_path(destination, rel_tif)
    if not src_tif.is_file():
        status.errors.append(f"Missing source TIFF: {src_tif}")
        return

    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_tif, dst_tif)

    src_txt = source_txt_path(source, rel_tif)
    if src_txt.is_file():
        shutil.copy2(src_txt, dst_tif.with_suffix(".txt"))
    else:
        status.warnings.append(f"Missing sibling Olympus txt for {rel_tif}")

    status.copied = True


def _convert_and_save(
    source: Path,
    destination: Path,
    rel_tif: str,
    status: FileImportStatus,
    *,
    channel_map: dict[int, int],
    point_event_duration_sec: float,
) -> None:
    """Build AcqStore runtime state on the destination TIFF and save."""
    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.analysis.event_analysis.event_analysis import (
        AcqImageEvent,
        EventAnalysis,
        EventType,
    )
    from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
        RadonVelocityAnalysis,
    )

    dst_tif = destination_tif_path(destination, rel_tif)
    # Already validated (and any default warned about) by the plan step.
    metadata_patch, _accepted_defaulted = _build_metadata_patch(source, rel_tif)

    raw_rois = v1_read.load_rois_raw(source, rel_tif)
    mapped_by_id = {
        int(item["roi_id"]): item
        for item in (map_v1_roi_to_rect(raw) for raw in raw_rois)
    }
    selected_rois = [
        mapped_by_id[roi_id]
        for roi_id in status.selected_roi_ids
        if roi_id in mapped_by_id
    ]
    if not selected_rois:
        status.errors.append(f"Selected ROI(s) missing after remap for {rel_tif}")
        return

    acq_image = AcqImage(
        str(dst_tif),
        load_images=False,
        load_analysis_csv=False,
    )
    # One patch owns all file metadata, including ``accepted``.
    acq_image.apply_metadata_patch("experiment_metadata", metadata_patch)

    acq_image.rois.from_list(
        [rect_roi_sidecar_dict(item) for item in selected_rois]
    )

    # Clear any empty analysis set and import velocity for selected ROIs.
    for existing in list(acq_image.analysis_set.as_list()):
        acq_image.analysis_set.remove(existing.key)

    velocity_imported = False
    meta_by_roi = v1_read.load_flow_analysis_metadata(source, rel_tif)
    frame = v1_read.load_flow_analysis_csv(source, rel_tif)
    if meta_by_roi is not None and frame is not None:
        try:
            tables = map_flow_csv_to_radon_tables(
                frame,
                channel_map=channel_map,
                source_label=str(v1_read.flow_analysis_csv_path(source, rel_tif)),
            )
        except ValueError as exc:
            status.warnings.append(f"Skip velocity for {rel_tif}: {exc}")
            tables = {}

        selected_set = set(status.selected_roi_ids)
        for (channel, roi_id), table in sorted(tables.items()):
            if int(roi_id) not in selected_set:
                continue
            if roi_id not in meta_by_roi:
                status.warnings.append(
                    f"Skip velocity roi_id={roi_id}: missing analysis_metadata"
                )
                continue
            meta = meta_by_roi[roi_id]
            if "window_size" not in meta or "analyzed_at" not in meta:
                status.warnings.append(
                    f"Skip velocity roi_id={roi_id}: incomplete analysis_metadata"
                )
                continue
            analysis = acq_image.analysis_set.create(
                RadonVelocityAnalysis.analysis_name,
                channel=int(channel),
                roi_id=int(roi_id),
                detection_params={"window_width": int(meta["window_size"])},
            )
            analysis.result.table = table
            analysis.result.summary = velocity_summary_from_table(
                table,
                analyzed_at=str(meta["analyzed_at"]),
                analysis_version=int(RadonVelocityAnalysis.analysis_version or 1),
            )
            analysis.set_dirty()
            velocity_imported = True
    else:
        status.warnings.append(f"Skip velocity for {rel_tif}: missing flow-analysis")

    status.imported_velocity = velocity_imported

    event_total = 0
    events_by_roi = v1_read.load_velocity_events(source, rel_tif) or {}
    planned_event_count = sum(
        len(events_by_roi.get(int(roi_id), []))
        for roi_id in status.selected_roi_ids
    )
    for roi_id in status.selected_roi_ids:
        raw_events = events_by_roi.get(int(roi_id), [])
        if not raw_events:
            continue
        # Prefer channel 0 parent; fall back to any radon_velocity for this ROI.
        parent = acq_image.analysis_set.find_analysis(
            RadonVelocityAnalysis,
            channel=0,
            roi_id=int(roi_id),
        )
        if parent is None:
            for candidate in acq_image.analysis_set.as_list():
                if (
                    candidate.key.analysis_name == RadonVelocityAnalysis.analysis_name
                    and int(candidate.key.roi_id) == int(roi_id)
                ):
                    parent = candidate
                    break
        if parent is None:
            _record_event_import_failure(
                status,
                f"roi_id={roi_id} has no radon_velocity parent",
            )
            return
        plot_data = parent.get_plot_data()
        if plot_data is None:
            _record_event_import_failure(
                status,
                f"roi_id={roi_id} radon_velocity has no plot data",
            )
            return

        event_analysis = acq_image.analysis_set.create(
            EventAnalysis.analysis_name,
            channel=int(parent.key.channel),
            roi_id=int(roi_id),
        )
        assert isinstance(event_analysis, EventAnalysis)

        mapped_events: list[AcqImageEvent] = []
        for index, raw_event in enumerate(raw_events, start=1):
            try:
                x0, x1 = map_v1_event_to_x_interval(
                    raw_event,
                    point_event_duration_sec=point_event_duration_sec,
                )
                event_type = EventType(map_v1_event_type(raw_event.get("event_type")))
                mapped_events.append(
                    AcqImageEvent(
                        id=index,
                        x0=x0,
                        x1=x1,
                        event_type=event_type,
                    ).with_stats(plot_data, event_analysis.pre_post_win_sec)
                )
            except (TypeError, ValueError) as exc:
                _record_event_import_failure(
                    status,
                    f"roi_id={roi_id} event {index} cannot be mapped: {exc}",
                )
                return
        try:
            added = event_analysis.add_events(mapped_events)
        except Exception as exc:
            _record_event_import_failure(
                status,
                f"roi_id={roi_id} could not be saved: {exc}",
            )
            return
        if len(added) != len(raw_events):
            _record_event_import_failure(
                status,
                f"roi_id={roi_id} saved {len(added)} of {len(raw_events)} events",
            )
            return
        event_total += len(added)

    status.event_count = event_total
    status.imported_events = event_total > 0
    if event_total != planned_event_count:
        _record_event_import_failure(
            status,
            f"imported {event_total} of {planned_event_count} selected-ROI events",
        )
        return
    if status.errors:
        return

    acq_image.analysis_set.set_dirty()
    acq_image.save()
    status.saved = True


def _print_report(report: KymflowV1ImportReport) -> None:
    """Print a concise CLI summary of an import report."""
    for line in report.summary_lines():
        print(line)
    for item in report.files:
        flag = "OK" if not item.errors else "ERR"
        print(
            f"  [{flag}] {item.rel_tif} "
            f"rois={item.selected_roi_ids} skip_rois={item.skipped_roi_ids} "
            f"velocity={item.imported_velocity} events={item.event_count} "
            f"saved={item.saved}"
        )
        for warning in item.warnings:
            print(f"    warn: {warning}")
        for error in item.errors:
            print(f"    error: {error}")

    failed = [item for item in report.files if item.errors]
    event_failed = [
        item
        for item in failed
        if any(error.startswith("Failed event import") for error in item.errors)
    ]
    print(f"failed_files={len(failed)}")
    print(f"failed_event_imports={len(event_failed)}")
    if failed:
        print("=== failures ===")
        for item in failed:
            print(
                f"  {item.rel_tif} copied={item.copied} saved={item.saved} "
                f"events={item.event_count}"
            )
            for error in item.errors:
                print(f"    error: {error}")


def _cli_progress(progress: ImportProgress) -> None:
    """Print progress lines for the dev CLI runner."""
    if progress.rel_tif is None:
        print(f"[{progress.phase}] {progress.message}")
        return
    print(
        f"[{progress.phase} {progress.index}/{progress.total}] {progress.message}"
    )


if __name__ == "__main__":
    # Dev runner: dry-run first; real save-as only when dry-run succeeds.
    SRC = Path(
        "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v1"
    )
    DST = default_destination_dir(SRC)

    print("=== dry-run ===")
    dry_report = import_kymflow_v1_folder(
        SRC,
        destination_dir=DST,
        dry_run=True,
        roi_mode="first",
        on_progress=_cli_progress,
    )
    _print_report(dry_report)

    if not dry_report.succeeded:
        print("dry-run failed; skipping real import")
        sys.exit(1)

    print("=== real import ===")
    real_report = import_kymflow_v1_folder(
        SRC,
        destination_dir=DST,
        dry_run=False,
        roi_mode="first",
        on_progress=_cli_progress,
    )
    _print_report(real_report)
    sys.exit(0 if real_report.succeeded else 1)
