"""Structured report types for kymflow v1 folder import."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ImportProgress:
    """Progress event for dry-run or copy/convert.

    Args:
        phase: ``dry_run`` or ``copy_convert``.
        index: One-based current file index within the phase.
        total: Total files in the phase.
        rel_tif: Source-relative TIFF path, or ``None`` for phase-level messages.
        message: Short human-readable status line.
    """

    phase: str
    index: int
    total: int
    rel_tif: str | None
    message: str


ProgressCallback = Callable[[ImportProgress], None]


@dataclass(slots=True)
class FileImportStatus:
    """Per-acquisition import plan or result.

    Args:
        rel_tif: Source-relative TIFF path using ``/`` separators.
        has_txt: Whether a sibling Olympus ``*.txt`` exists on the source.
        has_stem_json: Whether v1 ``<stem>.json`` exists.
        has_flow_json: Whether ``flow-analysis/<stem>_kymanalysis.json`` exists.
        has_flow_csv: Whether ``flow-analysis/<stem>_kymanalysis.csv`` exists.
        selected_roi_ids: ROI ids chosen for import.
        skipped_roi_ids: ROI ids present in v1 but not imported.
        imported_velocity: Whether velocity tables were (or will be) imported.
        imported_events: Whether events were (or will be) imported.
        event_count: Number of events imported or planned.
        copied: Whether tif/txt were copied to the destination (run mode only).
        saved: Whether ``AcqImage.save()`` completed (run mode only).
        warnings: Non-fatal issues for this file.
        errors: Fatal issues that prevented full import of this file.
    """

    rel_tif: str
    has_txt: bool = False
    has_stem_json: bool = False
    has_flow_json: bool = False
    has_flow_csv: bool = False
    selected_roi_ids: list[int] = field(default_factory=list)
    skipped_roi_ids: list[int] = field(default_factory=list)
    imported_velocity: bool = False
    imported_events: bool = False
    event_count: int = 0
    copied: bool = False
    saved: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class KymflowV1ImportReport:
    """Folder-level import report for dry-run or real save-as.

    Args:
        source_dir: Absolute path to the read-only v1 folder.
        destination_dir: Absolute path to the AcqStore destination (planned or used).
        dry_run: Whether this report came from a dry-run (no writes).
        roi_mode: ROI selection mode used (``first`` or ``all``).
        files: Per-file statuses in discovery order.
        folder_errors: Folder-level failures (zero files, destination exists, …).
    """

    source_dir: str
    destination_dir: str
    dry_run: bool
    roi_mode: str
    files: list[FileImportStatus] = field(default_factory=list)
    folder_errors: list[str] = field(default_factory=list)

    @property
    def file_count(self) -> int:
        """Return number of discovered TIFF paths."""
        return len(self.files)

    @property
    def error_count(self) -> int:
        """Return number of files that recorded one or more errors."""
        return sum(1 for item in self.files if item.errors)

    @property
    def saved_count(self) -> int:
        """Return number of files that completed ``AcqImage.save()``."""
        return sum(1 for item in self.files if item.saved)

    @property
    def succeeded(self) -> bool:
        """Return whether this report is a success for gating a real run.

        Dry-run success requires: no folder-level errors, at least one file,
        and no per-file errors. Warnings alone do not fail. Real-run success
        uses the same file/folder error rules (partial per-file failures make
        ``succeeded`` false even when other files saved).

        Returns:
            True when there are no folder or per-file errors and ``file_count > 0``.
        """
        if self.folder_errors:
            return False
        if self.file_count == 0:
            return False
        return self.error_count == 0

    def summary_lines(self) -> list[str]:
        """Return short human-readable summary lines for CLI printing.

        Returns:
            One or more summary strings.
        """
        lines = [
            f"source={self.source_dir}",
            f"destination={self.destination_dir}",
            f"dry_run={self.dry_run}",
            f"roi_mode={self.roi_mode}",
            f"files={self.file_count}",
            f"saved={self.saved_count}",
            f"files_with_errors={self.error_count}",
            f"succeeded={self.succeeded}",
        ]
        for error in self.folder_errors:
            lines.append(f"folder_error={error}")
        return lines
