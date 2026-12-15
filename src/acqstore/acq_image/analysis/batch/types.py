"""Shared value types for batch analysis workflows.

These small enums and dataclasses describe what kind of batch analysis is being
run and what happened for each file. They are intentionally lightweight so GUI,
script, and test code can consume batch results without inspecting exceptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AnalysisBatchKind(StrEnum):
    """Kind of analysis run in a batch."""

    RADON_VELOCITY = "radon_velocity"
    DIAMETER = "diameter"
    EVENT = "event"
    HEART_RATE = "heart_rate"


class BatchFileOutcome(StrEnum):
    """Per-file batch result outcome."""

    OK = "ok"
    SKIPPED_MISSING_ROI = "skipped_missing_roi"
    SKIPPED_MISSING_DEPENDENCY = "skipped_missing_dependency"
    SKIPPED_CONFLICT = "skipped_conflict"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class BatchFileResult:
    """Lightweight per-file batch result.

    Args:
        file_path: Stable acquisition file identifier (``AcqImage.file_id``).
            Historically named ``file_path``; CloudScope event handlers treat
            this value as ``file_id`` when refreshing the file tree.
        analysis_name: Analysis type name.
        channel: Channel index used for analysis.
        roi_id: ROI identifier used for analysis, or None when unavailable.
        outcome: Per-file outcome.
        message: Human-readable outcome message.
    """

    file_path: str
    analysis_name: str
    channel: int
    roi_id: int | None
    outcome: BatchFileOutcome
    message: str
