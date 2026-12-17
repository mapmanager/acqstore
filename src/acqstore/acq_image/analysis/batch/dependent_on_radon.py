"""Shared helpers for batch analyses that require existing Radon velocity.

Event and heart-rate batch strategies operate on an existing ROI and require a
parent ``radon_velocity`` analysis for the same ``(channel, roi_id)``. They never
create ROIs.

Preview and skip decisions use parent **presence** only (lazy CSV may still be
unloaded). The run path loads analysis tables when the parent has no plot data,
then relies on the existing ``get_plot_data()`` / ``_required_parent_plot_data``
contract.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from acqstore.acq_image.analysis.batch.types import BatchFileOutcome, BatchFileResult
from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.acq_image.analysis.model import (
    AnalysisCancelled,
    AnalysisKey,
    AnalysisRunContext,
)
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)

if TYPE_CHECKING:
    from acqstore.acq_image.acq_image import AcqImage

RADON_VELOCITY_ANALYSIS_NAME = RadonVelocityAnalysis.analysis_name


def process_dependent_on_radon_file(
    acq_image: AcqImage,
    *,
    cancel_event: threading.Event,
    analysis_name: str,
    channel: int,
    roi_id: int,
    detection_params: dict[str, object],
) -> BatchFileResult:
    """Get-or-create and run one Radon-dependent analysis for an existing ROI.

    Args:
        acq_image: Acquisition image to analyze.
        cancel_event: Shared cancellation event.
        analysis_name: Registered dependent analysis name (``event`` or
            ``heart_rate``).
        channel: Channel index.
        roi_id: Existing ROI identifier.
        detection_params: Detection parameters applied before the run.

    Returns:
        Per-file batch result. The ``AcqImage`` may be mutated on success but is
        not saved. When this call loads analysis tables, the parent Radon
        velocity table is released afterward so dependents keep their results
        while the heavy velocity series is not retained.
    """
    if cancel_event.is_set():
        return _result(
            acq_image,
            analysis_name=analysis_name,
            channel=channel,
            roi_id=None,
            outcome=BatchFileOutcome.CANCELLED,
            message="cancelled",
        )

    if not acq_image.rois.has_roi(int(roi_id)):
        return _result(
            acq_image,
            analysis_name=analysis_name,
            channel=channel,
            roi_id=None,
            outcome=BatchFileOutcome.SKIPPED_MISSING_ROI,
            message=f"ROI {roi_id} not in file",
        )

    parent_key = AnalysisKey(RADON_VELOCITY_ANALYSIS_NAME, int(channel), int(roi_id))
    parent = acq_image.analysis_set.get(parent_key)
    if parent is None:
        return _result(
            acq_image,
            analysis_name=analysis_name,
            channel=channel,
            roi_id=int(roi_id),
            outcome=BatchFileOutcome.SKIPPED_MISSING_DEPENDENCY,
            message=f"requires {RADON_VELOCITY_ANALYSIS_NAME}",
        )

    # Gate on parent plot data, not the coarse analysis_csv_loaded flag. That
    # flag can stay True after a partial table release (or on backends without
    # traditional CSV paths) even when this ROI's velocity series is unloaded.
    # EventAnalysis loads missing velocity and saved event rows together.
    loaded_here = parent.result.table is None
    if loaded_here and analysis_name != EventAnalysis.analysis_name:
        try:
            acq_image.load_analysis_csv()
        except Exception as exc:
            return _result(
                acq_image,
                analysis_name=analysis_name,
                channel=channel,
                roi_id=int(roi_id),
                outcome=BatchFileOutcome.FAILED,
                message=f"failed to load analysis tables: {exc!r}",
            )
        parent = acq_image.analysis_set.get(parent_key)
        if parent is None or parent.get_plot_data() is None:
            return _result(
                acq_image,
                analysis_name=analysis_name,
                channel=channel,
                roi_id=int(roi_id),
                outcome=BatchFileOutcome.FAILED,
                message=(
                    f"{RADON_VELOCITY_ANALYSIS_NAME} plot data unavailable after load"
                ),
            )

    try:
        key = AnalysisKey(analysis_name, int(channel), int(roi_id))
        try:
            analysis = acq_image.analysis_set.get_or_create(
                analysis_name,
                channel=int(channel),
                roi_id=int(roi_id),
                detection_params=dict(detection_params),
            )
            analysis.set_detection_params(dict(detection_params))
            context = AnalysisRunContext(cancel_callback=cancel_event.is_set)
            acq_image.analysis_set.run_analysis(key, context=context)
        except AnalysisCancelled:
            return _result(
                acq_image,
                analysis_name=analysis_name,
                channel=channel,
                roi_id=int(roi_id),
                outcome=BatchFileOutcome.CANCELLED,
                message="cancelled",
            )
        except Exception as exc:
            return _result(
                acq_image,
                analysis_name=analysis_name,
                channel=channel,
                roi_id=int(roi_id),
                outcome=BatchFileOutcome.FAILED,
                message=f"analysis failed: {exc!r}",
            )

        return _result(
            acq_image,
            analysis_name=analysis_name,
            channel=channel,
            roi_id=int(roi_id),
            outcome=BatchFileOutcome.OK,
            message="ok",
        )
    finally:
        # Release only the parent velocity series. Full unload_analysis_csv()
        # would also drop dependent result tables (for example event rows).
        if loaded_here:
            parent = acq_image.analysis_set.get(parent_key)
            if parent is not None:
                parent.result.table = None
            acq_image.analysis_set.mark_results_csv_unloaded()


def _result(
    acq_image: AcqImage,
    *,
    analysis_name: str,
    channel: int,
    roi_id: int | None,
    outcome: BatchFileOutcome,
    message: str,
) -> BatchFileResult:
    """Build one per-file batch result."""
    return BatchFileResult(
        file_path=str(acq_image.file_id),
        analysis_name=analysis_name,
        channel=int(channel),
        roi_id=roi_id,
        outcome=outcome,
        message=message,
    )
