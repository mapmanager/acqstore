"""Batch strategy for heart-rate analysis dependent on Radon velocity."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from acqstore.acq_image.analysis.batch.dependent_on_radon import process_dependent_on_radon_file
from acqstore.acq_image.analysis.batch.roi_mode import RoiBatchMode
from acqstore.acq_image.analysis.batch.types import AnalysisBatchKind, BatchFileResult
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import (
    HeartRateAnalysis,
)

if TYPE_CHECKING:
    from acqstore.acq_image.acq_image import AcqImage


class HeartRateBatchStrategy:
    """Run heart-rate analysis over files that already have Radon velocity results.

    Existing-ROI only. Never creates ROIs. Uses get-or-create then updates
    detection parameters before each run.

    Args:
        channel: Channel index used for every file.
        roi_mode: Must be ``ANALYZE_EXISTING_ROI``.
        roi_id: ROI identifier present on each file to analyze.
        detection_params: Detection parameters applied before each run.
    """

    analysis_name = HeartRateAnalysis.analysis_name
    kind = AnalysisBatchKind.HEART_RATE

    def __init__(
        self,
        *,
        channel: int,
        roi_mode: RoiBatchMode,
        roi_id: int | None,
        detection_params: dict[str, object],
    ) -> None:
        self._channel = int(channel)
        self._roi_mode = RoiBatchMode(roi_mode)
        self._roi_id = None if roi_id is None else int(roi_id)
        self._detection_params = dict(detection_params)
        HeartRateAnalysis.validate_detection_params(self._detection_params)
        if self._roi_mode is not RoiBatchMode.ANALYZE_EXISTING_ROI:
            raise ValueError("Heart-rate batch requires ANALYZE_EXISTING_ROI mode")
        if self._roi_id is None:
            raise ValueError("roi_id is required for heart-rate batch")

    def process_file(
        self,
        acq_image: "AcqImage",
        *,
        cancel_event: threading.Event,
    ) -> BatchFileResult:
        """Run heart-rate analysis for one file.

        Args:
            acq_image: Acquisition image to analyze.
            cancel_event: Shared cancellation event.

        Returns:
            Per-file batch result.
        """
        assert self._roi_id is not None
        return process_dependent_on_radon_file(
            acq_image,
            cancel_event=cancel_event,
            analysis_name=self.analysis_name,
            channel=self._channel,
            roi_id=self._roi_id,
            detection_params=self._detection_params,
        )
