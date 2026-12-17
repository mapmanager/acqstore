"""CSV load/unload must keep unsaved analysis dirty state."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.analysis.batch.event_batch_strategy import EventBatchStrategy
from acqstore.acq_image.analysis.batch.heart_rate_batch_strategy import HeartRateBatchStrategy
from acqstore.acq_image.analysis.batch.roi_mode import RoiBatchMode
from acqstore.acq_image.analysis.batch.types import BatchFileOutcome
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import (
    HeartRateAnalysis,
)
from acqstore.acq_image.analysis.model import AnalysisKey


def _saved_velocity_file(path: Path) -> tuple[AcqImage, int]:
    """Create one saved file with a parent Radon velocity series.

    Args:
        path: TIFF path to create.

    Returns:
        Saved acquisition and ROI identifier.
    """
    tifffile.imwrite(path, np.zeros((32, 32), dtype=np.uint8))
    acq = AcqImage(str(path))
    roi = acq.rois.create_rect_roi()
    parent = acq.analysis_set.create("radon_velocity", channel=0, roi_id=roi.roi_id)
    time_s = np.arange(300) / 100.0
    velocity = np.where(time_s < 1.5, 1.0, 8.0)
    parent.result.table = pd.DataFrame({"time_s": time_s, "velocity": velocity})
    acq.save()
    return acq, roi.roi_id


def test_unload_and_reload_keep_dirty_heart_rate(tmp_path: Path) -> None:
    """Heart-rate batch results must stay dirty across CSV unload and reload."""
    path = tmp_path / "hr.tif"
    _saved, roi_id = _saved_velocity_file(path)
    acq = AcqImage(str(path), load_images=False, load_analysis_csv=False)
    strategy = HeartRateBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi_id,
        detection_params=HeartRateAnalysis.get_default_detection_params(),
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK, result.message
    heart_rate = acq.analysis_set.get_required(AnalysisKey("heart_rate", 0, roi_id))
    summary = dict(heart_rate.result.summary)
    assert acq.is_dirty is True
    assert acq.get_schema_row()["saved"] is False

    acq.unload_analysis_csv()
    assert acq.is_dirty is True
    assert heart_rate.result.summary == summary

    acq.load_analysis_csv()
    restored = acq.analysis_set.get_required(AnalysisKey("heart_rate", 0, roi_id))
    assert acq.is_dirty is True
    assert acq.get_schema_row()["saved"] is False
    assert restored.result.summary == summary
    assert restored.is_dirty()


def test_event_batch_survives_lazy_reload_and_save(tmp_path: Path) -> None:
    """Event batch rows must survive the CloudScope-style lazy reload path."""
    path = tmp_path / "events.tif"
    _saved, roi_id = _saved_velocity_file(path)
    acq = AcqImage(str(path), load_images=False, load_analysis_csv=False)
    strategy = EventBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi_id,
        detection_params={"pre_post_win_sec": 0.1, "window_sec": 0.2, "min_change_mm_s": 0.5},
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK, result.message
    event = acq.analysis_set.get_required(AnalysisKey("event", 0, roi_id))
    event_count = len(event.get_events())
    assert event_count > 0
    assert acq.is_dirty is True

    acq.load_lazy_data()
    reloaded = acq.analysis_set.get_required(AnalysisKey("event", 0, roi_id))
    assert acq.is_dirty is True
    assert acq.get_schema_row()["saved"] is False
    assert len(reloaded.get_events()) == event_count

    acq.save()
    assert acq.is_dirty is False
    reopened = AcqImage(str(path))
    saved_event = reopened.analysis_set.get_required(AnalysisKey("event", 0, roi_id))
    assert len(saved_event.get_events()) == event_count


def test_dirty_velocity_table_survives_unload_and_reload(tmp_path: Path) -> None:
    """Unsaved velocity tables must not be replaced by the on-disk CSV."""
    path = tmp_path / "velocity.tif"
    acq, roi_id = _saved_velocity_file(path)
    parent = acq.analysis_set.get_required(AnalysisKey("radon_velocity", 0, roi_id))
    parent.result.table = parent.result.table.assign(velocity=0.25)
    parent.set_dirty()
    acq.analysis_set.set_dirty()

    acq.unload_lazy_data()
    assert acq.is_dirty is True
    kept = acq.analysis_set.get_required(AnalysisKey("radon_velocity", 0, roi_id))
    assert kept.result.table is not None
    assert kept.result.table["velocity"].tolist() == [0.25] * len(kept.result.table)

    acq.load_lazy_data()
    restored = acq.analysis_set.get_required(AnalysisKey("radon_velocity", 0, roi_id))
    assert acq.is_dirty is True
    assert restored.result.table is not None
    assert restored.result.table["velocity"].tolist() == [0.25] * len(restored.result.table)


def test_clean_csv_reload_stays_clean(tmp_path: Path) -> None:
    """Loading saved CSV tables on a clean file must not mark it dirty."""
    path = tmp_path / "clean.tif"
    _saved_velocity_file(path)
    acq = AcqImage(str(path), load_images=False, load_analysis_csv=False)

    assert acq.is_dirty is False
    acq.load_analysis_csv()
    assert acq.is_dirty is False
    acq.unload_analysis_csv()
    assert acq.is_dirty is False
