"""Tests for event and heart-rate batch strategies (Radon dependents)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from acqstore.acq_image.acq_analysis_set import AcqAnalysisSet
from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.analysis.batch.event_batch_strategy import EventBatchStrategy
from acqstore.acq_image.analysis.batch.heart_rate_batch_strategy import HeartRateBatchStrategy
from acqstore.acq_image.analysis.batch.preview import (
    BatchPreviewOutcome,
    preview_dependent_batch_rows,
)
from acqstore.acq_image.analysis.batch.roi_mode import RoiBatchMode
from acqstore.acq_image.analysis.batch.types import BatchFileOutcome
from acqstore.acq_image.analysis.data_provider import AcqImageAnalysisDataProvider
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import (
    HeartRateAnalysis,
)
from acqstore.acq_image.analysis.model import AnalysisKey
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.acq_image.roi import ImageBounds, RoiSet


class FakeAcqImage:
    """Small fake AcqImage for dependent-batch tests."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.file_id = path
        self.rois = RoiSet(ImageBounds(width=32, height=96, num_slices=1))
        self.analysis_set = AcqAnalysisSet(
            path,
            data_provider=AcqImageAnalysisDataProvider(self),
        )
        self._lazy_velocity_table: pd.DataFrame | None = None
        self.load_analysis_csv_calls = 0

    @property
    def analysis_csv_loaded(self) -> bool:
        """Mirror real AcqImage via the analysis-set loaded flag."""
        return self.analysis_set.results_csv_loaded()

    def load_analysis_csv(self, *, only: list[AnalysisKey] | None = None) -> None:
        self.load_analysis_csv_calls += 1
        if self._lazy_velocity_table is not None:
            for analysis in self.analysis_set.as_list():
                if analysis.key.analysis_name == "radon_velocity":
                    analysis.result.table = self._lazy_velocity_table.copy()
        self.analysis_set._results_csv_loaded = True

    def get_roi_image(self, channel: int, roi_id: int) -> np.ndarray:
        _ = channel, roi_id
        return np.zeros((96, 32), dtype=np.float32)

    def get_image_physical_units(self) -> tuple[float, float]:
        return (0.001, 0.2)


def _velocity_table(*, n_samples: int = 300) -> pd.DataFrame:
    t = np.arange(n_samples, dtype=float) / 100.0
    velocity = 2.0 + np.sin(2.0 * np.pi * 6.0 * t)
    return pd.DataFrame({"time_s": t, "velocity": velocity})


def _add_parent_velocity(
    acq: FakeAcqImage,
    *,
    channel: int,
    roi_id: int,
    with_table: bool = True,
) -> RadonVelocityAnalysis:
    """Attach a synthetic Radon velocity analysis, optionally with plot table."""
    analysis = RadonVelocityAnalysis(channel=channel, roi_id=roi_id)
    if with_table:
        analysis.result.table = _velocity_table()
        acq.analysis_set._results_csv_loaded = True
    acq.analysis_set.add(analysis)
    return analysis


def test_event_batch_rejects_add_new_roi_mode() -> None:
    """Event batch construction should reject ADD_NEW_ROI."""
    with pytest.raises(ValueError, match="ANALYZE_EXISTING_ROI"):
        EventBatchStrategy(
            channel=0,
            roi_mode=RoiBatchMode.ADD_NEW_ROI,
            roi_id=None,
            detection_params={"pre_post_win_sec": 0.1},
        )


def test_event_batch_skips_missing_parent() -> None:
    """Event batch should skip when Radon velocity analysis is absent."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    strategy = EventBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params={"pre_post_win_sec": 0.1},
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.SKIPPED_MISSING_DEPENDENCY
    assert result.message == "requires radon_velocity"
    assert acq.load_analysis_csv_calls == 0


def test_event_batch_ok_with_empty_events() -> None:
    """Event batch should succeed with an empty event store when parent exists."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id)
    strategy = EventBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params={"pre_post_win_sec": 0.1},
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK
    assert acq.analysis_set.get(AnalysisKey("event", 0, roi.roi_id)) is not None
    assert acq.load_analysis_csv_calls == 0


def test_event_batch_loads_and_releases_lazy_parent_table() -> None:
    """When parent exists without a table, batch should load then release parent table."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id, with_table=False)
    acq._lazy_velocity_table = _velocity_table()
    strategy = EventBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params={"pre_post_win_sec": 0.1},
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK
    assert acq.load_analysis_csv_calls == 1
    assert acq.analysis_csv_loaded is False
    parent = acq.analysis_set.get(AnalysisKey("radon_velocity", 0, roi.roi_id))
    assert parent is not None
    assert parent.get_plot_data() is None
    event = acq.analysis_set.get(AnalysisKey("event", 0, roi.roi_id))
    assert event is not None


def test_event_batch_loads_when_loaded_flag_true_but_plot_data_missing() -> None:
    """Load when parent plot data is missing even if analysis_csv_loaded is True.

    Reproduces backends where the coarse loaded flag stays true after a partial
    table release or when CSV sidecar paths are not used.
    """
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id, with_table=False)
    acq._lazy_velocity_table = _velocity_table()
    # Lie: claim tables are loaded while this ROI's velocity series is absent.
    acq.analysis_set._results_csv_loaded = True
    assert acq.analysis_csv_loaded is True
    strategy = EventBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params={"pre_post_win_sec": 0.1},
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK
    assert acq.load_analysis_csv_calls == 1
    parent = acq.analysis_set.get(AnalysisKey("radon_velocity", 0, roi.roi_id))
    assert parent is not None
    assert parent.get_plot_data() is None
    assert acq.analysis_csv_loaded is False


def test_heart_rate_batch_loads_lazy_parent_table() -> None:
    """Heart-rate batch should load unloaded parent plot data then release it."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id, with_table=False)
    acq._lazy_velocity_table = _velocity_table()
    strategy = HeartRateBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params=HeartRateAnalysis.get_default_detection_params(),
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK
    assert acq.load_analysis_csv_calls == 1
    parent = acq.analysis_set.get(AnalysisKey("radon_velocity", 0, roi.roi_id))
    assert parent is not None
    assert parent.get_plot_data() is None
    hr = acq.analysis_set.get(AnalysisKey("heart_rate", 0, roi.roi_id))
    assert hr is not None
    assert hr.result.summary


def test_heart_rate_batch_runs_with_parent() -> None:
    """Heart-rate batch should create and run when parent velocity exists."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id)
    strategy = HeartRateBatchStrategy(
        channel=0,
        roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
        roi_id=roi.roi_id,
        detection_params=HeartRateAnalysis.get_default_detection_params(),
    )

    result = strategy.process_file(acq, cancel_event=threading.Event())

    assert result.outcome is BatchFileOutcome.OK
    hr = acq.analysis_set.get(AnalysisKey("heart_rate", 0, roi.roi_id))
    assert hr is not None
    assert hr.result.summary


def test_preview_dependent_marks_missing_roi() -> None:
    """Dependent preview should skip files that lack the requested ROI."""
    acq = FakeAcqImage("/tmp/a.oir")

    rows = preview_dependent_batch_rows(
        [acq],
        analysis_name="event",
        roi_id=1,
        channel=0,
    )

    assert rows[0].outcome is BatchPreviewOutcome.SKIPPED_MISSING_ROI
    assert rows[0].message == "ROI 1 not in file"


def test_preview_dependent_marks_missing_parent() -> None:
    """Dependent preview should skip files without a parent analysis record."""
    acq = FakeAcqImage("/tmp/a.oir")
    roi = acq.rois.create_rect_roi()

    rows = preview_dependent_batch_rows(
        [acq],
        analysis_name="heart_rate",
        roi_id=roi.roi_id,
        channel=0,
    )

    assert rows[0].outcome is BatchPreviewOutcome.SKIPPED_MISSING_DEPENDENCY
    assert rows[0].message == "requires radon_velocity"


def test_preview_dependent_pending_when_parent_exists_without_table() -> None:
    """Dependent preview should treat unloaded parent tables as runnable."""
    acq = FakeAcqImage("/tmp/a.oir")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id, with_table=False)

    rows = preview_dependent_batch_rows(
        [acq],
        analysis_name="heart_rate",
        roi_id=roi.roi_id,
        channel=0,
    )

    assert rows[0].outcome is BatchPreviewOutcome.PENDING
    assert rows[0].message == "will run"


def test_rerun_dependents_of_runs_event_and_heart_rate() -> None:
    """rerun_dependents_of should refresh existing event and heart-rate analyses."""
    acq = FakeAcqImage("fake.tif")
    roi = acq.rois.create_rect_roi()
    _add_parent_velocity(acq, channel=0, roi_id=roi.roi_id)
    event = acq.analysis_set.create(
        "event",
        channel=0,
        roi_id=roi.roi_id,
        detection_params={"pre_post_win_sec": 0.1},
    )
    hr = acq.analysis_set.create(
        "heart_rate",
        channel=0,
        roi_id=roi.roi_id,
        detection_params=HeartRateAnalysis.get_default_detection_params(),
    )
    parent_key = AnalysisKey("radon_velocity", 0, roi.roi_id)

    rerun = acq.analysis_set.rerun_dependents_of(parent_key)

    assert set(rerun) == {event.key, hr.key}
    assert hr.result.summary


def test_event_batch_save_preserves_other_lazy_rois(tmp_path: Path) -> None:
    """After batch releases velocity, saving still persists only the changed events."""
    path = tmp_path / "lazy.tif"
    tifffile.imwrite(path, np.zeros((10, 20), dtype=np.uint8))
    source = AcqImage(str(path))
    keys = []
    for _ in range(2):
        roi = source.rois.create_rect_roi()
        parent = source.analysis_set.create("radon_velocity", channel=0, roi_id=roi.roi_id)
        parent.result.table = pd.DataFrame({"time_s": np.arange(8) / 10, "velocity": [1.0] * 4 + [2.0] * 4})
        event = source.analysis_set.create("event", channel=0, roi_id=roi.roi_id)
        event.add_event(0, 0.1, plot_data=parent.get_plot_data())
        keys.append(event.key)
    source.save()
    velocity_path = AcqAnalysisSet.analysis_csv_path(path, "radon_velocity")
    original = velocity_path.read_bytes()
    for threshold, expected in [(0.5, 2), (5.0, 1)]:
        acq = AcqImage(str(path), load_analysis_csv=False)
        strategy = EventBatchStrategy(
            channel=0,
            roi_mode=RoiBatchMode.ANALYZE_EXISTING_ROI,
            roi_id=keys[0].roi_id,
            detection_params={"window_sec": 0.2, "min_change_mm_s": threshold},
        )
        result = strategy.process_file(acq, cancel_event=threading.Event())
        assert result.outcome == BatchFileOutcome.OK, result.message
        assert not acq.analysis_csv_loaded
        acq.save()
        assert velocity_path.read_bytes() == original
        reopened = AcqImage(str(path))
        first, second = [reopened.analysis_set.get_required(key) for key in keys]
        assert len(first.get_events()) == expected
        assert first.get_events()[0].event_type == "user"
        assert first.detection_params["min_change_mm_s"] == threshold
        assert len(second.get_events()) == 1
        assert second.get_events()[0].event_type == "user"
