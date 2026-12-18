"""Tests for event pool-facing APIs and AcqImageList cache."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from acqstore.acq_image.acq_analysis_set import AcqAnalysisSet
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.analysis.event_analysis.event_analysis import (
    AcqImageEvent,
    EventAnalysis,
    EventStats,
    EventType,
)
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.acq_image.metadata import ExperimentMetadata
from acqstore.analysis_pool.event_analysis_pool import EventAnalysisPool
from acqstore.analysis_pool.base_analysis_pool import PoolSelectionKey


class _SingleChannelImages:
    """Minimal image-loader stand-in exposing one channel."""

    num_channels = 1

    def channels(self) -> list[int]:
        """Return fake channel indices."""
        return [0]


class _FakeRois:
    """Minimal ROI-set stand-in exposing ROI ids."""

    def __init__(self, roi_ids: list[int]) -> None:
        self._roi_ids = list(roi_ids)

    def get_roi_ids(self) -> list[int]:
        """Return fake ROI ids."""
        return list(self._roi_ids)


class _PoolFakeAcqImage:
    """AcqImage-like object for event pool tests."""

    def __init__(self, path: str) -> None:
        self.path = str(Path(path).resolve())
        self.file_id = self.path
        self.name = Path(self.path).name
        self.images = _SingleChannelImages()
        self.rois = _FakeRois([1])
        self.analysis_set = AcqAnalysisSet(self.path)
        self._experimental_metadata = ExperimentMetadata(
            genotype="wt",
            age="P30",
            sex="F",
            branch_order=2,
            direction="upstream",
            depth=45.0,
            note="good quality",
        )

    def get_metadata_section(self, metadata_section_id: str) -> ExperimentMetadata:
        """Return experiment metadata for pool base-row tests."""
        if metadata_section_id == ExperimentMetadata.metadata_section_id:
            return self._experimental_metadata
        raise ValueError(f"Unknown metadata section_id: {metadata_section_id!r}")

    def get_schema_row(self) -> dict[str, object]:
        """Return file-list schema values used by the pool."""
        return {
            "name": self.name,
            "path": self.path,
            "parent": Path(self.path).parent.name,
            "grandparent": Path(self.path).parent.parent.name,
            "condition": "ctrl",
            "genotype": "wt",
            "num_channels": 1,
            "accept": True,
        }

    def get_default_channel(self) -> int:
        """Return default channel for AcqImageList tests."""
        return 0

    def get_default_roi(self) -> int:
        """Return default ROI for AcqImageList tests."""
        return 1

    def get_image_physical_units(self) -> tuple[float, float]:
        """Return fake physical pixel spacing."""
        return (0.01, 0.2)


def _event(event_id: int, *, x0: float, x1: float, event_type: EventType = EventType.USER) -> AcqImageEvent:
    return AcqImageEvent(
        id=event_id,
        x0=x0,
        x1=x1,
        event_type=event_type,
        event_stats=EventStats(n=3, mean=10.0 * event_id, min=1.0, max=2.0, std=0.5, se=0.1, cv=0.05),
        pre_win_stats=EventStats(n=1, mean=1.0, min=1.0, max=1.0, std=0.0, se=0.0, cv=0.0),
        post_win_stats=EventStats(n=1, mean=2.0, min=2.0, max=2.0, std=0.0, se=0.0, cv=0.0),
    )


def _analysis_with_events(events: tuple[AcqImageEvent, ...]) -> EventAnalysis:
    analysis = EventAnalysis(channel=0, roi_id=1)
    if events:
        analysis.add_events(list(events))
    return analysis


def _add_event_analysis(acq: _PoolFakeAcqImage, events: tuple[AcqImageEvent, ...]) -> EventAnalysis:
    """Add a stub velocity parent plus one event analysis for channel 0 / ROI 1."""
    velocity = RadonVelocityAnalysis(channel=0, roi_id=1)
    velocity.result.summary = {"velocity_mean": 1.0}
    acq.analysis_set.add(velocity)
    analysis = _analysis_with_events(events)
    acq.analysis_set.add(analysis)
    return analysis


def test_pool_event_columns_are_stable() -> None:
    """Flattened event columns should include identity and window stats."""
    columns = EventAnalysis.get_pool_event_columns()
    assert columns[:5] == ("event_id", "event_type", "x0", "x1", "duration")
    assert "event_mean" in columns
    assert "pre_n" in columns
    assert "post_cv" in columns


def test_pool_event_rows_flatten_stats() -> None:
    """Pool event rows should expose scalar stats for NicePool/CSV export."""
    analysis = _analysis_with_events((_event(1, x0=1.0, x1=3.0),))
    rows = analysis.get_pool_event_rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["event_id"] == 1
    assert row["event_type"] == "user"
    assert row["duration"] == 2.0
    assert row["event_mean"] == 10.0
    assert row["pre_mean"] == 1.0
    assert row["post_mean"] == 2.0
    assert set(row) == set(EventAnalysis.get_pool_event_columns())


def test_event_pool_has_no_rows_without_event_analysis(tmp_path: Path) -> None:
    """Selections without event analysis have no event-pool rows."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)

    assert hasattr(images, "event_analysis_pool")
    df = images.event_analysis_pool.get_dataframe()
    assert df.empty
    assert list(df.columns) == list(EventAnalysisPool.pool_column_names())


def test_event_pool_selection_for_row_id_round_trip(tmp_path: Path) -> None:
    """Event row IDs map back to their file/channel/ROI selection."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)
    acq = images.get_file_by_index(0)
    _add_event_analysis(acq, ())
    pool = images.event_analysis_pool
    pool.refresh_rows(acq.file_id, channel=0, roi_id=1)

    assert pool.row_id_column == "pool_row_id"
    (row_id,) = pool.row_ids_for_selection(acq.file_id, channel=0, roi_id=1, event_row_types=())
    assert pool.selection_for_row_id(row_id) == PoolSelectionKey(file_id=acq.file_id, channel=0, roi_id=1)
    with pytest.raises(KeyError):
        pool.selection_for_row_id("missing")


def test_event_pool_creates_one_row_for_zero_events(tmp_path: Path) -> None:
    """Completed analysis with zero events should be visible as no_events."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)
    acq = images.get_file_by_index(0)
    _add_event_analysis(acq, ())

    images.event_analysis_pool.refresh_rows(acq.file_id, channel=0, roi_id=1)
    df = images.event_analysis_pool.get_dataframe()

    assert len(df) == 1
    assert df.loc[0, "event_row_type"] == "no_events"
    assert df.loc[0, "num_events"] == 0
    assert pd.isna(df.loc[0, "event_id"])


def test_event_pool_creates_one_row_per_event(tmp_path: Path) -> None:
    """Completed analysis with events should produce one row per event."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)
    acq = images.get_file_by_index(0)
    _add_event_analysis(
        acq,
        (
            _event(1, x0=1.0, x1=2.0, event_type=EventType.RISE),
            _event(2, x0=2.0, x1=4.0, event_type=EventType.NAN_GAP),
        ),
    )

    images.event_analysis_pool.refresh_rows(acq.file_id, channel=0, roi_id=1)
    df = images.event_analysis_pool.get_dataframe()

    assert len(df) == 2
    assert list(df["event_row_type"]) == ["event", "event"]
    assert list(df["event_id"]) == [1, 2]
    assert list(df["event_type"]) == ["rise", "nan_gap"]
    assert list(df["duration"]) == [1.0, 2.0]
    assert df.loc[0, "num_events"] == 2
    assert df["pool_row_id"].is_unique


def test_event_pool_row_ids_for_selection_returns_event_rows(tmp_path: Path) -> None:
    """row_ids_for_selection should return event row ids for one selection."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)
    acq = images.get_file_by_index(0)
    _add_event_analysis(acq, (_event(1, x0=0.0, x1=1.0), _event(2, x0=1.0, x1=2.0)))
    images.event_analysis_pool.refresh_rows(acq.file_id, channel=0, roi_id=1)

    row_ids = images.event_analysis_pool.row_ids_for_selection(acq.file_id, channel=0, roi_id=1)
    assert len(row_ids) == 2
    assert all("event_row_type=event" in row_id for row_id in row_ids)


def test_event_pool_column_schema_is_unique() -> None:
    """Pool column construction should reject collisions."""
    columns = EventAnalysisPool.pool_column_names()
    assert len(columns) == len(set(columns))
    assert "event_row_type" in columns
    assert "duration" in columns
