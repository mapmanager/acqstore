"""Tests for collection-level acqstore analysis pools."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from acqstore.acq_image.acq_analysis_set import AcqAnalysisSet
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.metadata import ExperimentMetadata
from acqstore.acq_image.analysis.event_analysis.event_analysis import AcqImageEvent, EventAnalysis, EventType
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import HeartRateAnalysis
from acqstore.acq_image.analysis.model import AnalysisPlotData
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
import pytest

from acqstore.acq_image.analysis.diameter_analysis.diameter_analysis import DiameterAnalysis
from acqstore.analysis_pool.base_analysis_pool import (
    AnalysisPool,
    PoolSelectionKey,
    pool_column_name,
)
from acqstore.analysis_pool.velocity_analysis_pool import VelocityAnalysisPool


class _FakeImages:
    """Minimal image-loader stand-in exposing channel information."""

    num_channels = 2

    def channels(self) -> list[int]:
        """Return fake channel indices."""
        return [0, 1]


class _FakeRois:
    """Minimal ROI-set stand-in exposing ROI ids."""

    def __init__(self, roi_ids: list[int]) -> None:
        self._roi_ids = list(roi_ids)

    def get_roi_ids(self) -> list[int]:
        """Return fake ROI ids."""
        return list(self._roi_ids)


class _PoolFakeAcqImage:
    """AcqImage-like object for analysis-pool tests."""

    def __init__(self, path: str) -> None:
        self.path = str(Path(path).resolve())
        self.file_id = self.path
        self.name = Path(self.path).name
        self.images = _FakeImages()
        self.rois = _FakeRois([1])
        self.analysis_set = AcqAnalysisSet(self.path)
        self._experimental_metadata = ExperimentMetadata(
            genotype='wt',
            age='P30',
            sex='F',
            branch_order=2,
            direction='upstream',
            depth=45.0,
            note='good quality',
        )

    def get_metadata_section(self, metadata_section_id: str) -> ExperimentMetadata:
        """Return experiment metadata for pool base-row tests."""
        if metadata_section_id == ExperimentMetadata.metadata_section_id:
            return self._experimental_metadata
        raise ValueError(f'Unknown metadata section_id: {metadata_section_id!r}')

    def get_schema_row(self) -> dict[str, object]:
        """Return file-list schema values used by the pool."""
        parent = Path(self.path).parent.name
        grandparent = Path(self.path).parent.parent.name
        return {
            "name": self.name,
            "saved": True,
            "path": self.path,
            "parent": parent,
            "grandparent": grandparent,
            "condition": "ctrl",
            "genotype": "wt",
            "num_channels": 2,
            "dims": "",
            "num_rois": 1,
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


class _SingleChannelImages(_FakeImages):
    """Single-channel fake image-loader."""

    num_channels = 1

    def channels(self) -> list[int]:
        """Return the only fake channel index."""
        return [0]


class _SingleChannelFakeAcqImage(_PoolFakeAcqImage):
    """Single-channel variant for row-refresh tests."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.images = _SingleChannelImages()

    def get_schema_row(self) -> dict[str, object]:
        """Return file-list schema values used by the pool."""
        row = super().get_schema_row()
        row["num_channels"] = 1
        return row


def _add_velocity(acq: _PoolFakeAcqImage, *, channel: int, roi_id: int = 1) -> RadonVelocityAnalysis:
    """Add a stub velocity analysis, the analysis that defines velocity-pool rows."""
    velocity = RadonVelocityAnalysis(channel=channel, roi_id=roi_id)
    velocity.result.summary = {"velocity_mean": 1.0}
    acq.analysis_set.add(velocity)
    return velocity


def _velocity_pool_with_rows(
    tmp_path: Path,
    *,
    channels: tuple[int, ...],
    file_factory: type[_PoolFakeAcqImage] = _PoolFakeAcqImage,
) -> tuple[AcqImageList, Path]:
    """Return a one-file list whose velocity pool has rows for ``channels``."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=file_factory)
    acq = images.get_file_by_index(0)
    for channel in channels:
        _add_velocity(acq, channel=channel)
    images.velocity_analysis_pool.rebuild()
    return images, file_path


def test_pool_column_name_skips_existing_prefix() -> None:
    assert pool_column_name("velocity", "velocity_mean") == "velocity_mean"
    assert pool_column_name("velocity", "analysis_date") == "velocity_analysis_date"
    assert pool_column_name("hr", "lomb_bpm") == "hr_lomb_bpm"
    assert pool_column_name("event", "num_events") == "event_num_events"


def test_velocity_analysis_pool_column_names_are_unique() -> None:
    columns = VelocityAnalysisPool.pool_column_names()
    assert len(columns) == len(set(columns))


def test_acq_image_list_owns_velocity_analysis_pool(tmp_path: Path) -> None:
    images, file_path = _velocity_pool_with_rows(
        tmp_path, channels=(0,), file_factory=_SingleChannelFakeAcqImage
    )

    assert hasattr(images, "velocity_analysis_pool")
    df = images.velocity_analysis_pool.get_dataframe()
    assert list(df["channel"]) == [0]
    assert list(df["roi_id"]) == [1]
    assert df.loc[0, "pool_row_id"] == AnalysisPool.build_pool_row_id(
        str(file_path.resolve()),
        channel=0,
        roi_id=1,
    )


def test_velocity_analysis_pool_has_no_rows_without_velocity_analysis(tmp_path: Path) -> None:
    """Selections without RadonVelocityAnalysis have no velocity-pool row."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")

    images = AcqImageList(str(file_path), file_factory=_PoolFakeAcqImage)
    df = images.velocity_analysis_pool.get_dataframe()

    assert df.empty
    assert list(df.columns) == list(VelocityAnalysisPool.pool_column_names())


def test_velocity_analysis_pool_rows_follow_velocity_analysis(tmp_path: Path) -> None:
    """Only the velocity-analyzed channel gets a row; columns stay complete."""
    images, file_path = _velocity_pool_with_rows(tmp_path, channels=(1,))
    df = images.velocity_analysis_pool.get_dataframe()

    assert len(df) == 1
    assert list(df["pool_row"]) == [0]
    assert set(df["pool_row_id"]) == {
        AnalysisPool.build_pool_row_id(str(file_path.resolve()), channel=1, roi_id=1),
    }
    assert "velocity_mean" in df.columns
    assert "velocity_analysis_date" in df.columns
    assert "velocity_analysis_time" in df.columns
    assert "velocity_analysis_version" in df.columns
    assert "hr_analysis_date" in df.columns
    assert "event_analysis_version" in df.columns
    assert "hr_status" in df.columns
    assert "event_num_events" in df.columns
    assert "velocity_velocity_mean" not in df.columns
    assert df.loc[0, "velocity_mean"] == 1.0
    assert pd.isna(df.loc[0, "hr_lomb_bpm"])
    assert df.loc[0, "age"] == "P30"
    assert df.loc[0, "sex"] == "F"
    assert df.loc[0, "branch_order"] == 2
    assert df.loc[0, "direction"] == "upstream"
    assert df.loc[0, "depth"] == 45.0
    assert df.loc[0, "note"] == "good quality"


def test_velocity_analysis_pool_refreshes_one_row_from_summaries(tmp_path: Path) -> None:
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_SingleChannelFakeAcqImage)
    acq = images.get_file_by_index(0)

    velocity = RadonVelocityAnalysis(channel=0, roi_id=1)
    velocity.result.summary = {
        "analysis_date": "260623",
        "analysis_time": "14:32:07.042",
        "analysis_version": 1,
        "num_windows": 3,
        "velocity_mean": 12.5,
        "velocity_median": 12.0,
        "velocity_cv": 0.1,
    }
    acq.analysis_set.add(velocity)

    hr = HeartRateAnalysis(channel=0, roi_id=1)
    hr.result.summary = {
        "analysis_date": "260623",
        "analysis_time": "14:32:07.042",
        "analysis_version": 1,
        "version": 1,
        "n_total": 10,
        "n_valid": 9,
        "valid_frac": 0.9,
        "status": "ok",
        "lomb": {"bpm": 300.0, "f_hz": 5.0, "status": "ok"},
        "welch": {"bpm": 306.0, "f_hz": 5.1, "status": "ok"},
        "agreement": {"delta_bpm": 6.0, "abs_delta_bpm": 6.0, "agree_ok": True},
    }
    acq.analysis_set.add(hr)

    plot_data = AnalysisPlotData(
        x=(0.0, 0.5, 1.0, 1.5, 2.0),
        y=(1.0, 1.0, 1.0, 1.0, 1.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    event = EventAnalysis(channel=0, roi_id=1)
    event.add_event(0.0, 0.5, plot_data=plot_data, event_type=EventType.USER)
    event.add_events([AcqImageEvent(2, 0.5, 2.0, EventType.RISE).with_stats(plot_data, 1.0)])
    event.result.summary["analysis_date"] = "260623"
    event.result.summary["analysis_time"] = "14:32:07.042"
    event.result.summary["analysis_version"] = event.analysis_version
    acq.analysis_set.add(event)

    images.velocity_analysis_pool.refresh_row(acq.file_id, channel=0, roi_id=1)
    df = images.velocity_analysis_pool.get_dataframe()

    assert df.loc[0, "velocity_num_windows"] == 3
    assert df.loc[0, "velocity_analysis_date"] == "260623"
    assert df.loc[0, "velocity_analysis_version"] == 1
    assert df.loc[0, "velocity_mean"] == 12.5
    assert df.loc[0, "hr_status"] == "ok"
    assert df.loc[0, "hr_lomb_bpm"] == 300.0
    assert df.loc[0, "hr_agreement_agree_ok"] is True
    assert df.loc[0, "event_num_events"] == 2
    assert df.loc[0, "event_user_events"] == 1
    assert df.loc[0, "event_rise_events"] == 1
    assert df.loc[0, "event_mean_duration"] == 1.0


def test_velocity_analysis_pool_remove_row_and_remove_roi(tmp_path: Path) -> None:
    images, file_path = _velocity_pool_with_rows(tmp_path, channels=(0, 1))

    images.velocity_analysis_pool.remove_row(str(file_path.resolve()), channel=0, roi_id=1)
    df = images.velocity_analysis_pool.get_dataframe()
    assert len(df) == 1
    assert list(df["channel"]) == [1]
    assert list(df["pool_row"]) == [0]

    images.velocity_analysis_pool.remove_roi(str(file_path.resolve()), roi_id=1)
    assert images.velocity_analysis_pool.get_dataframe().empty


def test_velocity_analysis_pool_to_csv(tmp_path: Path) -> None:
    images, _ = _velocity_pool_with_rows(
        tmp_path, channels=(0,), file_factory=_SingleChannelFakeAcqImage
    )
    out_path = tmp_path / "exports" / "velocity_pool.csv"

    images.velocity_analysis_pool.to_csv(out_path)

    loaded = pd.read_csv(out_path)
    assert list(loaded.columns) == list(images.velocity_analysis_pool.get_dataframe().columns)
    assert loaded.loc[0, "roi_id"] == 1


class _MissingNumericMetadataFakeAcqImage(_PoolFakeAcqImage):
    """AcqImage-like object whose numeric metadata is unset (``None``)."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self._experimental_metadata = ExperimentMetadata(genotype="wt")


def test_velocity_analysis_pool_exposes_nullable_numeric_metadata_dtypes(
    tmp_path: Path,
) -> None:
    """Pool rebuild should expose nullable numeric dtypes for typed metadata."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    missing_path = tmp_path / "missing.tif"
    missing_path.write_text("")

    def factory(path: str) -> _PoolFakeAcqImage:
        if Path(path).name == missing_path.name:
            return _MissingNumericMetadataFakeAcqImage(path)
        return _PoolFakeAcqImage(path)

    images = AcqImageList(str(tmp_path), file_factory=factory)
    for acq in images.get_files():
        _add_velocity(acq, channel=0)
    images.velocity_analysis_pool.rebuild()
    df = images.velocity_analysis_pool.get_dataframe()
    present = df[df["name"] == "sample.tif"]
    missing = df[df["name"] == "missing.tif"]

    assert str(df["branch_order"].dtype) == "Int64"
    assert str(df["depth"].dtype) == "Float64"
    assert not present.empty and not missing.empty
    assert (present["branch_order"] == 2).all()
    assert (present["depth"] == 45.0).all()
    assert missing["branch_order"].isna().all()
    assert missing["depth"].isna().all()


def test_pool_accept_column_reflects_rejected_metadata_without_extra_column(
    tmp_path: Path,
) -> None:
    """Pools keep one file-level ``accept`` column derived from metadata."""
    import numpy as np
    import tifffile

    from acqstore.acq_image.acq_image import AcqImage
    from acqstore.acq_image.roi import RectRoiBounds

    path = tmp_path / "rejected.tif"
    tifffile.imwrite(path, np.zeros((10, 20), dtype=np.uint8))
    source = AcqImage(str(path))
    roi = source.rois.create_rect_roi(RectRoiBounds(1, 6, 2, 10), name="roi")
    source.apply_metadata_patch("experiment_metadata", {"accepted": False})
    source.save()

    images = AcqImageList(str(tmp_path))
    _add_velocity(images.get_file_by_index(0), channel=0, roi_id=roi.roi_id)
    images.velocity_analysis_pool.rebuild()
    df = images.velocity_analysis_pool.get_dataframe()

    assert not df.empty
    assert (df["accept"] == False).all()  # noqa: E712 - pandas elementwise compare
    assert "accepted" not in df.columns


def test_velocity_analysis_pool_skips_diameter_analyzed_selection(tmp_path: Path) -> None:
    """Diameter is exclusive with velocity, so a diameter ROI has no velocity row."""
    images, _ = _velocity_pool_with_rows(tmp_path, channels=(0,))
    acq = images.get_file_by_index(0)
    acq.analysis_set.add(DiameterAnalysis(channel=1, roi_id=1))
    images.velocity_analysis_pool.rebuild()

    df = images.velocity_analysis_pool.get_dataframe()
    assert list(df["channel"]) == [0]


def test_velocity_analysis_pool_refresh_row_adds_and_removes_with_analysis(tmp_path: Path) -> None:
    """refresh_row creates a row once velocity exists and drops it when removed."""
    file_path = tmp_path / "sample.tif"
    file_path.write_text("")
    images = AcqImageList(str(file_path), file_factory=_SingleChannelFakeAcqImage)
    acq = images.get_file_by_index(0)
    pool = images.velocity_analysis_pool

    pool.refresh_row(acq.file_id, channel=0, roi_id=1)
    assert pool.get_dataframe().empty

    velocity = _add_velocity(acq, channel=0)
    pool.refresh_row(acq.file_id, channel=0, roi_id=1)
    assert len(pool.get_dataframe()) == 1

    acq.analysis_set.remove(velocity.key)
    pool.refresh_row(acq.file_id, channel=0, roi_id=1)
    assert pool.get_dataframe().empty


def test_velocity_analysis_pool_row_ids_and_selection_round_trip(tmp_path: Path) -> None:
    """row_ids_for_selection and selection_for_row_id are inverse lookups."""
    images, file_path = _velocity_pool_with_rows(tmp_path, channels=(0,))
    pool = images.velocity_analysis_pool
    file_id = str(file_path.resolve())

    assert pool.row_id_column == "pool_row_id"
    row_ids = pool.row_ids_for_selection(file_id, channel=0, roi_id=1)
    assert row_ids == (AnalysisPool.build_pool_row_id(file_id, channel=0, roi_id=1),)
    assert pool.selection_for_row_id(row_ids[0]) == PoolSelectionKey(file_id=file_id, channel=0, roi_id=1)
    assert pool.row_ids_for_selection(file_id, channel=1, roi_id=1) == ()
    with pytest.raises(KeyError):
        pool.selection_for_row_id("missing")


def test_velocity_analysis_pool_row_analysis_is_radon_velocity() -> None:
    """The velocity pool's rows are defined by the radon velocity analysis."""
    assert VelocityAnalysisPool.row_analysis_cls is RadonVelocityAnalysis
