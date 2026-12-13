"""Tests for kymflow-v1 imported Radon velocity protection gates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from acqstore.acq_image.acq_analysis_set import AcqAnalysisSet
from acqstore.acq_image.analysis.model import AnalysisExclusionError
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    KYMFLOW_V1_VELOCITY_SOURCE,
    VELOCITY_SOURCE_SUMMARY_KEY,
    RadonVelocityAnalysis,
    is_kymflow_v1_imported_velocity,
)
from acqstore.acq_image.io.kymflow_v1.map import velocity_summary_from_table


class FakeProvider:
    """Minimal analysis data provider."""

    def get_roi_image(self, channel: int, roi_id: int) -> np.ndarray:
        """Return synthetic ROI image.

        Args:
            channel: Channel index.
            roi_id: ROI identifier.

        Returns:
            Two-dimensional synthetic kymograph.
        """
        _ = channel, roi_id
        image = np.zeros((48, 64), dtype=np.float32)
        image[:, 20:40] = 180.0
        return image

    def get_image_physical_units(self) -> tuple[float, float]:
        """Return synthetic physical units.

        Returns:
            ``(seconds_per_line, um_per_pixel)``.
        """
        return (0.001, 0.25)


def _imported_radon(analysis_set: AcqAnalysisSet) -> RadonVelocityAnalysis:
    """Create a radon_velocity analysis marked as kymflow v1 import."""
    analysis = analysis_set.create("radon_velocity", channel=0, roi_id=1)
    assert isinstance(analysis, RadonVelocityAnalysis)
    analysis.result.summary = {
        "analysis_date": "260101",
        "analysis_time": "00:00:00.000",
        "analysis_version": 1,
        VELOCITY_SOURCE_SUMMARY_KEY: KYMFLOW_V1_VELOCITY_SOURCE,
        "num_windows": 1,
        "velocity_mean": 1.0,
        "velocity_median": 1.0,
        "velocity_cv": 0.0,
    }
    return analysis


def test_is_kymflow_v1_imported_velocity_false_when_marker_missing() -> None:
    """Native / unmarked summaries must not be treated as imported."""
    analysis = RadonVelocityAnalysis(channel=0, roi_id=1)
    analysis.result.summary = {"analysis_version": 1}
    assert is_kymflow_v1_imported_velocity(analysis) is False


def test_velocity_summary_from_table_sets_kymflow_marker() -> None:
    """Import summary helper must stamp velocity_source."""
    table = pd.DataFrame(
        {
            "time_s": [0.0, 0.1],
            "time_index": [0.0, 1.0],
            "theta_deg": [np.nan, np.nan],
            "velocity": [1.0, 2.0],
        }
    )
    summary = velocity_summary_from_table(
        table,
        analyzed_at="2026-01-01T12:00:00",
        analysis_version=1,
    )
    assert summary[VELOCITY_SOURCE_SUMMARY_KEY] == KYMFLOW_V1_VELOCITY_SOURCE
    assert summary["analysis_version"] == 1
    assert summary["num_windows"] == 2
    assert summary["velocity_n_valid"] == 2
    assert summary["velocity_n_missing"] == 0
    assert summary["velocity_valid_frac"] == pytest.approx(1.0)
    assert summary["velocity_mean"] == pytest.approx(1.5)


def test_velocity_summary_from_table_does_not_blank_imported_velocity() -> None:
    """Import must keep the mapped velocity column and still refresh summary."""
    table = pd.DataFrame(
        {
            "time_s": [0.0, 0.1, 0.2],
            "time_index": [0.0, 1.0, 2.0],
            "theta_deg": [np.nan, np.nan, np.nan],
            "velocity": [1.0, np.nan, 1e7],
        }
    )
    original = table["velocity"].to_numpy(dtype=float).copy()
    summary = velocity_summary_from_table(
        table,
        analyzed_at="2026-01-01T12:00:00",
        analysis_version=1,
    )
    np.testing.assert_array_equal(table["velocity"].to_numpy(dtype=float), original)
    assert summary["num_windows"] == 3
    assert summary["velocity_n_valid"] == 2
    assert summary["velocity_n_missing"] == 1
    assert summary["velocity_mean"] == pytest.approx((1.0 + 1e7) / 2)


def test_remove_refuses_kymflow_v1_velocity_without_force() -> None:
    """Removing imported velocity without force must raise."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    analysis = _imported_radon(analysis_set)

    with pytest.raises(AnalysisExclusionError, match="kymflow v1"):
        analysis_set.remove(analysis.key)

    assert analysis_set.get(analysis.key) is analysis


def test_remove_allows_kymflow_v1_velocity_with_force() -> None:
    """force=True must allow removing imported velocity."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    analysis = _imported_radon(analysis_set)

    assert analysis_set.remove(analysis.key, force=True) is True
    assert analysis_set.get(analysis.key) is None


def test_run_analysis_refuses_kymflow_v1_velocity_without_force() -> None:
    """Re-running imported velocity without force must raise."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    analysis = _imported_radon(analysis_set)

    with pytest.raises(AnalysisExclusionError, match="kymflow v1"):
        analysis_set.run_analysis(analysis.key)


def test_delete_roi_refuses_when_roi_has_kymflow_v1_velocity() -> None:
    """delete_roi (and therefore CloudScope ROI edit) must refuse."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    analysis = _imported_radon(analysis_set)

    with pytest.raises(AnalysisExclusionError, match="kymflow v1"):
        analysis_set.delete_roi(1)

    assert analysis_set.get(analysis.key) is analysis


def test_delete_roi_allows_kymflow_v1_velocity_with_force() -> None:
    """force=True must allow delete_roi for imported velocity ROIs."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    _imported_radon(analysis_set)

    removed = analysis_set.delete_roi(1, force=True)
    assert removed == 1
    assert analysis_set.as_list() == []


def test_native_velocity_remove_and_delete_roi_still_allowed() -> None:
    """Unmarked native radon_velocity remains mutable."""
    analysis_set = AcqAnalysisSet("fake.tif", data_provider=FakeProvider())
    analysis = analysis_set.create("radon_velocity", channel=0, roi_id=1)
    analysis.result.summary = {"analysis_version": 1}

    assert is_kymflow_v1_imported_velocity(analysis) is False
    assert analysis_set.remove(analysis.key) is True

    native = analysis_set.create("radon_velocity", channel=0, roi_id=2)
    native.result.summary = {"analysis_version": 1}
    assert analysis_set.delete_roi(2) == 1
