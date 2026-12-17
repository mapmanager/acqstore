"""Tests for Radon-dependent event analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.analysis.event_analysis.change_detection import detect_changes

from acqstore.acq_image.analysis.event_analysis.event_analysis import (
    AcqImageEvent,
    EventAnalysis,
    EventStats,
    EventType,
    calculate_window_stats,
)
from acqstore.acq_image.analysis.model import AnalysisCancelled, AnalysisPlotData, AnalysisResult, AnalysisRunContext, BaseAnalysis


class DummyRadonAnalysis(BaseAnalysis):
    """Minimal parent analysis exposing canonical plot data."""

    analysis_name = "radon_velocity"

    def __init__(self, plot_data: AnalysisPlotData) -> None:
        """Create the dummy parent analysis.

        Args:
            plot_data: Plot data returned by ``get_plot_data``.
        """
        super().__init__(channel=0, roi_id=1)
        self._plot_data = plot_data

    def run(self, data_provider, *, context=None, dependencies=None) -> AnalysisResult:
        """Return the existing empty result."""
        return self.result

    def get_plot_data(self) -> AnalysisPlotData:
        """Return configured plot data."""
        return self._plot_data


def test_calculate_window_stats_returns_null_values_for_empty_window() -> None:
    """Empty windows should produce strict-JSON-compatible null stats."""
    plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0),
        y=(10.0, 20.0, 30.0),
        x_label="Time (s)",
        y_label="Velocity",
    )

    stats = calculate_window_stats(plot_data, 5.0, 6.0, True, True)

    assert stats == EventStats()
    assert stats.to_json_dict() == {
        "n": 0,
        "mean": None,
        "min": None,
        "max": None,
        "std": None,
        "se": None,
        "cv": None,
    }


def test_add_event_uses_parent_plot_data_and_configured_windows() -> None:
    """Adding an event should fill event/pre/post stats from plot data."""
    plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0, 3.0, 4.0),
        y=(10.0, 20.0, 30.0, 40.0, 50.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    analysis = EventAnalysis(channel=0, roi_id=1, detection_params={"pre_post_win_sec": 1.0})

    event = analysis.add_event(1.0, 3.0, plot_data=plot_data)

    assert event.event_stats.n == 3
    assert event.event_stats.mean == 30.0
    assert event.pre_win_stats.n == 1
    assert event.pre_win_stats.mean == 10.0
    assert event.post_win_stats.n == 1
    assert event.post_win_stats.mean == 50.0


def test_reanalysis_updates_stats_but_preserves_event_coordinates() -> None:
    """Running event analysis after parent changes should preserve x0/x1."""
    old_plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(1.0, 2.0, 3.0, 4.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    new_plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(10.0, 20.0, 30.0, 40.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    analysis = EventAnalysis(channel=0, roi_id=1, detection_params={"pre_post_win_sec": 1.0})
    analysis.add_event(1.0, 2.0, plot_data=old_plot_data)

    result = analysis.run(
        data_provider=object(),
        dependencies={"radon_velocity": DummyRadonAnalysis(new_plot_data)},
    )
    [event] = analysis.get_events()

    assert event.x0 == 1.0
    assert event.x1 == 2.0
    assert event.event_stats.mean == 25.0
    assert "events" not in result.summary
    assert result.table is not None
    assert float(result.table.loc[0, "event_mean"]) == 25.0


def test_load_json_requires_supported_summary_version() -> None:
    """Unsupported event summary versions should fail closed."""
    analysis = EventAnalysis(channel=0, roi_id=1)

    try:
        analysis.load_json_dict(
            {
                "analysis_name": "event",
                "channel": 0,
                "roi_id": 1,
                "detection_params": {"pre_post_win_sec": 1.0},
                "summary": {
                    "version": 1,
                    "events": [{"id": 1, "x0": 0.0, "x1": 1.0, "event_type": "user"}],
                },
            }
        )
    except ValueError as exc:
        assert "Unsupported event summary version" in str(exc)
    else:  # pragma: no cover - defensive assertion branch
        raise AssertionError("old event JSON loaded unexpectedly")


def test_load_json_imports_legacy_nested_events_once() -> None:
    """Legacy nested summary events should import into the result table once."""
    analysis = EventAnalysis(channel=0, roi_id=1)
    analysis.load_json_dict(
        {
            "analysis_name": "event",
            "channel": 0,
            "roi_id": 1,
            "detection_params": {"pre_post_win_sec": 1.0},
            "summary": {
                "version": 2,
                "parent_analysis_name": "radon_velocity",
                "events": [
                    {
                        "id": 1,
                        "x0": 0.0,
                        "x1": 1.0,
                        "event_type": "user",
                        "duration": 1.0,
                        "event_stats": {
                            "n": 2,
                            "mean": 1.5,
                            "min": 1.0,
                            "max": 2.0,
                            "std": 0.5,
                            "se": 0.25,
                            "cv": 1.0 / 3.0,
                        },
                        "pre_win_stats": {
                            "n": 0,
                            "mean": None,
                            "min": None,
                            "max": None,
                            "std": None,
                            "se": None,
                            "cv": None,
                        },
                        "post_win_stats": {
                            "n": 0,
                            "mean": None,
                            "min": None,
                            "max": None,
                            "std": None,
                            "se": None,
                            "cv": None,
                        },
                    }
                ],
            },
        }
    )

    assert "events" not in analysis.result.summary
    assert analysis.result.summary["num_events"] == 1
    assert analysis.result.table is not None
    assert len(analysis.result.table) == 1
    assert analysis.get_events()[0].event_stats.mean == 1.5
    assert "events" not in analysis.to_json_dict()["summary"]


def test_event_table_csv_roundtrip_rebuilds_store() -> None:
    """Saving and loading event CSV should rebuild the in-memory store."""
    plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(10.0, 20.0, 30.0, 40.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    analysis = EventAnalysis(channel=0, roi_id=1, detection_params={"pre_post_win_sec": 1.0})
    analysis.add_events([AcqImageEvent(1, 1.0, 2.0, EventType.RISE).with_stats(plot_data, 1.0)])

    table = analysis.table_with_bookkeeping()
    assert table is not None
    loaded = EventAnalysis(channel=0, roi_id=1, detection_params={"pre_post_win_sec": 1.0})
    loaded.result.table = table.drop(columns=["channel", "roi_id"])
    loaded.after_result_table_loaded()

    assert len(loaded.get_events()) == 1
    assert loaded.get_events()[0].event_type == EventType.RISE
    assert loaded.get_events()[0].x0 == 1.0
    assert loaded.result.summary["num_events"] == 1
    assert "events" not in loaded.result.summary


def test_event_type_includes_nan_gap() -> None:
    """EventType should expose the nan_gap category used by kymflow import."""
    assert EventType.NAN_GAP.value == "nan_gap"
    assert {member.value for member in EventType} == {
        "user",
        "rise",
        "fall",
        "transient",
        "nan_gap",
    }


def test_summary_columns_and_values_include_nan_gap_events() -> None:
    """Pool summary schema/values should count nan_gap events."""
    plot_data = AnalysisPlotData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(10.0, 20.0, 30.0, 40.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    analysis = EventAnalysis(channel=0, roi_id=1, detection_params={"pre_post_win_sec": 1.0})
    analysis.add_events(
        [
            AcqImageEvent(1, 1.0, 2.0, EventType.NAN_GAP).with_stats(plot_data, 1.0),
            AcqImageEvent(2, 2.0, 3.0, EventType.RISE).with_stats(plot_data, 1.0),
        ]
    )

    assert "nan_gap_events" in analysis.get_summary_columns()
    values = analysis.get_summary_values()
    assert values["num_events"] == 2
    assert values["nan_gap_events"] == 1
    assert values["rise_events"] == 1
    assert values["user_events"] == 0
    assert values["fall_events"] == 0
    assert values["transient_events"] == 0


def test_signed_threshold_and_adaptation() -> None:
    """A step peaks at the shared boundary and equality qualifies on either side."""
    values = [-2.0] * 6 + [-1.0] * 6 + [-2.0] * 6
    times = np.arange(18) / 10
    assert detect_changes(times, values, window_sec=0.4, min_change_mm_s=0.75, refractory_sec=0) == [
        (5, 7, "rise"), (11, 13, "fall")
    ]
    assert detect_changes(times, values, window_sec=0.4, min_change_mm_s=1) == []
    assert detect_changes(range(13), [2] * 6 + [-2] * 7, window_sec=4, min_change_mm_s=2) == [(4, 8, "fall")]


def test_oscillation_with_and_without_step() -> None:
    """Averaging a full cycle rejects repeated excursions but preserves a step."""
    times = np.arange(100) / 100
    velocity = np.sin(2 * np.pi * 5 * times)
    settings = dict(window_sec=0.2, min_change_mm_s=0.45)
    assert detect_changes(times, velocity, **settings) == []
    velocity[50:] += 2
    assert detect_changes(times, velocity, **settings) == [(35, 65, "rise")]


def test_refractory_period_uses_last_accepted_end() -> None:
    """A skipped fall does not delay the next rise, including at the exact boundary."""
    t = np.arange(16) / 10
    v = [0] * 4 + [1] * 4 + [0] * 4 + [1] * 4
    settings = dict(window_sec=0.2, min_change_mm_s=0.5)
    assert detect_changes(t, v, **settings, refractory_sec=0) == [
        (3, 5, "rise"), (7, 9, "fall"), (11, 13, "rise")
    ]
    kept = [(3, 5, "rise"), (11, 13, "rise")]
    assert detect_changes(t, v, **settings) == kept[:1]
    assert detect_changes(t, v, **settings, refractory_sec=0.6) == kept
    assert detect_changes(t, v, **settings, refractory_sec=0.61) == kept[:1]


@pytest.mark.parametrize("duration", [-0.1, np.nan, np.inf])
def test_invalid_refractory_period(duration: float) -> None:
    """Both the analysis and direct detector reject invalid durations."""
    with pytest.raises(ValueError, match="refractory_sec"):
        EventAnalysis(channel=0, roi_id=1, detection_params={"refractory_sec": duration})
    with pytest.raises(ValueError, match="refractory_sec"):
        detect_changes([], [], window_sec=0.2, min_change_mm_s=0.5, refractory_sec=duration)


def test_default_gap_duration_uses_elapsed_time() -> None:
    """Equal sample counts can span different durations on an irregular axis."""
    data = AnalysisPlotData((0, 0.21, 0.3, 0.4, 0.62), (np.nan, np.nan, 1, np.nan, np.nan), "t", "v")
    analysis = EventAnalysis(channel=0, roi_id=1)
    events = analysis.detect_events(data)
    assert [(e.x0, e.x1, e.event_type) for e in events] == [(0.4, 0.62, EventType.NAN_GAP)]


@pytest.mark.parametrize("duration", [0, -1, np.nan, np.inf])
def test_invalid_gap_duration(duration: float) -> None:
    """Gap durations must be positive and finite."""
    with pytest.raises(ValueError, match="min_nan_gap_sec"):
        detect_changes([], [], window_sec=0.2, min_change_mm_s=0.35, min_nan_gap_sec=duration)


def test_missing_estimates_are_excluded_from_both_means() -> None:
    """A single finite value suffices, even when the boundary sample is missing."""
    values = [1] * 4 + [np.nan] * 2 + [2] * 5
    t = range(len(values))
    settings = dict(window_sec=3, min_change_mm_s=1)
    assert detect_changes(t, values, **settings, detect_nan_gaps=False) == [(4, 6, "rise")]
    assert detect_changes(t, values, **settings, detect_nan_gaps=True) == [
        (4, 6, "rise"), (4, 5, "nan_gap")
    ]
    assert detect_changes(t, values, **settings, detect_nan_gaps=True, min_nan_gap_sec=2) == [
        (4, 6, "rise")
    ]


def test_empty_windows_interrupt_comparisons() -> None:
    """A long gap prevents a comparison across the step and still reports independently."""
    nan = np.nan
    values = [nan, nan, 1, 1, 1, nan, nan, nan, -5, -5, -5, -5, -4, -4, -4, nan, nan, nan]
    t = range(len(values))
    settings = dict(window_sec=2, min_change_mm_s=0.5)
    assert detect_changes(t, values, **settings, detect_nan_gaps=False) == [(11, 13, "rise")]
    assert detect_changes(t, values, **settings, detect_nan_gaps=True) == [
        (0, 1, "nan_gap"), (5, 7, "nan_gap"), (11, 13, "rise"), (15, 17, "nan_gap")
    ]
    for trace in [[], [nan], [nan] * 10, [1, nan] * 10, [1, 2]]:
        assert detect_changes(range(len(trace)), trace, **settings, detect_nan_gaps=False) == []


def test_detection_replaces_only_automatic_events() -> None:
    """Preview, cancellation, redetection and edit restrictions preserve manual rows."""
    data = AnalysisPlotData(tuple(range(9)), (1.0,) * 4 + (2.0, 2.0, 2.0, np.nan, np.nan), "t", "v")
    deps = {"radon_velocity": DummyRadonAnalysis(data)}
    analysis = EventAnalysis(channel=0, roi_id=1, detection_params={"window_sec": 2.0, "detect_nan_gaps": True})
    manual = analysis.add_event(0, 1, plot_data=data, event_id=7)
    preview = analysis.detect_events(data)
    assert analysis.get_events() == [manual]
    assert [e.event_type for e in preview] == [EventType.RISE, EventType.NAN_GAP]
    assert preview[1].event_stats.n == 0
    assert preview[1].pre_win_stats.mean == 2
    for _ in range(2):
        analysis.run(object(), dependencies=deps)
        assert analysis.get_events() == [manual, *preview]
    with pytest.raises(ValueError, match="USER"):
        analysis.add_event(1, 2, plot_data=data, event_type=EventType.FALL)
    with pytest.raises(ValueError, match="read-only"):
        analysis.update_event(7, plot_data=data, event_type=EventType.RISE)
    with pytest.raises(ValueError, match="read-only"):
        analysis.update_event(8, plot_data=data, x0=2)
    with pytest.raises(ValueError, match="read-only"):
        analysis.delete_event(9)
    analysis.set_detection_params({"min_change_mm_s": 10, "detect_nan_gaps": False})
    checks = iter((False, True))
    with pytest.raises(AnalysisCancelled):
        analysis.run(object(), dependencies=deps, context=AnalysisRunContext(cancel_callback=lambda: next(checks)))
    assert analysis.get_events() == [manual, *preview]
    analysis.run(object(), dependencies=deps)
    assert analysis.get_events() == [manual]
    assert analysis.update_event(7, plot_data=data, x1=3).x1 == 3
    analysis.delete_event(7)
    assert not analysis.get_events()


def test_invalid_change_inputs() -> None:
    """Reject invalid settings, infinite estimates and ambiguous time axes."""
    for settings in ({"min_change_mm_s": 0}, {"window_sec": np.nan}, {"min_nan_gap_sec": 0}):
        with pytest.raises(ValueError):
            EventAnalysis(channel=0, roi_id=1, detection_params=settings)
    for times, values in [([1, 1], [1, 2]), ([1, np.nan], [1, 2]), ([1], [np.inf]), ([1], []), ([[1]], [[2]])]:
        with pytest.raises(ValueError):
            detect_changes(times, values, window_sec=1, min_change_mm_s=1)


@pytest.mark.parametrize("replace_parent", [True, False])
def test_lazy_detection_preserves_saved_manual_rows(tmp_path: Path, replace_parent: bool) -> None:
    """A missing event table must not cause a fresh parent to be overwritten."""
    path = tmp_path / "velocity.tif"
    tifffile.imwrite(path, np.zeros((10, 20), dtype=np.uint8))
    acq = AcqImage(str(path))
    roi = acq.rois.create_rect_roi()
    parent = acq.analysis_set.create("radon_velocity", channel=0, roi_id=roi.roi_id)
    parent.result.table = pd.DataFrame({"time_s": np.arange(8) / 10, "velocity": [1.0] * 4 + [2.0] * 4})
    event = acq.analysis_set.create("event", channel=0, roi_id=roi.roi_id, detection_params={"window_sec": 0.2})
    event.add_event(0, 0.1, plot_data=parent.get_plot_data(), event_id=5)
    acq.save()
    loaded = AcqImage(str(path), load_analysis_csv=False)
    current = loaded.analysis_set.get_required(parent.key)
    assert current.result.table is None
    if replace_parent:
        current.result.table = parent.result.table.assign(velocity=[3.0] * 4 + [1.0] * 4)
        current.set_dirty()
    loaded.analysis_set.run_analysis(event.key)
    manual, auto = loaded.analysis_set.get_required(event.key).get_events()
    assert manual.id == 5 and manual.event_type == EventType.USER
    assert manual.event_stats.mean == (3 if replace_parent else 1)
    assert auto.event_type == (EventType.FALL if replace_parent else EventType.RISE)
    if replace_parent:
        assert current.is_dirty()
    current.result.table["velocity"] = 0
    loaded.analysis_set.rerun_dependents_of(parent.key)
    refreshed = loaded.analysis_set.get_required(event.key).get_events()
    assert len(refreshed) == 2 and refreshed[1].event_stats.mean == 0
