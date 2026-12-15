"""Event analysis for AcqImage channel/ROI selections.

Event analysis stores user- or algorithm-defined x-axis intervals and derives
per-event statistics from a required parent Radon velocity analysis for the same
``(channel, roi_id)`` selection. The parent analysis is accessed through the
backend ``get_plot_data()`` API so event statistics do not depend on
Radon-specific table column names.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import groupby, pairwise
from typing import Any, ClassVar

import pandas as pd
from pydantic import BaseModel, ConfigDict

from acqstore.acq_image.analysis.data_provider import AnalysisDataProvider
from acqstore.acq_image.analysis.model import (
    RUN_SUMMARY_METADATA_KEYS,
    AnalysisPlotData,
    AnalysisResult,
    AnalysisRunContext,
    AnalysisTableColumn,
    BaseAnalysis,
    detection_field,
)
from acqstore.acq_image.analysis.registry import register_analysis_class


RADON_VELOCITY_ANALYSIS_NAME = "radon_velocity"
EVENT_SUMMARY_VERSION = 3
LEGACY_EVENT_SUMMARY_VERSIONS = frozenset({2, 3})
DEFAULT_PRE_POST_WIN_SEC = 1.0
STAT_KEYS = ("n", "mean", "min", "max", "std", "se", "cv")


class EventType(StrEnum):
    """Supported acquisition-image event categories."""

    USER = "user"
    RISE = "rise"
    FALL = "fall"
    TRANSIENT = "transient"
    NAN_GAP = "nan_gap"  # abb 20261109 in converting v1 kymflow


@dataclass(frozen=True, slots=True)
class EventStats:
    """Summary statistics for one event-analysis x window.

    Args:
        n: Number of finite samples included in the window.
        mean: Arithmetic mean, or None when ``n == 0``.
        min: Minimum sample value, or None when ``n == 0``.
        max: Maximum sample value, or None when ``n == 0``.
        std: Sample standard deviation, or 0.0 for one sample, or None when
            ``n == 0``.
        se: Standard error of the mean, or None when ``n == 0``.
        cv: Coefficient of variation ``std / abs(mean)``, or None when
            unavailable.
    """

    n: int = 0
    mean: float | None = None
    min: float | None = None
    max: float | None = None
    std: float | None = None
    se: float | None = None
    cv: float | None = None

    def to_json_dict(self) -> dict[str, object]:
        """Return a strict-JSON-compatible dictionary.

        Returns:
            Mapping with stable statistic keys. Missing numeric values are
            encoded as None so sidecar JSON uses standard ``null`` values.
        """
        return {
            "n": int(self.n),
            "mean": self.mean,
            "min": self.min,
            "max": self.max,
            "std": self.std,
            "se": self.se,
            "cv": self.cv,
        }

    @classmethod
    def from_json_dict(cls, record: dict[str, Any]) -> EventStats:
        """Create stats from a JSON mapping.

        Args:
            record: JSON stats dictionary containing all statistic keys.

        Returns:
            Parsed stats.

        Raises:
            KeyError: If required statistic keys are missing.
        """
        missing = [key for key in STAT_KEYS if key not in record]
        if missing:
            raise KeyError(f"event stats missing keys: {missing}")
        return cls(
            n=int(record["n"]),
            mean=_optional_float(record["mean"]),
            min=_optional_float(record["min"]),
            max=_optional_float(record["max"]),
            std=_optional_float(record["std"]),
            se=_optional_float(record["se"]),
            cv=_optional_float(record["cv"]),
        )


@dataclass(frozen=True, slots=True)
class AcqImageEvent:
    """One x-axis interval event for an acquisition image analysis selection.

    Args:
        id: Stable integer event identifier within one event store.
        x0: First x-coordinate in analysis plot coordinates.
        x1: Second x-coordinate in analysis plot coordinates.
        event_type: Semantic event category.
        event_stats: Statistics from the event window ``[x_min, x_max]``.
        pre_win_stats: Statistics from the pre-event window
            ``[x0 - pre_post_win_sec, x0)``.
        post_win_stats: Statistics from the post-event window
            ``(x1, x1 + pre_post_win_sec]``.
    """

    id: int
    x0: float
    x1: float
    event_type: EventType = EventType.USER
    event_stats: EventStats = field(default_factory=EventStats)
    pre_win_stats: EventStats = field(default_factory=EventStats)
    post_win_stats: EventStats = field(default_factory=EventStats)

    def __post_init__(self) -> None:
        """Validate event fields.

        Raises:
            ValueError: If ``id`` is not positive or x coordinates are equal.
        """
        if int(self.id) < 1:
            raise ValueError(f"event id must be >= 1, got {self.id!r}")
        if float(self.x0) == float(self.x1):
            raise ValueError("event x0 and x1 must differ")

    @property
    def x_min(self) -> float:
        """Return the smaller x coordinate."""
        return min(float(self.x0), float(self.x1))

    @property
    def x_max(self) -> float:
        """Return the larger x coordinate."""
        return max(float(self.x0), float(self.x1))

    @property
    def duration(self) -> float:
        """Return the interval duration in x-axis units."""
        return abs(float(self.x1) - float(self.x0))

    def with_stats(self, plot_data: AnalysisPlotData, pre_post_win_sec: float) -> AcqImageEvent:
        """Return this event with stats recalculated from parent plot data.

        Args:
            plot_data: Parent analysis x/y data.
            pre_post_win_sec: Pre/post window width in seconds.

        Returns:
            New immutable event with recalculated stats.
        """
        return AcqImageEvent(
            id=self.id,
            x0=self.x0,
            x1=self.x1,
            event_type=self.event_type,
            event_stats=calculate_window_stats(plot_data, self.x_min, self.x_max, True, True),
            pre_win_stats=calculate_window_stats(
                plot_data,
                float(self.x0) - float(pre_post_win_sec),
                float(self.x0),
                True,
                False,
            ),
            post_win_stats=calculate_window_stats(
                plot_data,
                float(self.x1),
                float(self.x1) + float(pre_post_win_sec),
                False,
                True,
            ),
        )

    def to_json_dict(self) -> dict[str, object]:
        """Return a JSON-serializable event record.

        Returns:
            Dictionary containing event identity, interval coordinates,
            duration, and derived statistics.
        """
        return {
            "id": int(self.id),
            "x0": float(self.x0),
            "x1": float(self.x1),
            "event_type": self.event_type.value,
            "duration": self.duration,
            "event_stats": self.event_stats.to_json_dict(),
            "pre_win_stats": self.pre_win_stats.to_json_dict(),
            "post_win_stats": self.post_win_stats.to_json_dict(),
        }

    @classmethod
    def from_json_dict(cls, record: dict[str, Any]) -> AcqImageEvent:
        """Create an event from a JSON-like mapping.

        Args:
            record: Event record from analysis summary JSON.

        Returns:
            Parsed event.

        Raises:
            KeyError: If required fields are missing.
            ValueError: If values are invalid.
        """
        return cls(
            id=int(record["id"]),
            x0=float(record["x0"]),
            x1=float(record["x1"]),
            event_type=EventType(str(record["event_type"])),
            event_stats=EventStats.from_json_dict(dict(record["event_stats"])),
            pre_win_stats=EventStats.from_json_dict(dict(record["pre_win_stats"])),
            post_win_stats=EventStats.from_json_dict(dict(record["post_win_stats"])),
        )


class AcqImageEventStore:
    """Backend store for ``AcqImageEvent`` records.

    This class intentionally has no GUI concepts such as selection, visibility,
    or style. The next id is derived from current contents rather than persisted
    as separate state.
    """

    def __init__(self, events: list[AcqImageEvent] | None = None) -> None:
        """Initialize the store.

        Args:
            events: Optional initial events.
        """
        self._events: dict[int, AcqImageEvent] = {}
        if events:
            self.add_events(events)

    def __len__(self) -> int:
        """Return the number of stored events."""
        return len(self._events)

    def _next_id(self) -> int:
        """Return the next integer id.

        Returns:
            One greater than the current max id, or 1 for an empty store.
        """
        if not self._events:
            return 1
        return max(self._events) + 1

    def add_event(
        self,
        x0: float,
        x1: float,
        *,
        plot_data: AnalysisPlotData,
        pre_post_win_sec: float,
        event_type: EventType = EventType.USER,
        event_id: int | None = None,
    ) -> AcqImageEvent:
        """Add one x-interval event.

        Args:
            x0: First x-coordinate.
            x1: Second x-coordinate.
            plot_data: Parent analysis x/y data used for stats.
            pre_post_win_sec: Pre/post window width in seconds.
            event_type: Event category.
            event_id: Optional caller-supplied id. When omitted, the store uses
                the next integer id.

        Returns:
            Created event.

        Raises:
            ValueError: If the id already exists or coordinates are invalid.
        """
        new_id = self._next_id() if event_id is None else int(event_id)
        if new_id in self._events:
            raise ValueError(f"event id already exists: {new_id}")
        event = AcqImageEvent(id=new_id, x0=float(x0), x1=float(x1), event_type=event_type)
        event = event.with_stats(plot_data, pre_post_win_sec)
        self._events[event.id] = event
        return event

    def add_events(self, events: list[AcqImageEvent]) -> list[AcqImageEvent]:
        """Add multiple already-calculated events.

        Args:
            events: Events to add. Ids must be unique.

        Returns:
            Added events in input order.
        """
        added: list[AcqImageEvent] = []
        for event in events:
            if event.id in self._events:
                raise ValueError(f"event id already exists: {event.id}")
            self._events[int(event.id)] = event
            added.append(event)
        return added

    def delete_event(self, event_id: int) -> None:
        """Delete one event by id.

        Args:
            event_id: Event id to delete.

        Raises:
            KeyError: If the id is not present.
        """
        try:
            del self._events[int(event_id)]
        except KeyError:
            raise KeyError(f"event id not found: {event_id}") from None

    def update_event(
        self,
        event_id: int,
        *,
        plot_data: AnalysisPlotData,
        pre_post_win_sec: float,
        x0: float | None = None,
        x1: float | None = None,
        event_type: EventType | None = None,
    ) -> AcqImageEvent:
        """Update one event and recalculate its stats.

        Args:
            event_id: Event id to update.
            plot_data: Parent analysis x/y data used for stats.
            pre_post_win_sec: Pre/post window width in seconds.
            x0: Replacement first coordinate, or None to keep current.
            x1: Replacement second coordinate, or None to keep current.
            event_type: Replacement category, or None to keep current.

        Returns:
            Updated event.

        Raises:
            KeyError: If the id is not present.
        """
        eid = int(event_id)
        event = self.get_required(eid)
        updated = AcqImageEvent(
            id=event.id,
            x0=event.x0 if x0 is None else float(x0),
            x1=event.x1 if x1 is None else float(x1),
            event_type=event.event_type if event_type is None else event_type,
        ).with_stats(plot_data, pre_post_win_sec)
        self._events[eid] = updated
        return updated

    def reanalyze_events(self, plot_data: AnalysisPlotData, pre_post_win_sec: float) -> list[AcqImageEvent]:
        """Recalculate stats for all events without changing x coordinates.

        Args:
            plot_data: Parent analysis x/y data used for stats.
            pre_post_win_sec: Pre/post window width in seconds.

        Returns:
            Updated events sorted by id.
        """
        updated = [event.with_stats(plot_data, pre_post_win_sec) for event in self.get_events()]
        self._events = {event.id: event for event in updated}
        return updated

    def get_events(self) -> list[AcqImageEvent]:
        """Return events sorted by id.

        Returns:
            List of events.
        """
        return [self._events[key] for key in sorted(self._events)]

    def get_required(self, event_id: int) -> AcqImageEvent:
        """Return one event or raise.

        Args:
            event_id: Event id.

        Returns:
            Matching event.

        Raises:
            KeyError: If the id is not present.
        """
        eid = int(event_id)
        try:
            return self._events[eid]
        except KeyError:
            raise KeyError(f"event id not found: {event_id}") from None

    def to_summary_dict(self) -> dict[str, object]:
        """Return scalar summary fields derived from the current event store.

        Event rows are persisted in ``AnalysisResult.table`` / CSV, not in this
        summary dictionary.

        Returns:
            Summary dictionary with version and scalar event aggregates.
        """
        events = self.get_events()
        type_counts = {event_type.value: 0 for event_type in EventType}
        durations: list[float] = []
        for event in events:
            type_counts[event.event_type.value] += 1
            durations.append(float(event.duration))
        return {
            "version": EVENT_SUMMARY_VERSION,
            "parent_analysis_name": RADON_VELOCITY_ANALYSIS_NAME,
            "num_events": len(events),
            "user_events": type_counts[EventType.USER.value],
            "rise_events": type_counts[EventType.RISE.value],
            "fall_events": type_counts[EventType.FALL.value],
            "transient_events": type_counts[EventType.TRANSIENT.value],
            "nan_gap_events": type_counts[EventType.NAN_GAP.value],
            "mean_duration": (sum(durations) / len(durations)) if durations else None,
        }

    @classmethod
    def from_legacy_summary_events(cls, summary: dict[str, Any]) -> AcqImageEventStore:
        """Create a store from legacy nested ``summary['events']`` records.

        Args:
            summary: Legacy analysis summary that may contain nested event
                records.

        Returns:
            Hydrated event store. Empty when no legacy event list is present.

        Raises:
            ValueError: If the summary version is unsupported.
            TypeError: If ``events`` is present but not a list.
        """
        version = int(summary["version"])
        if version not in LEGACY_EVENT_SUMMARY_VERSIONS:
            raise ValueError(f"Unsupported event summary version: {version}")
        records = summary.get("events")
        if records is None:
            return cls()
        if not isinstance(records, list):
            raise TypeError("summary['events'] must be a list when present")
        events = [AcqImageEvent.from_json_dict(dict(record)) for record in records]
        return cls(events)


class EventDetectionParams(BaseModel):
    """Detection parameters for event analysis."""

    model_config = ConfigDict(extra="forbid")

    pre_post_win_sec: float = detection_field(
        DEFAULT_PRE_POST_WIN_SEC,
        description="Window width used before and after each event for derived statistics.",
        display_name="Pre/post window",
        unit="s",
    )


@register_analysis_class
class EventAnalysis(BaseAnalysis):
    """Event interval analysis dependent on Radon velocity plot data."""

    analysis_name = "event"
    analysis_version = EVENT_SUMMARY_VERSION
    summary_column_schema: ClassVar[tuple[AnalysisTableColumn, ...]] = (
        AnalysisTableColumn(name="analysis_date", category="Event", visible=False),
        AnalysisTableColumn(name="analysis_time", category="Event", visible=False),
        AnalysisTableColumn(name="analysis_version", category="Event", visible=False),
        AnalysisTableColumn(name="version", category="Event", visible=False),
        AnalysisTableColumn(name="parent_analysis_name", category="Event", visible=False),
        AnalysisTableColumn(
            name="num_events",
            axis_label="Number of events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="user_events",
            axis_label="Number of user events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="rise_events",
            axis_label="Number of rise events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="fall_events",
            axis_label="Number of fall events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="transient_events",
            axis_label="Number of transient events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="nan_gap_events",
            axis_label="Number of NaN-gap events",
            category="Event",
            visible=True,
        ),
        AnalysisTableColumn(
            name="mean_duration",
            axis_label="Mean duration (s)",
            unit="s",
            category="Event",
            visible=True,
        ),
    )
    exclusive_group = None
    depends_on = (RADON_VELOCITY_ANALYSIS_NAME,)
    detection_params_model: ClassVar[type[BaseModel]] = EventDetectionParams
    table_column_schema: ClassVar[tuple[AnalysisTableColumn, ...]] = (
        AnalysisTableColumn(
            name="event_id",
            description="Stable event identifier within one analysis.",
            axis_label="Event ID",
            category="identity",
            visible=True,
        ),
        AnalysisTableColumn(
            name="event_type",
            description="Event category.",
            axis_label="Event type",
            category="identity",
            visible=True,
        ),
        AnalysisTableColumn(
            name="x0",
            description="Event interval start.",
            unit="s",
            axis_label="Time (s)",
            category="identity",
            visible=True,
        ),
        AnalysisTableColumn(
            name="x1",
            description="Event interval end.",
            unit="s",
            axis_label="Time (s)",
            category="identity",
            visible=True,
        ),
        AnalysisTableColumn(
            name="duration",
            description="Absolute interval duration.",
            unit="s",
            axis_label="Duration (s)",
            category="identity",
            visible=True,
        ),
    ) + tuple(
        AnalysisTableColumn(
            name=f"{prefix}_{key}",
            axis_label=f"{prefix.capitalize()} {key}",
            category=category,
            visible=True,
        )
        for prefix, category in (
            ("event", "event_stats"),
            ("pre", "pre_stats"),
            ("post", "post_stats"),
        )
        for key in STAT_KEYS
    )

    def __init__(
        self,
        *,
        channel: int,
        roi_id: int,
        detection_params: dict[str, object] | None = None,
    ) -> None:
        """Create an event analysis.

        Args:
            channel: Channel index.
            roi_id: ROI identifier.
            detection_params: Optional detection parameters.
        """
        super().__init__(channel=channel, roi_id=roi_id, detection_params=detection_params)
        self.events = AcqImageEventStore()
        self._sync_result_outputs()

    @property
    def pre_post_win_sec(self) -> float:
        """Return the configured pre/post stats window in seconds."""
        value = float(self.detection_params["pre_post_win_sec"])
        if value < 0:
            raise ValueError("pre_post_win_sec must be >= 0")
        return value

    def set_detection_params(self, detection_params: dict[str, object]) -> None:
        """Replace detection parameters and mark this analysis dirty.

        Args:
            detection_params: New detection parameter mapping.
        """
        params = self.get_default_detection_params()
        self.validate_detection_params(detection_params)
        params.update(detection_params)
        self.detection_params = params
        _ = self.pre_post_win_sec
        self.set_dirty()

    def run(
        self,
        data_provider: AnalysisDataProvider,
        *,
        context: AnalysisRunContext | None = None,
        dependencies: dict[str, BaseAnalysis] | None = None,
    ) -> AnalysisResult:
        """Recalculate event stats from the required parent analysis.

        Args:
            data_provider: Unused analysis data provider.
            context: Optional run context.
            dependencies: Dependency mapping containing ``radon_velocity``.

        Returns:
            Current analysis result with recalculated event statistics.

        Raises:
            ValueError: If dependency data is missing or has no plot data.
        """
        _ = data_provider
        if context is not None:
            context.report_progress(0.0, "Preparing event analysis")
            context.raise_if_cancelled()
        plot_data = self._required_parent_plot_data(dependencies)
        self.events.reanalyze_events(plot_data, self.pre_post_win_sec)
        self._sync_result_outputs()
        self.result.summary = self.finalize_summary(self.result.summary)
        self.set_dirty()
        if context is not None:
            context.report_progress(1.0, "Event analysis complete")
        return self.result

    def detect_events(
        self,
        plot_data: AnalysisPlotData,
        *,
        min_change_mm_s: float,
        min_nan_samples: int = 2,
    ) -> list[AcqImageEvent]:
        """Preview velocity events without modifying stored events or results.

        Consecutive changes in absolute speed in the same direction form one
        rise or fall. Plateaus and missing values break a trend. Turning points
        belong to both adjacent trends. Gap endpoints are the first and last
        missing samples. Statistics use the original signed velocity.

        Args:
            plot_data: Radon velocity in mm/s against time in seconds.
            min_change_mm_s: Positive minimum total speed change per trend.
            min_nan_samples: Minimum consecutive NaNs, at least two to span time.

        Returns:
            Chronological candidates with statistics and provisional IDs.
            Pass selected candidates to add_events before other store edits.

        Raises:
            ValueError: For invalid thresholds, nonfinite
                or nonincreasing times, or infinite velocities.
        """
        if isinstance(min_change_mm_s, bool) or not math.isfinite(min_change_mm_s) or min_change_mm_s <= 0:
            raise ValueError("min_change_mm_s must be finite and positive")
        if type(min_nan_samples) is not int or min_nan_samples < 2:
            raise ValueError("min_nan_samples must be an integer >= 2")
        times, velocity = plot_data.x, plot_data.y
        if any(not math.isfinite(t) or (i and t <= times[i - 1]) for i, t in enumerate(times)):
            raise ValueError("Radon times must be finite and strictly increasing")
        if any(math.isinf(v) for v in velocity):
            raise ValueError("Radon velocity must be finite or NaN")

        candidates: list[AcqImageEvent] = []
        next_id = max((event.id for event in self.get_events()), default=0) + 1
        window = self.pre_post_win_sec
        # Group adjacent sample pairs so a reversal shares its turning sample.
        kinds = (_edge_type(a, b) for a, b in pairwise(velocity))
        stop = 0
        for kind, edges in groupby(kinds):
            start = stop
            stop += sum(1 for _ in edges)
            if kind is None:
                continue
            if kind == EventType.NAN_GAP:
                if stop - start + 1 < min_nan_samples:
                    continue
            elif abs(abs(velocity[stop]) - abs(velocity[start])) < min_change_mm_s:
                continue
            event = AcqImageEvent(next_id, times[start], times[stop], kind)
            # Limit the three statistics scans to this event and its windows.
            left = bisect_left(times, event.x0 - window)
            right = bisect_right(times, event.x1 + window)
            local = replace(plot_data, x=times[left:right], y=velocity[left:right])
            candidates.append(event.with_stats(local, window))
            next_id += 1
        return candidates

    def add_event(
        self,
        x0: float,
        x1: float,
        *,
        plot_data: AnalysisPlotData,
        event_type: EventType = EventType.USER,
        event_id: int | None = None,
    ) -> AcqImageEvent:
        """Add one event and mark analysis dirty.

        Args:
            x0: First x-coordinate.
            x1: Second x-coordinate.
            plot_data: Parent plot data used to calculate stats.
            event_type: Event category.
            event_id: Optional caller-supplied id.

        Returns:
            Created event.
        """
        event = self.events.add_event(
            x0,
            x1,
            plot_data=plot_data,
            pre_post_win_sec=self.pre_post_win_sec,
            event_type=event_type,
            event_id=event_id,
        )
        self._sync_result_outputs()
        self.set_dirty()
        return event

    def add_events(self, events: list[AcqImageEvent]) -> list[AcqImageEvent]:
        """Add multiple already-calculated events and mark analysis dirty.

        Args:
            events: Events to add.

        Returns:
            Added events.
        """
        added = self.events.add_events(events)
        self._sync_result_outputs()
        self.set_dirty()
        return added

    def delete_event(self, event_id: int) -> None:
        """Delete one event and mark analysis dirty.

        Args:
            event_id: Event id to delete.
        """
        self.events.delete_event(event_id)
        self._sync_result_outputs()
        self.set_dirty()

    def update_event(
        self,
        event_id: int,
        *,
        plot_data: AnalysisPlotData,
        x0: float | None = None,
        x1: float | None = None,
        event_type: EventType | None = None,
    ) -> AcqImageEvent:
        """Update one event and mark analysis dirty.

        Args:
            event_id: Event id.
            plot_data: Parent plot data used to calculate stats.
            x0: Optional replacement x0.
            x1: Optional replacement x1.
            event_type: Optional replacement category.

        Returns:
            Updated event.
        """
        event = self.events.update_event(
            event_id,
            plot_data=plot_data,
            pre_post_win_sec=self.pre_post_win_sec,
            x0=x0,
            x1=x1,
            event_type=event_type,
        )
        self._sync_result_outputs()
        self.set_dirty()
        return event

    def get_events(self) -> list[AcqImageEvent]:
        """Return current events.

        Returns:
            List of events sorted by id.
        """
        return self.events.get_events()

    def get_summary_values(self) -> dict[str, object]:
        """Return flat event summary values for analysis pools.

        Returns:
            Mapping with exactly the keys declared in :attr:`summary_columns`.
            Counts and durations come from the in-memory event store.
        """
        summary = self.result.summary
        events = self.get_events()
        type_counts = {event_type.value: 0 for event_type in EventType}
        durations: list[float] = []
        for event in events:
            type_counts[event.event_type.value] += 1
            durations.append(float(event.duration))

        values: dict[str, object] = {
            "analysis_date": summary.get("analysis_date", pd.NA),
            "analysis_time": summary.get("analysis_time", pd.NA),
            "analysis_version": summary.get("analysis_version", pd.NA),
            "version": summary.get("version", pd.NA),
            "parent_analysis_name": summary.get("parent_analysis_name", pd.NA),
            "num_events": len(events),
            "user_events": type_counts[EventType.USER.value],
            "rise_events": type_counts[EventType.RISE.value],
            "fall_events": type_counts[EventType.FALL.value],
            "nan_gap_events": type_counts[EventType.NAN_GAP.value],
            "transient_events": type_counts[EventType.TRANSIENT.value],
            "mean_duration": (sum(durations) / len(durations)) if durations else pd.NA,
        }
        return {key: values.get(key, pd.NA) for key in self.get_summary_columns()}

    @classmethod
    def get_pool_summary_columns(cls) -> tuple[str, ...]:
        """Return scalar summary columns for event pool tables.

        Returns:
            Tuple of scalar summary column names in stable order.
        """
        return cls.get_summary_columns()

    def get_pool_summary_values(self) -> dict[str, object]:
        """Return scalar summary values for event pool tables.

        Returns:
            Mapping whose keys match :meth:`get_pool_summary_columns`.
        """
        return self.get_summary_values()

    @classmethod
    def get_pool_event_columns(cls) -> tuple[str, ...]:
        """Return scalar per-event columns for result tables and pools.

        Returns:
            Tuple of flattened event column names in stable table order.
        """
        return cls.get_table_column_names()

    def get_pool_event_rows(self) -> tuple[dict[str, object], ...]:
        """Return flattened scalar rows for stored events.

        Returns:
            Tuple of dictionaries, one per event. Empty when the analysis has
            no events. Each dictionary has exactly the keys returned by
            :meth:`get_pool_event_columns`.
        """
        return tuple(self._pool_event_row(event) for event in self.get_events())

    @classmethod
    def _pool_event_row(cls, event: AcqImageEvent) -> dict[str, object]:
        """Return one flattened pool row for an event.

        Args:
            event: Source event record.

        Returns:
            Mapping with exactly :meth:`get_pool_event_columns` keys.
        """
        row: dict[str, object] = {
            "event_id": int(event.id),
            "event_type": str(event.event_type.value),
            "x0": float(event.x0),
            "x1": float(event.x1),
            "duration": float(event.duration),
        }
        row.update(_pool_stats_values("event", event.event_stats))
        row.update(_pool_stats_values("pre", event.pre_win_stats))
        row.update(_pool_stats_values("post", event.post_win_stats))
        return {column: row.get(column, pd.NA) for column in cls.get_pool_event_columns()}

    def load_json_dict(self, record: dict[str, Any]) -> None:
        """Load event analysis state from a JSON analysis record.

        Legacy records may include nested ``summary['events']``. Those rows are
        imported once into ``result.table`` and the in-memory store. Nested
        events are never written back.

        Args:
            record: Analysis sidecar record.

        Raises:
            ValueError: If the summary version is unsupported.
        """
        detection_params = dict(record["detection_params"])
        self.set_detection_params(detection_params)
        summary = dict(record["summary"])
        version = int(summary["version"])
        if version not in LEGACY_EVENT_SUMMARY_VERSIONS:
            raise ValueError(f"Unsupported event summary version: {version}")

        legacy_events = summary.pop("events", None)
        self.result.summary = summary
        if isinstance(legacy_events, list) and legacy_events:
            self.events = AcqImageEventStore.from_legacy_summary_events(
                {"version": version, "events": legacy_events}
            )
            self._sync_result_outputs()
        elif self.result.table is not None and not self.result.table.empty:
            self.hydrate_events_from_table()
            self._sync_result_outputs()
        else:
            self.events = AcqImageEventStore()
            self._sync_result_outputs()
        self.set_clean()

    def table_with_bookkeeping(self) -> pd.DataFrame | None:
        """Return event table with channel/ROI columns, rematerialized from store.

        Returns:
            DataFrame including bookkeeping columns. Always rematerializes from
            the in-memory event store so CSV save stays aligned after unload.
        """
        self._sync_result_outputs()
        return super().table_with_bookkeeping()

    def after_result_table_loaded(self) -> None:
        """Rebuild the in-memory event store from the loaded result table."""
        self.hydrate_events_from_table()
        self._sync_result_outputs()

    def hydrate_events_from_table(self) -> None:
        """Replace the in-memory event store from ``result.table`` rows.

        Returns:
            None.

        Raises:
            ValueError: If the table is missing required event columns.
        """
        table = self.result.table
        if table is None or table.empty:
            self.events = AcqImageEventStore()
            return
        missing = [name for name in self.get_pool_event_columns() if name not in table.columns]
        if missing:
            raise ValueError(f"Event table missing required columns: {missing}")
        events = [
            self._event_from_table_row(row)
            for row in table.to_dict(orient="records")
        ]
        self.events = AcqImageEventStore(events)

    def _sync_result_outputs(self) -> None:
        """Synchronize scalar summary and result table from the event store."""
        previous = dict(self.result.summary)
        summary = dict(self.events.to_summary_dict())
        for key in RUN_SUMMARY_METADATA_KEYS:
            if key in previous:
                summary[key] = previous[key]
        self.result.summary = summary
        self.result.table = self._events_dataframe(self.get_events())

    @classmethod
    def _events_dataframe(cls, events: list[AcqImageEvent]) -> pd.DataFrame:
        """Return a result table DataFrame for the given events.

        Args:
            events: Events to serialize as table rows.

        Returns:
            DataFrame with :meth:`get_pool_event_columns` columns.
        """
        columns = list(cls.get_pool_event_columns())
        if not events:
            return pd.DataFrame(columns=columns)
        rows = [cls._pool_event_row(event) for event in events]
        return pd.DataFrame(rows, columns=columns)

    @classmethod
    def _event_from_table_row(cls, row: dict[str, Any]) -> AcqImageEvent:
        """Build one event from a flattened table row.

        Args:
            row: Mapping with :meth:`get_pool_event_columns` keys.

        Returns:
            Reconstructed event.
        """
        return AcqImageEvent(
            id=int(row["event_id"]),
            x0=float(row["x0"]),
            x1=float(row["x1"]),
            event_type=EventType(str(row["event_type"])),
            event_stats=_stats_from_prefix(row, "event"),
            pre_win_stats=_stats_from_prefix(row, "pre"),
            post_win_stats=_stats_from_prefix(row, "post"),
        )

    @staticmethod
    def _required_parent_plot_data(dependencies: dict[str, BaseAnalysis] | None) -> AnalysisPlotData:
        """Return required parent plot data or raise.

        Args:
            dependencies: Analysis dependencies keyed by analysis name.

        Returns:
            Parent analysis plot data.

        Raises:
            ValueError: If the required dependency or its plot data is missing.
        """
        if dependencies is None or RADON_VELOCITY_ANALYSIS_NAME not in dependencies:
            raise ValueError("Event analysis requires radon_velocity dependency")
        parent = dependencies[RADON_VELOCITY_ANALYSIS_NAME]
        plot_data = parent.get_plot_data()
        if plot_data is None:
            raise ValueError("Event analysis requires radon_velocity plot data")
        return plot_data


def _edge_type(first: float, second: float) -> EventType | None:
    """Classify the interval between two consecutive Radon estimates."""
    if math.isnan(first) and math.isnan(second):
        return EventType.NAN_GAP
    if abs(second) > abs(first):
        return EventType.RISE
    if abs(second) < abs(first):
        return EventType.FALL
    return None


def calculate_window_stats(
    plot_data: AnalysisPlotData,
    x0: float,
    x1: float,
    include_left: bool,
    include_right: bool,
) -> EventStats:
    """Calculate stats for finite y samples inside an x window.

    Args:
        plot_data: Parent analysis x/y data.
        x0: Left window boundary.
        x1: Right window boundary.
        include_left: Whether the left boundary is inclusive.
        include_right: Whether the right boundary is inclusive.

    Returns:
        Event statistics. Empty windows return ``n=0`` and None values.
    """
        
    left = min(float(x0), float(x1))
    right = max(float(x0), float(x1))
    values: list[float] = []
    for x_value, y_value in zip(plot_data.x, plot_data.y, strict=True):
        x = float(x_value)
        y = float(y_value)
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        left_ok = x >= left if include_left else x > left
        right_ok = x <= right if include_right else x < right
        if left_ok and right_ok:
            values.append(y)
    return _stats_from_values(values)


def _stats_from_values(values: list[float]) -> EventStats:
    """Return event stats for a list of finite values.

    Args:
        values: Finite samples.

    Returns:
        Derived event statistics.
    """
    n = len(values)
    if n == 0:
        return EventStats()
    mean = sum(values) / n
    minimum = min(values)
    maximum = max(values)
    if n == 1:
        std = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in values) / (n - 1)
        std = math.sqrt(variance)
    se = std / math.sqrt(n)
    cv = None if mean == 0 else std / abs(mean)
    return EventStats(
        n=n,
        mean=float(mean),
        min=float(minimum),
        max=float(maximum),
        std=float(std),
        se=float(se),
        cv=None if cv is None else float(cv),
    )


def _optional_float(value: Any) -> float | None:
    """Return ``value`` as float, preserving None.

    Args:
        value: JSON value.

    Returns:
        Float value or None.
    """
    if value is None:
        return None
    return float(value)


def _pool_optional_float(value: object) -> object:
    """Return a scalar float or ``pandas.NA`` for pool table cells.

    Args:
        value: Optional numeric value.

    Returns:
        Float value when present, otherwise ``pandas.NA``.
    """
    if value is None:
        return pd.NA
    return float(value)


def _pool_stats_values(prefix: str, stats: EventStats) -> dict[str, object]:
    """Return flattened scalar pool cells for one event stats object.

    Args:
        prefix: Column-name prefix such as ``event``, ``pre``, or ``post``.
        stats: Source window statistics.

    Returns:
        Mapping from ``{prefix}_{stat}`` to scalar cell values.
    """
    raw = stats.to_json_dict()
    return {
        f"{prefix}_{key}": int(raw[key]) if key == "n" else _pool_optional_float(raw[key])
        for key in STAT_KEYS
    }


def _stats_from_prefix(row: dict[str, Any], prefix: str) -> EventStats:
    """Rebuild ``EventStats`` from flattened table columns.

    Args:
        row: Flattened event table row.
        prefix: Column-name prefix such as ``event``, ``pre``, or ``post``.

    Returns:
        Parsed window statistics.
    """
    values: dict[str, Any] = {}
    for key in STAT_KEYS:
        raw = row.get(f"{prefix}_{key}")
        if raw is None or pd.isna(raw):
            values[key] = None if key != "n" else 0
        elif key == "n":
            values[key] = int(raw)
        else:
            values[key] = float(raw)
    return EventStats.from_json_dict(values)
