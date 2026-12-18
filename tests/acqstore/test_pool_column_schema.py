"""Tests for collection pool column descriptor schemas."""

import numpy as np
import pandas as pd
import pytest

from acqstore.acq_image.analysis.event_analysis.event_analysis import (
    AcqImageEvent,
    EventAnalysis,
    EventType,
)
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import (
    HeartRateAnalysis,
)
from acqstore.acq_image.analysis.model import AnalysisPlotData, AnalysisTableColumn
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.acq_image.metadata import EXPERIMENT_METADATA_SCHEMA
from acqstore.analysis_pool.base_analysis_pool import require_pool_value_types
from acqstore.analysis_pool.event_analysis_pool import EventAnalysisPool
from acqstore.analysis_pool.sum_intensity_analysis_pool import SumIntensityAnalysisPool
from acqstore.analysis_pool.velocity_analysis_pool import VelocityAnalysisPool
from acqstore.schema import ValueType


def test_velocity_pool_column_schema_matches_names() -> None:
    """Velocity pool descriptors must follow pool_column_names order."""
    names = VelocityAnalysisPool.pool_column_names()
    schema = VelocityAnalysisPool.pool_column_schema()
    assert tuple(column.name for column in schema) == names
    payload = VelocityAnalysisPool.pool_column_schema_json()
    assert payload[0]["name"] == names[0]
    assert "visible" in payload[0]
    assert "category" in payload[0]


def test_event_pool_column_schema_reuses_event_table_block() -> None:
    """Event pool schema should end with EventAnalysis table columns."""
    names = EventAnalysisPool.pool_column_names()
    schema = EventAnalysisPool.pool_column_schema()
    assert tuple(column.name for column in schema) == names
    event_block = EventAnalysis.get_table_column_schema()
    assert schema[-len(event_block) :] == event_block


def test_sum_intensity_pool_column_schema_matches_names() -> None:
    """Sum-intensity pool descriptors must follow pool_column_names order."""
    names = SumIntensityAnalysisPool.pool_column_names()
    schema = SumIntensityAnalysisPool.pool_column_schema()
    assert tuple(column.name for column in schema) == names
    assert SumIntensityAnalysisPool.pool_column_schema_json()[0]["name"] == names[0]


def test_velocity_pool_uses_experiment_metadata_display_names() -> None:
    """Experiment-metadata pool columns reuse FieldSchema.display_name."""
    by_name = {column.name: column for column in VelocityAnalysisPool.pool_column_schema()}
    fields = {field.name: field for field in EXPERIMENT_METADATA_SCHEMA.fields}
    for name in (
        "condition",
        "treatment",
        "genotype",
        "age",
        "sex",
        "branch_order",
        "direction",
        "depth",
        "note",
    ):
        assert by_name[name].axis_label == fields[name].display_name
        assert by_name[name].visible is fields[name].visible
    assert by_name["note"].visible is True
    assert by_name["treatment"].axis_label == "Treatment"


def test_velocity_pool_base_join_and_id_visibility() -> None:
    """Join keys stay hidden; channel/roi stay visible with labels."""
    by_name = {column.name: column for column in VelocityAnalysisPool.pool_column_schema()}
    assert by_name["pool_row_id"].visible is False
    assert by_name["path"].visible is False
    assert by_name["step_y"].visible is False
    assert by_name["channel"].visible is True
    assert by_name["channel"].axis_label == "Channel"
    assert by_name["roi_id"].visible is True
    assert by_name["roi_id"].axis_label == "ROI"


def test_heart_rate_summary_column_schema_primary_visibility() -> None:
    """HR primary metrics are visible with axis labels; bookkeeping is hidden."""
    by_name = {column.name: column for column in HeartRateAnalysis.get_summary_column_schema()}
    assert HeartRateAnalysis.get_summary_columns() == tuple(by_name)
    for name in (
        "valid_frac",
        "lomb_bpm",
        "lomb_f_hz",
        "lomb_snr",
        "welch_bpm",
        "welch_f_hz",
        "welch_snr",
        "agreement_abs_delta_bpm",
        "agreement_agree_ok",
    ):
        assert by_name[name].visible is True
        assert by_name[name].axis_label
        assert by_name[name].category == "HR"
    assert by_name["segments_median_bpm"].visible is False
    assert by_name["analysis_date"].visible is False
    velocity = {column.name: column for column in VelocityAnalysisPool.pool_column_schema()}
    assert velocity["hr_lomb_bpm"].visible is True
    assert velocity["hr_lomb_bpm"].axis_label == "HR Lomb (bpm)"
    assert velocity["hr_lomb_bpm"].category == "HR"
    assert velocity["hr_agreement_agree_ok"].visible is True
    assert velocity["hr_agreement_agree_ok"].axis_label == "HR Lomb/Welch agree"
    assert velocity["hr_segments_median_bpm"].visible is False
    assert velocity["hr_analysis_date"].visible is False
    assert velocity["velocity_mean"].category == "Velocity"
    assert velocity["velocity_n_valid"].visible is True
    assert velocity["velocity_n_missing"].visible is True
    assert velocity["velocity_valid_frac"].visible is True
    assert velocity["event_num_events"].category == "Event"
    assert velocity["genotype"].category == "Metadata"


def test_event_pool_scientific_columns_visible_with_labels() -> None:
    """Event scientific summary/table columns are visible for NicePool."""
    by_name = {column.name: column for column in EventAnalysisPool.pool_column_schema()}
    assert by_name["user_events"].visible is True
    assert by_name["user_events"].axis_label == "Number of user events"
    assert by_name["user_events"].category == "Event"
    assert by_name["analysis_date"].visible is False
    assert by_name["event_mean"].visible is True
    assert by_name["pre_mean"].visible is True
    assert by_name["post_cv"].visible is True
    assert by_name["event_row_type"].axis_label == "Event row type"
    assert by_name["condition"].category == "Metadata"



class _KymographProvider:
    """Deterministic kymograph provider so velocity/HR/event analyses really run."""

    def get_roi_image(self, channel: int, roi_id: int) -> np.ndarray:
        _ = channel, roi_id
        image = np.zeros((96, 32), dtype=np.float32)
        y, x = np.indices(image.shape)
        image += np.sin((x + y) / 8.0) * 100.0 + 200.0
        image[:, 12:20] = 180.0
        return image

    def get_image_physical_units(self) -> tuple[float, float]:
        return (0.001, 0.2)


def _assert_value_matches(column: AnalysisTableColumn, value: object) -> None:
    """Assert one real, non-missing value is compatible with its declared type."""
    if value is None or value is pd.NA:
        return
    value_type = column.value_type
    if value_type in (ValueType.STR, ValueType.PATH, ValueType.ENUM):
        assert isinstance(value, str), (column.name, value)
    elif value_type is ValueType.BOOL:
        assert isinstance(value, bool), (column.name, value)
    elif value_type is ValueType.INT:
        assert isinstance(value, int) and not isinstance(value, bool), (column.name, value)
    elif value_type is ValueType.FLOAT:
        # Python ints are acceptable float values (e.g. an exact 0); bools are not.
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (column.name, value)
    else:  # pragma: no cover - guards against new ValueType members
        raise AssertionError(f"unhandled value_type {value_type!r} for {column.name}")


@pytest.mark.parametrize("pool_cls", [VelocityAnalysisPool, EventAnalysisPool])
def test_every_pool_column_declares_value_type(pool_cls: type) -> None:
    """Pool consumers rely on declared types, so none may be missing."""
    schema = pool_cls.pool_column_schema()
    assert all(column.value_type is not None for column in schema)
    assert all("value_type" in column for column in pool_cls.pool_column_schema_json())


def test_require_pool_value_types_names_missing_columns() -> None:
    """An undeclared pool column fails clearly instead of being guessed."""
    columns = (
        AnalysisTableColumn(name="ok", value_type=ValueType.INT),
        AnalysisTableColumn(name="untyped"),
    )
    with pytest.raises(ValueError, match="untyped"):
        require_pool_value_types("FakePool", columns)


def test_experiment_metadata_pool_columns_reuse_field_value_type() -> None:
    """Experiment-metadata pool columns take value_type from FieldSchema."""
    by_name = {column.name: column for column in VelocityAnalysisPool.pool_column_schema()}
    fields = {field.name: field for field in EXPERIMENT_METADATA_SCHEMA.fields}
    for name in ("condition", "age", "branch_order", "depth"):
        assert by_name[name].value_type is fields[name].value_type


def test_declared_summary_value_types_match_real_analysis_runs() -> None:
    """Values produced by real velocity, HR and event runs match declared types."""
    provider = _KymographProvider()
    velocity = RadonVelocityAnalysis(channel=0, roi_id=1, detection_params={"window_width": 16})
    velocity.set_execution_options(use_multiprocessing=False)
    velocity.run(provider)
    heart_rate = HeartRateAnalysis(channel=0, roi_id=1)
    heart_rate.run(provider, dependencies={"radon_velocity": velocity})
    event = EventAnalysis(channel=0, roi_id=1)
    event.run(provider, dependencies={"radon_velocity": velocity})

    for analysis in (velocity, heart_rate):
        values = analysis.get_summary_values()
        for column in type(analysis).get_summary_column_schema():
            _assert_value_matches(column, values[column.name])
    event_values = event.get_pool_summary_values()
    for column in EventAnalysis.get_summary_column_schema():
        _assert_value_matches(column, event_values[column.name])


def test_declared_event_row_value_types_match_real_event_rows() -> None:
    """Flattened per-event rows match the declared event table value types."""
    plot_data = AnalysisPlotData(
        x=(0.0, 0.5, 1.0, 1.5, 2.0),
        y=(1.0, 2.0, 3.0, 2.0, 1.0),
        x_label="Time (s)",
        y_label="Velocity",
    )
    event = EventAnalysis(channel=0, roi_id=1)
    event.add_event(0.0, 0.5, plot_data=plot_data, event_type=EventType.USER)
    event.add_events([AcqImageEvent(2, 0.5, 2.0, EventType.RISE).with_stats(plot_data, 1.0)])

    rows = event.get_pool_event_rows()
    assert len(rows) == 2
    by_name = {column.name: column for column in EventAnalysis.get_table_column_schema()}
    for row in rows:
        for name, value in row.items():
            _assert_value_matches(by_name[name], value)
