"""Tests for analysis result-table column schemas."""

from acqstore.acq_image.analysis.diameter_analysis.diameter_analysis import DiameterAnalysis
from acqstore.acq_image.analysis.diameter_analysis.diameter_core import DIAMETER_TABLE_COLUMNS
from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.acq_image.analysis.sum_intensity_analysis.sum_intensity_analysis import (
    SumIntensityAnalysis,
)
from acqstore.acq_image.analysis.sum_intensity_analysis.sum_intensity_core import (
    SUM_INTENSITY_TABLE_COLUMNS,
)
from acqstore.acq_image.analysis.velocity_analysis.radon_core import RADON_VELOCITY_COLUMNS
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)


def test_radon_table_column_schema_matches_core_order() -> None:
    """Velocity table schema names must match the pure-core column tuple."""
    assert RadonVelocityAnalysis.get_table_column_names() == RADON_VELOCITY_COLUMNS


def test_diameter_table_column_schema_matches_core_order() -> None:
    """Diameter table schema names must match the pure-core column tuple."""
    assert DiameterAnalysis.get_table_column_names() == DIAMETER_TABLE_COLUMNS


def test_sum_intensity_table_column_schema_matches_core_order() -> None:
    """Sum-intensity table schema names must match the pure-core column tuple."""
    assert SumIntensityAnalysis.get_table_column_names() == SUM_INTENSITY_TABLE_COLUMNS


def test_table_column_schema_json_is_export_ready() -> None:
    """table_column_schema_json should emit JSON-serializable column dicts."""
    payload = RadonVelocityAnalysis.table_column_schema_json()
    assert payload[0]["name"] == "time_s"
    assert payload[0]["unit"] == "s"
    assert payload[0]["axis_label"] == "Time (s)"
    assert "description" in payload[0]
    assert payload[0]["visible"] is True
    assert payload[0]["category"] is None


def test_event_table_column_schema_matches_pool_columns() -> None:
    """Event table schema names must match the flattened event column roster."""
    assert EventAnalysis.get_table_column_names() == EventAnalysis.get_pool_event_columns()
    assert EventAnalysis.table_column_schema_json()[0]["name"] == "event_id"
