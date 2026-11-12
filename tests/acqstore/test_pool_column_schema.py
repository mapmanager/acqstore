"""Tests for collection pool column descriptor schemas."""

from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.analysis_pool.event_analysis_pool import EventAnalysisPool
from acqstore.analysis_pool.sum_intensity_analysis_pool import SumIntensityAnalysisPool
from acqstore.analysis_pool.velocity_analysis_pool import VelocityAnalysisPool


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
