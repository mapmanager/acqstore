"""Tests for collection pool column descriptor schemas."""

from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import (
    HeartRateAnalysis,
)
from acqstore.acq_image.metadata import EXPERIMENT_METADATA_SCHEMA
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
