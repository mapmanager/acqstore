"""Velocity-oriented analysis pool for AcqImageList collections."""

from __future__ import annotations

from acqstore.acq_image.analysis.event_analysis.event_analysis import EventAnalysis
from acqstore.acq_image.analysis.heart_rate_analysis.heart_rate_analysis import HeartRateAnalysis
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.analysis_pool.base_analysis_pool import AnalysisPool


class VelocityAnalysisPool(AnalysisPool):
    """Flat pool for velocity, heart-rate, and event summaries.

    The table has one row per loaded ``AcqImage``/channel/ROI selection that has
    a ``RadonVelocityAnalysis``; selections without velocity analysis (including
    diameter-analyzed ROIs, which are exclusive with velocity) have no row. Base
    acquisition columns are followed by analysis summary columns. Shared run
    metadata keys such as ``analysis_date`` are prefixed per spec
    (``velocity_analysis_date``, ``hr_analysis_date``). Metric keys that
    already include the spec prefix, such as ``velocity_mean``, are left
    unchanged. Missing dependent analyses (heart rate, events) leave their
    columns as ``pandas.NA``.
    """

    row_analysis_cls = RadonVelocityAnalysis
    analysis_specs = (
        ("velocity", RadonVelocityAnalysis),
        ("hr", HeartRateAnalysis),
        ("event", EventAnalysis),
    )
