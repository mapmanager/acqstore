"""Diameter analysis for line-scan kymograph ROIs.

This module provides the public ``BaseAnalysis`` wrapper around the diameter
core algorithm. It runs on full-resolution ROI data, measures vessel width over
time, exposes result tables and display-ready plot data, and returns ROI-local
edge traces for overlay on raster viewers.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from acqstore.acq_image.analysis.data_provider import AnalysisDataProvider
from acqstore.acq_image.analysis.diameter_analysis.diameter_core import (
    DIAMETER_TABLE_COLUMNS,
    DiameterCancelled,
    run_diameter,
)
from acqstore.acq_image.analysis.model import (
    AnalysisCancelled,
    AnalysisOverlayTraceData,
    AnalysisPlotData,
    AnalysisResult,
    AnalysisRunContext,
    AnalysisTableColumn,
    BaseAnalysis,
    detection_field,
)
from acqstore.acq_image.analysis.registry import register_analysis_class

_SHARED: tuple[str, ...] = ("threshold_width", "gradient_edges")


class DiameterDetectionParams(BaseModel):
    """Detection parameters for diameter analysis."""

    model_config = ConfigDict(extra="forbid")

    window_rows_odd: int = detection_field(
        5,
        description="Odd number of time rows aggregated into each spatial profile.",
        display_name="Window Rows (Odd)",
        methods=_SHARED,
    )
    stride: int = detection_field(
        1,
        description="Center-row increment between successive measurements.",
        display_name="Stride",
        methods=_SHARED,
    )
    binning_method: Literal["mean", "median"] = detection_field(
        "mean",
        description="Window reducer across rows before edge detection.",
        display_name="Binning Method",
        methods=_SHARED,
    )
    polarity: Literal["bright_on_dark", "dark_on_bright"] = detection_field(
        "bright_on_dark",
        description="Intensity polarity; dark_on_bright inverts the profile.",
        display_name="Polarity",
        methods=_SHARED,
    )
    diameter_method: Literal["threshold_width", "gradient_edges"] = detection_field(
        "threshold_width",
        description="Core detector implementation.",
        display_name="Detection Method",
    )
    post_filter_kernel_size: int = detection_field(
        3,
        description=(
            "Odd median kernel applied to diameter after detection. "
            "Post-detection smoothing; re-run analysis to apply changes."
        ),
        display_name="Post-Filter Kernel Size",
    )
    threshold_mode: Literal["half_max", "absolute"] = detection_field(
        "half_max",
        description="Threshold rule for threshold_width.",
        display_name="Threshold Mode",
        methods=("threshold_width",),
    )
    threshold_value: float = detection_field(
        0.0,
        description="Absolute threshold when threshold_mode='absolute'.",
        display_name="Threshold Value",
        methods=("threshold_width",),
    )
    gradient_sigma: float = detection_field(
        1.5,
        description="Gaussian smoothing sigma for gradient edge finding.",
        display_name="Gradient Sigma",
        methods=("gradient_edges",),
    )
    gradient_kernel: Literal["central_diff"] = detection_field(
        "central_diff",
        description="Derivative kernel for gradient_edges.",
        display_name="Gradient Kernel",
        methods=("gradient_edges",),
    )
    gradient_min_edge_strength: float = detection_field(
        0.02,
        description="Minimum derivative magnitude for a confident edge.",
        display_name="Min Edge Strength",
        methods=("gradient_edges",),
    )
    enable_motion_gating: bool = detection_field(
        True,
        description="Apply frame-to-frame motion constraints for gradient_edges.",
        display_name="Enable Motion Gating",
        methods=("gradient_edges",),
    )
    max_edge_shift_um: float = detection_field(
        2.0,
        description="Maximum allowed per-frame left/right edge shift.",
        display_name="Max Edge Shift (um)",
        methods=("gradient_edges",),
    )
    max_diameter_change_um: float = detection_field(
        2.0,
        description="Maximum allowed per-frame diameter jump.",
        display_name="Max Diameter Change (um)",
        methods=("gradient_edges",),
    )
    max_center_shift_um: float = detection_field(
        2.0,
        description="Maximum allowed per-frame center shift.",
        display_name="Max Center Shift (um)",
        methods=("gradient_edges",),
    )


@register_analysis_class
class DiameterAnalysis(BaseAnalysis):
    """Measure vessel diameter over time for one channel/ROI.

    The analysis runs on a full-resolution rectangular ROI crop from a line-scan
    kymograph. Rows are interpreted as time and columns as distance. Diameter is
    reported in microns when the source file provides physical calibration.

    The analysis supports multiple detection methods through
    ``diameter_method``. Detection parameters affect scientific results and are
    serialized. Execution options set with :meth:`set_execution_options` control
    threading for speed and are not serialized.

    Examples:
        Run diameter analysis through an ``AcqImage`` analysis set::

            key = acq.analysis_set.create(
                "diameter",
                channel=0,
                roi_id=1,
                detection_params={"diameter_method": "gradient_edges"},
            ).key
            acq.analysis_set.run_analysis(key)
            diameter_plot = acq.analysis_set.get(key).get_plot_data()

    Args:
        channel: Zero-based channel index for analysis.
        roi_id: Rectangular ROI identifier for analysis.
        detection_params: Optional detection parameters. Missing values are
            filled from ``detection_params_model`` defaults.
    """

    analysis_name = "diameter"
    analysis_version = 1
    summary_columns = (
        "analysis_date",
        "analysis_time",
        "analysis_version",
        "num_rows",
        "diameter_um_mean",
        "diameter_um_median",
        "diameter_um_cv",
        "qc_score_mean",
        "num_qc_edge_violations",
        "num_qc_diameter_violations",
        "num_qc_center_violations",
    )
    exclusive_group = "primary_kymograph"
    detection_params_model: ClassVar[type[BaseModel]] = DiameterDetectionParams
    table_column_schema: ClassVar[tuple[AnalysisTableColumn, ...]] = tuple(
        AnalysisTableColumn(
            name=name,
            description=(
                "Time from ROI start."
                if name == "time_s"
                else "Filtered diameter in microns."
                if name == "diameter_um_filt"
                else "Diameter in microns."
                if name == "diameter_um"
                else ""
            ),
            unit=(
                "s"
                if name == "time_s"
                else "um"
                if name.endswith("_um") or name.endswith("_um_filt")
                else "px"
                if name.endswith("_px") or name.endswith("_px_filt")
                else None
            ),
            axis_label=(
                "Time (s)"
                if name == "time_s"
                else "Diameter (um)"
                if name in {"diameter_um", "diameter_um_filt"}
                else None
            ),
        )
        for name in DIAMETER_TABLE_COLUMNS
    )

    def __init__(
        self,
        *,
        channel: int,
        roi_id: int,
        detection_params: dict[str, object] | None = None,
    ) -> None:
        """Create a diameter analysis instance.

        Args:
            channel: Channel index for analysis.
            roi_id: ROI identifier for analysis.
            detection_params: Optional detection parameters.
        """
        super().__init__(channel=channel, roi_id=roi_id, detection_params=detection_params)
        self._use_threads = True
        self._max_workers: int | None = None

    def set_execution_options(
        self,
        *,
        use_threads: bool = True,
        max_workers: int | None = None,
    ) -> None:
        """Set runtime execution options for the next run.

        Args:
            use_threads: Whether to use a thread pool for per-row analysis.
            max_workers: Optional worker count. ``None`` uses executor default.

        Returns:
            None.
        """
        self._use_threads = bool(use_threads)
        self._max_workers = None if max_workers is None else int(max_workers)

    def run(
        self,
        data_provider: AnalysisDataProvider,
        *,
        context: AnalysisRunContext | None = None,
        dependencies: dict[str, BaseAnalysis] | None = None,
    ) -> AnalysisResult:
        """Run diameter analysis on one full-resolution ROI crop.

        Args:
            data_provider: Provider for ROI image data and physical spacing.
                ``get_roi_image`` must return a 2D ``(Y, X)`` array; for
                kymographs this is ``(time, space)``.
            context: Optional progress/cancellation context.
            dependencies: Unused for diameter analysis.

        Returns:
            Populated analysis result. The result table can include columns such
            as ``time_s``, ``diameter_um``, ``diameter_um_filt``,
            ``left_edge_um``, and ``right_edge_um`` depending on detection
            method and filtering.

        Raises:
            AnalysisCancelled: If the run is cancelled through ``context``.
        """
        _ = dependencies
        context = context or AnalysisRunContext()
        context.raise_if_cancelled()
        image = data_provider.get_roi_image(channel=self.key.channel, roi_id=self.key.roi_id)
        physical_units = data_provider.get_image_physical_units()

        try:
            result = run_diameter(
                image,
                detection_params=dict(self.detection_params),
                physical_units=physical_units,
                progress_callback=context.report_progress,
                cancel_callback=context.is_cancelled,
                use_threads=self._use_threads,
                max_workers=self._max_workers,
            )
        except DiameterCancelled as exc:
            raise AnalysisCancelled(str(exc)) from exc

        self.result.summary = self.finalize_summary(result.summary)
        self.result.table = result.table
        self.set_dirty()
        return self.result

    def get_plot_data(self) -> AnalysisPlotData | None:
        """Return diameter-versus-time plot data.

        The filtered diameter column is preferred when present and non-empty;
        otherwise the raw diameter column is used.

        Returns:
            Plot data for diameter versus ``time_s``, or ``None`` when the
            result table is missing or contains no plottable rows.
        """
        if self.result.table is None or self.result.table.empty:
            return None
        table = self.result.table
        y_col = (
            "diameter_um_filt"
            if "diameter_um_filt" in table.columns
            and table["diameter_um_filt"].notna().any()
            else "diameter_um"
        )
        mask = table["time_s"].notna() & table[y_col].notna()
        if not mask.any():
            return None
        return AnalysisPlotData(
            x=tuple(float(v) for v in table.loc[mask, "time_s"]),
            y=tuple(float(v) for v in table.loc[mask, y_col]),
            x_label="Time (s)",
            y_label="Diameter (um)",
            series_name="Diameter",
        )

    def get_overlay_traces(self) -> tuple[AnalysisOverlayTraceData, ...]:
        """Return left/right vessel-edge traces for raster overlays.

        Coordinates are ROI-local physical units: ``x`` is time in seconds from
        the ROI start row and ``y`` is distance in microns from the ROI start
        column. GUI layers translate these traces to full-image display
        coordinates.

        Returns:
            Overlay traces for available left and right vessel edges. Empty when
            the result table is missing or has no edge coordinates.
        """
        if self.result.table is None or self.result.table.empty:
            return ()
        table = self.result.table
        mask = table["time_s"].notna()
        if not mask.any():
            return ()

        def _trace(trace_id: str, y_col: str, name: str, color: str) -> AnalysisOverlayTraceData | None:
            if y_col not in table.columns:
                return None
            row_mask = mask & table[y_col].notna()
            if not row_mask.any():
                return None
            return AnalysisOverlayTraceData(
                trace_id=trace_id,
                x=tuple(float(v) for v in table.loc[row_mask, "time_s"]),
                y=tuple(float(v) for v in table.loc[row_mask, y_col]),
                color=color,
                name=name,
            )

        traces: list[AnalysisOverlayTraceData] = []
        left = _trace("diameter_left_edge", "left_edge_um", "Left edge", "cyan")
        right = _trace("diameter_right_edge", "right_edge_um", "Right edge", "magenta")
        if left is not None:
            traces.append(left)
        if right is not None:
            traces.append(right)
        return tuple(traces)
