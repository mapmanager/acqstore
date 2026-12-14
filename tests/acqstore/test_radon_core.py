"""Tests for pure Radon velocity core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from acqstore.acq_image.analysis.velocity_analysis.radon_core import (
    RADON_VELOCITY_COLUMNS,
    VELOCITY_ABS_MAX,
    VELOCITY_MM_PER_UM,
    RadonVelocityCancelled,
    blank_velocity,
    run_radon_velocity,
    theta_to_velocity,
    velocity_summary_from_array,
)


def _synthetic_kymograph() -> np.ndarray:
    """Return a deterministic synthetic kymograph.

    Returns:
        Two-dimensional test image.
    """
    y, x = np.indices((96, 32))
    return (np.sin((x + y) / 8.0) * 100.0 + 200.0).astype(np.float32)


def test_run_radon_velocity_single_process_returns_expected_columns() -> None:
    """Radon core should return the expected result table columns."""
    result = run_radon_velocity(
        _synthetic_kymograph(),
        window_width=16,
        physical_units=(0.001, 0.2),
        use_multiprocessing=False,
    )

    assert tuple(result.table.columns) == RADON_VELOCITY_COLUMNS
    assert len(result.table) > 0
    assert result.summary["num_windows"] == len(result.table)
    assert result.summary["velocity_n_valid"] + result.summary["velocity_n_missing"] == (
        result.summary["num_windows"]
    )
    assert result.summary["velocity_valid_frac"] == pytest.approx(
        result.summary["velocity_n_valid"] / result.summary["num_windows"]
    )


def test_run_radon_velocity_reports_progress() -> None:
    """Radon core should invoke progress callbacks."""
    seen: list[tuple[float | None, str]] = []

    run_radon_velocity(
        _synthetic_kymograph(),
        window_width=16,
        physical_units=(0.001, 0.2),
        progress_callback=lambda fraction, message: seen.append((fraction, message)),
        use_multiprocessing=False,
    )

    assert seen
    assert seen[-1][0] == pytest.approx(1.0)


def test_blank_velocity_nans_nonfinite_and_huge_keeps_zero() -> None:
    """Native blanking must keep zeros and all rows."""
    values = np.array([0.0, 1.0, np.inf, -np.inf, np.nan, VELOCITY_ABS_MAX + 1.0, -VELOCITY_ABS_MAX - 1.0])
    blanked = blank_velocity(values)
    assert len(blanked) == len(values)
    assert blanked[0] == 0.0
    assert blanked[1] == 1.0
    assert np.all(np.isnan(blanked[2:]))


def test_theta_to_velocity_uses_tan_and_mm_per_s() -> None:
    """Streak speed is (Δx/Δt)*tan(θ) in mm/s; θ=0 is 0; θ=90 is blanked."""
    theta = np.array([45.0, 0.0, 90.0], dtype=np.float64)
    velocity = theta_to_velocity(theta, step_time=1.0, step_space=1.0)
    assert velocity[0] == pytest.approx(VELOCITY_MM_PER_UM)
    assert velocity[1] == pytest.approx(0.0)
    assert np.isnan(velocity[2])

    # Same conversion as kymflow on this header: µm and seconds, then /1000.
    kymflow_sample = theta_to_velocity(
        np.array([65.25], dtype=np.float64),
        step_time=0.0011339666666666667,
        step_space=0.291,
    )
    assert kymflow_sample[0] == pytest.approx(0.5566546310339109)


def test_velocity_summary_from_array_counts_and_guards_zero_mean() -> None:
    """Summary stats must skip NaNs and guard CV when mean is zero."""
    summary = velocity_summary_from_array(np.array([1.0, np.nan, 3.0]))
    assert summary["num_windows"] == 3
    assert summary["velocity_n_valid"] == 2
    assert summary["velocity_n_missing"] == 1
    assert summary["velocity_valid_frac"] == pytest.approx(2 / 3)
    assert summary["velocity_mean"] == pytest.approx(2.0)
    assert summary["velocity_median"] == pytest.approx(2.0)

    zero_mean = velocity_summary_from_array(np.array([-1.0, 1.0]))
    assert zero_mean["velocity_mean"] == pytest.approx(0.0)
    assert math.isnan(zero_mean["velocity_cv"])

    empty = velocity_summary_from_array(np.array([], dtype=float))
    assert empty["num_windows"] == 0
    assert empty["velocity_n_valid"] == 0
    assert empty["velocity_valid_frac"] == 0.0
    assert math.isnan(empty["velocity_mean"])


def test_run_radon_velocity_cancels() -> None:
    """Radon core should raise when cancellation is requested."""
    with pytest.raises(RadonVelocityCancelled):
        run_radon_velocity(
            _synthetic_kymograph(),
            window_width=16,
            physical_units=(0.001, 0.2),
            cancel_callback=lambda: True,
            use_multiprocessing=False,
        )
