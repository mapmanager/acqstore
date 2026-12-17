"""Threshold changes in a signed, one-dimensional velocity trace."""

from collections.abc import Sequence
from itertools import groupby
from typing import Literal

import numpy as np

DEFAULT_MIN_NAN_GAP_SEC = 0.22
DEFAULT_REFRACTORY_SEC = 1.0

ChangeKind = Literal["rise", "fall", "nan_gap"]


def detect_changes(
    time_s: Sequence[float],
    velocity: Sequence[float],
    *,
    window_sec: float,
    min_change_mm_s: float,
    refractory_sec: float = DEFAULT_REFRACTORY_SEC,
    detect_nan_gaps: bool = True,
    min_nan_gap_sec: float = DEFAULT_MIN_NAN_GAP_SEC,
) -> list[tuple[int, int, ChangeKind]]:
    """Compare adjacent velocity means at each sample, ignoring NaNs.

    Args:
        time_s: Strictly increasing sample times in seconds.
        velocity: Signed mm/s, with NaN for missing estimates.
        window_sec: Duration of each window, [t-w, t) and [t, t+w).
        min_change_mm_s: Inclusive threshold on absolute deviation.
        refractory_sec: Minimum seconds from the last accepted rise or fall end
            to the next start. Zero disables suppression. NaN gaps are independent.
        detect_nan_gaps: Also report consecutive missing measurements.
        min_nan_gap_sec: Minimum seconds from the first to last consecutive NaN.

    Returns:
        Inclusive sample indices and category for each run of at least two
        comparisons. Both windows must fit within the recording and each
        must contain at least one finite measurement.

    Raises:
        ValueError: For invalid settings, axes, or infinite velocities.
    """
    t = np.asarray(time_s, dtype=float)
    v = np.asarray(velocity, dtype=float)
    if t.ndim != 1 or t.shape != v.shape:
        raise ValueError("Time and velocity must be matching 1D arrays")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Radon times must be finite and strictly increasing")
    if np.isinf(v).any():
        raise ValueError("Radon velocity must be finite or NaN")
    if not np.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("window_sec must be finite and positive")
    if not np.isfinite(min_change_mm_s) or min_change_mm_s <= 0:
        raise ValueError("min_change_mm_s must be finite and positive")
    if not np.isfinite(refractory_sec) or refractory_sec < 0:
        raise ValueError("refractory_sec must be finite and nonnegative")
    if not np.isfinite(min_nan_gap_sec) or min_nan_gap_sec <= 0:
        raise ValueError("min_nan_gap_sec must be finite and positive")

    if t.size < 2:
        return []

    # Allow for roundoff at decimal time boundaries.
    tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(t)))
    mid = np.flatnonzero(
        (t - window_sec >= t[0] - tolerance)
        & (t + window_sec <= t[-1] + tolerance)
    )
    left = np.searchsorted(t, t[mid] - window_sec - tolerance[mid])
    right = np.searchsorted(t, t[mid] + window_sec - tolerance[mid])

    # Prefix sums and counts give each window's finite-only mean.
    finite = np.isfinite(v)
    total = np.concatenate(([0.0], np.nancumsum(v)))
    count = np.concatenate(([0], np.cumsum(finite)))
    n_pre = count[mid] - count[left]
    n_post = count[right] - count[mid]
    valid = (n_pre > 0) & (n_post > 0)
    left, mid, right = left[valid], mid[valid], right[valid]
    before = (total[mid] - total[left]) / n_pre[valid]
    after = (total[right] - total[mid]) / n_post[valid]
    delta = np.zeros_like(v)
    delta[mid] = after - before
    direction = np.where(np.abs(delta) >= min_change_mm_s, np.sign(delta), 0)

    runs: list[tuple[int, int, ChangeKind]] = []
    first = 0
    for sign, group in groupby(direction):
        length = sum(1 for _ in group)
        # Only accepted velocity runs start a refractory period.
        if sign and length >= 2 and (
            not runs or t[first] + tolerance[first] >= t[runs[-1][1]] + refractory_sec
        ):
            runs.append((first, first + length - 1, "rise" if sign > 0 else "fall"))
        first += length

    if detect_nan_gaps:
        # Gap events may overlap a rise or fall.
        edges = np.flatnonzero(np.diff(np.r_[False, ~finite, False]))
        for start, stop in edges.reshape(-1, 2):
            last = stop - 1
            if last > start and t[last] + tolerance[last] >= t[start] + min_nan_gap_sec:
                runs.append((int(start), int(last), "nan_gap"))
        runs.sort(key=lambda run: run[0])
    return runs
