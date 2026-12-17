# Analysis algorithm inventory

Working inventory of the image-analysis algorithms in this package. It is the
source document for a later, pruned technical CV. It is not user documentation
and it is not wired into the mkdocs site.

The implementation is the source of truth. Where a docstring disagrees with
the code, this file records the code and lists the docstring under
[Docstring drift](#docstring-drift). Those notes are for a later editing pass.
This file does not change them.

Scope so far: the shared analysis contract, `radon_velocity`, `heart_rate`,
`diameter`, `sum_intensity`, and `event`. Trace-peak code under `acqstore.acq_trace.analysis` is a
different stack and is out of scope until explicitly added.

## How this file is organized

Each algorithm has two layers:

1. A distillate: one methods paragraph and three bullets (measurement problem,
   estimator, engineering boundary). That is the grain that survives pruning
   onto a CV.
2. The inventory: parameters, outputs, numerical behavior, and engineering
   choices, at the level of the code.

The shared-contract section is the framework every image analysis plugs into.
The patterns section covers only the algorithms written up below. It is
revised as others are added.

Inventory grain. State the mathematics and control flow as written in our
modules: formulas, detectors, the parameter schema, and the result contract.
Do not reconstruct third-party library internals, and do not add ad-hoc
numerical experiments. The synthetic angle check in the Radon section is an
exception from the first pass. Later algorithms do not repeat that kind of
check.

## Shared engineering contract

Image analyses are classes registered on `analysis_name` and identified by
`(analysis_name, channel, roi_id)`. Built-in classes are registered from
`registry.register_builtin_analyses`. A derived class subclasses
`BaseAnalysis` and implements `run`.

### What is serialized and what is not

Detection parameters are the scientific inputs. Each class declares a
`detection_schema`: a tuple of `DetectionParamSchema` entries with name,
type (`str`, `int`, `float`, `bool`, `enum`), default, optional `choices`,
optional unit, optional `methods` (which detector names use that parameter),
and UI flags. `methods` is a visibility hint. The core still receives the
full parameter dict. Missing keys are filled from defaults. Supplied
keys are rejected when unknown, when the Python type does not match, or when
`choices` is set and the value is outside it. There is no cross-field
validation (for example `bpm_min < bpm_max` is not checked by the schema).

Detection parameters are written into the acquisition sidecar through
`to_json_dict` together with the summary. Runtime execution options that do
not change the scientific result (process count, for example) are instance
fields and are not serialized.

### Results

`AnalysisResult` has two independent outputs:

- `summary`: a small JSON object. `finalize_summary` prefixes
  `analysis_date` (`%y%m%d`), `analysis_time` (`%H:%M:%S` plus milliseconds),
  and `analysis_version` when the class sets one.
- `table`: an optional DataFrame for per-sample results. It must not contain
  `channel` or `roi_id`; `table_with_bookkeeping` adds those when writing a
  CSV named `{source}.{analysis_name}.csv`.

`summary_columns` is a separate, flat column list for collection-level
tables. The default `get_summary_values` reads those keys from the top level
of `summary`. A nested summary overrides `get_summary_values` and projects
nested fields into that flat list. The JSON shape and the pool-column shape
are allowed to differ.

`get_plot_data` returns `AnalysisPlotData` (`x`, `y`, axis labels). That
object is the supported way for one analysis to consume another. Callers are
not supposed to depend on table column names.

`get_overlay_traces` returns ROI-local polylines (`AnalysisOverlayTraceData`)
for viewers that draw on the image. An analysis may return none.

### Dependencies, exclusion, cancellation

`depends_on` names parent analyses for the same `(channel, roi_id)`.
`exclusive_group`, when set, forbids a second analysis in that group on the
same channel and ROI.

`AnalysisRunContext` carries a progress callback `(fraction, message)` and a
cancel callback. Long cores are expected to poll cancellation and raise
`AnalysisCancelled`.

### Core versus wrapper

The numeric work lives in a core module that takes NumPy arrays and plain
parameters. The wrapper owns schema validation, data access, dependency
wiring, progress, and the summary/table/plot contract. Cores do not import
acquisition objects.

## Parallel execution

Two different kinds of parallelism show up in this package. Inside one
file, independent steps of an algorithm run together. Across files, a
batch runner can run the same analysis on many acquisitions at once.
Worker counts are execution options. They are not detection parameters
and they are not written into the sidecar, because they are not supposed
to change the numeric result.

`analysis_pool` is a different use of the word pool. Those classes build
summary tables across a loaded file list. They do not schedule workers.

Heart rate, sum intensity, and event analysis do not start a pool.
Sum intensity is one 1D pass. Heart rate is two spectral estimates on
one series. Event analysis detects deviations from a running mean and computes window statistics.

### Inside one file

Radon velocity treats each time window as an independent Radon transform.
When multiprocessing is on and there is more than one window, the core
uses a process pool. The default process count is `max(1, cpu_count - 1)`.
The worker function takes a NumPy window and the angle grids and returns
the winning angle and the fine variance row. Each window is a separate task and does not share writable state with
the others. The pool is filled with every window before results are
collected. Cancellation terminates the pool.

`AcqAnalysisSet.create_and_run` documents turning multiprocessing off for
Jupyter (`use_multiprocessing=False`). Process pools and notebook kernels
do not combine cleanly. The scientific path is the same either way; the
serial loop in the core is the fallback.

Diameter treats each center row's profile as independent, then applies
motion gating and the median filter after all rows exist. Those later
steps are sequential because each gated sample is compared with the
previous one. The parallel part is a thread pool, used when there is more
than one center. Rows are submitted in chunks of 512. `max_workers` left
as `None` uses the executor default. The code uses threads rather than
processes for this step; it does not spell out a further reason.

### Across files

Batch processing lives in `acqstore`, in `analysis/batch/`, not only in
CloudScope-App. `AcqAnalysisBatch` takes a list of already loaded
`AcqImage` objects and a one-file strategy. It schedules files on a
`ThreadPoolExecutor`. The default is 4 concurrent files, clamped to at
least 1 and to the number of files. Results are stored back into input
order. A shared `threading.Event` is the cancel flag. Each strategy
checks it before starting a file and passes it into
`AnalysisRunContext` so the inner algorithm can stop too.

The strategy is the same create-and-run path as a single file. It picks
an ROI (`analyze_existing_roi` or `add_new_roi`), removes any previous
analysis with that identity, creates the analysis, sets execution
options, and runs it. It does not save the file. Per-file outcomes are
`ok`, `skipped_missing_roi`, `skipped_conflict`, `failed`, and
`cancelled`. Radon velocity and diameter have primary batch strategies.
Event and heart-rate have dependent batch strategies that require an existing
ROI and a parent ``radon_velocity`` with plot data; they never add ROIs.
After a successful Radon batch file, ``AcqAnalysisSet.rerun_dependents_of``
refreshes existing dependents for that ``(channel, roi_id)``.

CloudScope-App is the GUI caller. Its analysis controller builds
`AcqAnalysisBatch` with `max_parallel_files=1`, and it turns on the inner
pool: multiprocessing for Radon velocity, threads for diameter. Folder
and file-list batching in the app is therefore serial across files and
parallel inside each file. The library default of 4 concurrent files is
unused by that caller. Stacking both levels would multiply workers
(several files, each with its own process or thread pool). The app's
setting avoids that. The controller does not comment on the choice.

### Why it matters

The expensive steps that are independent are the ones that were split
out: Radon windows, diameter rows, and whole files. The steps that are
not independent stay serial: diameter motion gating, heart-rate spectra,
sum-intensity detection. Keeping worker counts off the scientific record
means a batch can be rerun with more or fewer cores without looking like
a different analysis. The batch runner still calls the single-file API,
so a folder run is not a second implementation of the estimator.

### Docstring drift

`RadonVelocityBatchStrategy` says `use_multiprocessing` and `processes`
are stored for API clarity and are not applied until the wrapper exposes
execution options. The strategy calls `set_execution_options` with those
values.

## Patterns in the algorithms inventoried so far

These algorithms share the contract above and then diverge in ways that are
worth keeping when the CV is pruned:

- Each isolates a numeric core from the analysis object. Radon velocity and
  diameter run on a bare image. Heart rate runs on a bare `(time, velocity)`
  pair.
- Radon velocity's only scientific parameter is a closed set of window
  widths. Heart rate exposes a large schema: band, preprocessing, spectral
  grids, and QC thresholds. The schema is the public parameter surface; a
  few scientifically important constants are still hardcoded in the core
  (the 256-sample floor, the MAD scale `1.4826`).
- Radon velocity persists a per-window table and a four-number summary.
  Heart rate persists a nested summary and no table. Both are valid under
  the result contract.
- Heart rate does not read the Radon table. It reads the parent plot series,
  so the dependency is on `(time, velocity)` rather than on column names.
- Quality control is part of the heart-rate result (per-method status, SNR,
  edge flag, band concentration, cross-method agreement). Diameter stores a
  per-row score plus violation counts. Radon velocity's only aggregate
  quality number is a coefficient of variation on the velocity samples.
  Diameter's CV skips a zero mean; Radon velocity's CV does not.
- `radon_velocity` and `diameter` both set
  `exclusive_group = "primary_kymograph"`, so they cannot occupy the same
  channel and ROI. Heart rate leaves the group unset and depends on Radon
  velocity, so it can sit beside that parent.
- Diameter is the first of these with more than one detector, selected by
  `diameter_method`. Schema entries are tagged with the detector that uses
  them. It is also the first that returns overlay traces (left and right
  edges), in addition to a table and a summary.
- Where work is parallel, and where it is not, is summarized in
  [Parallel execution](#parallel-execution). Sum intensity does not
  spawn workers.
- Sum intensity is standalone: no `depends_on` and no `exclusive_group`.
  It keeps the dense trace in the result table and the per-event records
  in the summary. A separate feature schema documents those event
  measurements. Named presets are complete parameter dictionaries; they
  are not the same mapping as the schema defaults.

## Radon velocity (`radon_velocity`)

Source: `velocity_analysis/radon_core.py`,
`velocity_analysis/radon_velocity_analysis.py`.

Class `RadonVelocityAnalysis`. `analysis_version = 1`.
`exclusive_group = "primary_kymograph"`. No `depends_on`.

### Distillate

Flow speed is estimated from a line-scan kymograph, a 2D array with time
along rows and space along columns. In a sliding window the algorithm
mean-centers the crop and computes a discrete Radon transform
(`skimage.transform.radon`, `circle=False`). The score at each angle is the
variance of that projection: a linear streak collapses into a peaked
projection and raises the variance. Search is coarse on integer degrees
`0 … 179`, then fine on a `±2°` grid at `0.25°`. The winning angle `θ` is
converted by

```text
velocity_mm_s = (step_space / step_time) * tan(θ) / 1000
```

with non-finite values and `|v| > 1e6` stored as NaN. Zero is kept. Windows
advance by a quarter of their width (75% overlap). The public result is
velocity (mm/s) at each window center, plus mean, median, and coefficient of
variation.

- Measurement problem. Recover a signed speed time series from the angle of
  streaks in a `(time, space)` kymograph.
- Estimator. Two-stage Radon search scored by projection variance, then
  `v = (Δx/Δt) * tan(θ) / 1000` (mm/s) on windows that overlap by 75%.
- Engineering boundary. Numeric core on plain arrays; the wrapper serializes
  only `window_width` (one of 16, 64, 128; default 16) and stores a
  per-window table plus a scalar summary. Process count is a runtime option
  and is not part of the scientific record. A synthetic check of the angle
  conversion is recorded below and is not part of this distillate.

### Estimator

`radon_worker` casts the window to `float32` and subtracts its mean. The
coarse sinogram uses `theta = 0, 1, …, 179`. With `circle=False`, scikit-image
zero-pads the rectangle out to the diagonal and rotates about the center, so
the projection length is the diagonal rather than the inscribed circle of a
square crop. The coarse winner is `argmax` of `np.var` down the projection
axis (population variance).

The fine grid is `coarse_θ + Δ`, with `Δ` in `[-2, 2]` step `0.25` (17
angles). The reported angle is `coarse_θ + Δ` at the fine variance peak. It
can fall slightly outside `[0, 179]`, for example `-2°` or `181°`. The fine
variance vector is kept, one row per window.

### Window placement

```text
step = int(0.25 * window_width)
n_windows = floor(n_time / step) - 3
```

For every allowed width, `window_width` is exactly four steps (64 → step 16).
Window `k` covers samples `[start + k·step, start + k·step + window_width)`.
The last window ends on a step boundary, so a remainder shorter than one
step is unused. The stored time index is the window center:

```text
time_index = start + k·step + window_width / 2
time_s = time_index * step_time
```

`start` is 0 in the wrapper. The core also accepts explicit time and space
slices; the wrapper always passes the full ROI crop.

`n_windows <= 0` raises `ValueError`. That happens when the crop is shorter
than about four steps.

### Angle to velocity

`theta_to_velocity` converts in `float64`:

```text
velocity_mm_s = (step_space / step_time) * tan(θ in radians) / 1000
```

Results that are not finite, or whose absolute value exceeds `1e6`, become
NaN. Finite zero is kept. `step_time` and `step_space` must be positive.
They come from `AnalysisDataProvider.get_image_physical_units` as
`(step_time, step_space)` and are treated as seconds and micrometers.

`θ` returned by the worker is the streak's angle from the time axis, in
pixel coordinates: `tan(θ) = Δspace_pixels / Δtime_pixels`. Multiplying by
that tangent is the streak speed in µm/s; `/ 1000` yields mm/s.

Negative `tan(θ)` (`θ` in `(90°, 180°)`, and the small overshoot past `0°`
or `180°` from the fine grid) yields a negative velocity.

### Synthetic check of the conversion

Not a committed test of the worker. Ideal lines were drawn in a
`(time, space)` array, `space = x0 + speed · time`, and passed through
`radon_worker`. The worker angle matches `atan(pixel speed)`. The stored
table value is that speed in mm/s when `step_time` and `step_space` are
seconds and micrometers.

With `step_time = step_space = 1`, `theta_to_velocity` stores
`tan(θ) / 1000`:

| Drawn pixel speed | `θ` (degrees) | Stored (`* tan / 1000`) | `tan(θ)` |
| --- | --- | --- | --- |
| 0 (stationary) | 0 | 0 | 0 |
| 0.25 | 14.0 | 0.00025 | 0.25 |
| 1 | 45.0 | 0.001 | 1.00 |
| 4 | 75.75 | ~0.00394 | 3.94 |
| −1 | 135.0 | −0.001 | −1.00 |
| (vertical) | 90 | NaN (`|v| > 1e6`) | huge |

`θ=0` is stationary (speed 0). `θ→90°` is a fast/vertical streak and is
blanked when the mm/s value exceeds `1e6`.

### Parameters

Public detection schema (`RadonVelocityAnalysis.detection_schema`):

| Name | Type | Default | Choices | Serialized |
| --- | --- | --- | --- | --- |
| `window_width` | int | 16 | 16, 64, 128 | yes |

`32` is rejected by `choices` even though the core would accept any positive
width. The core truncates `int(0.25 * window_width)`; a width not divisible
by 4 would not be exactly four steps. The public choices avoid that.

Execution options, set by `set_execution_options`, not serialized:

| Option | Default | Effect |
| --- | --- | --- |
| `use_multiprocessing` | `True` | Process pool when `n_windows > 1`; otherwise the loop is serial |
| `processes` | `None` | `None` uses `max(1, cpu_count - 1)` |

### Outputs

Core summary fields, before run metadata is prefixed:

| Field | Definition |
| --- | --- |
| `num_windows` | Row count of the table |
| `velocity_mean` | `nanmean(velocity)` |
| `velocity_median` | `nanmedian(velocity)` |
| `velocity_cv` | `nanstd(velocity) / nanmean(velocity)` with `ddof=0` |

`summary_columns` is those four fields plus `analysis_date`,
`analysis_time`, and `analysis_version`. The summary is flat, so the default
pool projection applies.

Table columns, fixed by `RADON_VELOCITY_COLUMNS`:

| Column | Meaning |
| --- | --- |
| `time_s` | Window-center time |
| `time_index` | Window-center index along the time axis |
| `theta_deg` | Winning angle, degrees |
| `velocity` | `theta_to_velocity` of that angle, mm/s |

`spread_matrix_fine` has shape `(n_windows, 17)` and dtype `float32`. The
wrapper does not store it on `AnalysisResult`.

Plot data: `x = time_s`, `y = velocity`. Axis labels are `Time (s)` and
`Velocity (mm/s)`.

### Engineering choices

- The expensive work is one Radon transform per window. The parallel path
  submits every window with `apply_async` before collecting results, so a
  cancel during collection terminates the pool and drops work already
  queued. Each window array is pickled to a worker.
- Cancellation is a separate exception in the core
  (`RadonVelocityCancelled`) and is translated to `AnalysisCancelled` at the
  wrapper.
- `window_width` is the only knob that changes the scientific result and is
  the only knob in the sidecar. Re-running with the same width and the same
  pixels is deterministic; the pool does not change the numerics.
- The fine variance surface is computed and then discarded at the wrapper
  boundary. A later QC metric (peak sharpness, second-best angle) would have
  to be added in the core's return value and then persisted on purpose.
- The analysis sits in `exclusive_group = "primary_kymograph"`, so a second
  member of that group cannot occupy the same channel and ROI.

### Numerical behavior worth keeping

- Stationary streaks (`θ = 0`) store 0. Near-vertical streaks (`θ ≈ 90°`)
  become NaN when `|v| > 1e6` mm/s.
- `velocity_cv` does not guard a zero or non-finite mean. A zero mean yields
  an infinite CV. A negative mean yields a negative CV. Empty input never
  reaches this line: `n_windows <= 0` raises first.
- The fine grid can move `θ` across `0°` or `180°` and flip the sign of a
  coarse winner that sat on that boundary.
- Angles and the variance matrix are `float32`. The velocity table is
  `float64`.
- Physical scale is applied only after the angle search. The Radon angle is
  an angle in pixel space. A kymograph whose pixels are far from square in
  physical units still has its angle chosen on the pixel grid; only the
  final multiply by `step_space / step_time` is physical. Anisotropy is not
  corrected by resampling the image before the transform.

### Docstring drift

- `analyze_radon_windows` says "25 percent window overlap". The step is
  `0.25 * window_width`, so the overlap is 75%.

## Heart rate (`heart_rate`)

Source: `heart_rate_analysis/heart_rate_core.py`,
`heart_rate_analysis/heart_rate_params.py`,
`heart_rate_analysis/heart_rate_analysis.py`.

Class `HeartRateAnalysis`. `analysis_version = 1`. `exclusive_group` is
unset. `depends_on = ("radon_velocity",)`.

### Distillate

Heart rate is the dominant frequency of the parent velocity series, not a
measurement on the image. The physiological assumption in the code is that
flow speed is pulsatile at the cardiac frequency. The wrapper reads the
parent `AnalysisPlotData` (`time` in seconds, `velocity` in physical units).

Shared preprocessing takes absolute velocity by default, winsorizes outliers
at `median ± 4 · 1.4826 · MAD`, and subtracts the mean of the finite
samples. Estimates require at least 256 finite samples. The search band
defaults to 240–600 bpm (4–10 Hz).

Two estimators run on every call. Lomb–Scargle uses the original timestamps
and drops non-finite samples. Welch linearly fills NaN runs whose interior
span is at most 0.05 s, drops longer gaps by splicing the series, applies a
zero-phase order-3 Butterworth band-pass, and takes a Welch density PSD.
Each peak is `argmax` inside the band. The reported SNR is peak divided by
the in-band median, not a formal detection statistic. Agreement is
`|bpm_Welch − bpm_Lomb| ≤ 30`. The persisted result is a nested summary with
both estimates, QC, and the agreement block. There is no table.

- Measurement problem. Estimate a global heart rate, in bpm and Hz, from a
  velocity time series already produced by Radon velocity.
- Estimator. MAD-clipped, mean-centered absolute velocity, then a Lomb–Scargle
  periodogram and a gap-filled Welch PSD on the same cardiac band, with an
  explicit cross-method agreement tolerance.
- Engineering boundary. The core is a pure function of `(time_s, velocity)`
  and keyword parameters. The wrapper's detection schema is the scientific
  parameter surface and is serialized; the summary is JSON only. The parent
  dependency is the plot series, so this algorithm does not import Radon
  column names. Several gates (256 samples, the segment estimator always
  using Welch) are constants in the core rather than schema fields.

### Preprocessing

Given aligned arrays `time_s` and `velocity`:

1. `x = abs(velocity)` when `use_abs` is true (the default). Otherwise the
   signed series is kept.
2. Winsorize. `median` and `MAD` ignore NaNs. If `MAD` is 0 or non-finite
   the series is unchanged. Otherwise `σ = 1.4826 · MAD` and values are
   clipped to `median ± kσ` with `k = outlier_k_mad` (default 4). The
   constant `1.4826` is the usual Gaussian consistency factor and is not a
   parameter.
3. Subtract the mean of the finite samples. Non-finite samples stay
   non-finite. This is a mean removal, not a polynomial detrend, despite
   the function name `detrend_finite`.

A sample is usable when both time and the preprocessed value are finite.
Fewer than 256 usable samples returns no estimate and status
`insufficient_valid`. The threshold is hardcoded.

The band in Hz is `(bpm_min / 60, bpm_max / 60)`. The default
`(240, 600)` bpm is `(4, 10)` Hz.

### Lomb–Scargle

Uses only the finite samples, at their original times. Gaps are omitted
rather than filled.

The frequency grid is `linspace(low_hz, high_hz, lomb_n_freq)` with default
`n = 512`. Angular frequencies are `2πf`. `scipy.signal.lombscargle` is
called with `precenter=False` and `normalize=True` after an explicit mean
subtraction. The peak is the maximum on that grid. Because the grid is built
from the band, a peak inside the band always exists for a valid band; the
`no_peak_lomb` status is defensive.

An invalid band (`low <= 0` or `high <= low`) raises `ValueError` from this
path. The wrapper calls Lomb–Scargle before Welch and does not catch that
error, so a bad band fails the whole run.

### Welch

1. Linear interpolation. `np.interp` fills every NaN from the finite
   neighbors, which assumes `time_s` is increasing. The production parent
   (Radon window centers) is increasing. Each contiguous NaN run from index
   `a` to `b` is kept only when `time[b] - time[a] <= interp_max_gap_sec`
   (default 0.05 s). A single-sample hole has duration 0 and is always
   filled. The duration is the span of the missing samples, not the span
   between the flanking valid samples.
2. Remaining NaNs are dropped. The arrays passed to the filter and the PSD
   are the concatenated finite samples. A long gap is removed from the
   clock rather than left as a hole. Sample rate is
   `fs = 1 / median(positive Δt)` on what remains.
3. Butterworth band-pass, order `bandpass_order` (default 3), critical
   frequencies as fractions of the Nyquist rate, applied with `filtfilt`
   (forward-backward, zero phase; the effective order is twice the
   specified order).
4. Welch PSD: `nperseg = clip(round(fs * nperseg_sec), 128, 8192)` with
   `nperseg_sec` default 2, `detrend=False`, `scaling="density"`. The peak
   is the maximum of the PSD bins that fall inside the band. If no bin
   falls inside the band, the peak is NaN and the status is
   `no_peak_welch`.

Any exception in this path (including a band that reaches or passes
Nyquist, or `filtfilt` rejecting a short series) becomes status
`other_error` with the exception text. Lomb–Scargle has already returned
by then.

### Peak SNR and spectral QC

For both spectra:

```text
snr = in_band_peak / median(in_band_power)
```

A non-positive median yields `snr = inf`. The peak bin is included in the
median. On a 512-point Lomb grid that barely moves the median. This ratio
is what the result field `snr` stores.

Edge flag. Distance from the peak to the nearer band edge is recorded. The
peak is flagged when that distance is within a margin. The margin is
`max(0.2 Hz, 0.05 · bandwidth)` when the parameter is auto, which is
0.3 Hz on the default 6 Hz band. The flag does not reject the estimate.

Band concentration. Fraction of in-band power (a plain sum of bins, on a
uniform Hz grid) lying within `peak_half_width_hz` of the peak. Default
half-width is 0.5 Hz. `None` when the band sum is non-positive or the band
mask is empty.

### Agreement and rollup status

The wrapper always runs both methods with the same core parameters.

`delta_bpm = welch_bpm - lomb_bpm`. `agree_ok` is
`abs(delta_bpm) <= agree_tol_bpm` (default 30). The agreement block is
omitted when either method has no bpm.

Rollup status:

| Condition | Status |
| --- | --- |
| Both bpm present and `abs(delta) > tolerance` | `method_disagree` |
| Both present and within tolerance, or exactly one present | `ok` |
| Neither present, and either method is `insufficient_valid` | `insufficient_valid` |
| Neither present, Lomb status `no_peak_lomb` | `no_peak_lomb` |
| Neither present, Welch status `no_peak_welch` | `no_peak_welch` |
| Otherwise | `other_error` |

One successful method is enough for rollup `ok`. Disagreement is reported
only when both succeeded and they differ by more than the tolerance.

### Segment series

Off by default (`do_segments = False`). When on, the wrapper calls
`estimate_heart_rate_segment_series` with `method="welch"` hardcoded.

Windows have length `seg_win_sec` (default 6) and step `seg_step_sec`
(default 1), half-open intervals from the first finite time through the
last. A window whose finite fraction is below `seg_min_valid_frac`
(default 0.5) is stored as NaN. Otherwise the full global estimator runs
on that slice, including absolute value, MAD clipping, and the 256-sample
floor. A 6 s slice of a coarse Radon velocity series can pass the fraction
gate and still return NaN because it contains fewer than 256 finite
points.

The persisted segment summary does not keep the per-window arrays. It
stores window count, count of finite bpm values, median bpm, and the
interquartile range. The method label in that block is `welch`.

### Parameters

`HeartRateCoreParams` is the normalized form passed into the core.
`edge_margin_hz < 0` in the stored params becomes `None` (auto). The schema
description names `-1.0` as the sentinel; the comparison is any negative
value. `0` is a real margin of 0 Hz, not auto.

Schema fields:

| Name | Type | Default | Unit | Where it is used |
| --- | --- | --- | --- | --- |
| `bpm_min` | float | 240 | bpm | Core band, low |
| `bpm_max` | float | 600 | bpm | Core band, high |
| `use_abs` | bool | true | | Core preprocessing |
| `outlier_k_mad` | float | 4 | | Core winsorize |
| `lomb_n_freq` | int | 512 | | Lomb grid size |
| `interp_max_gap_sec` | float | 0.05 | s | Welch gap fill |
| `bandpass_order` | int | 3 | | Welch Butterworth order |
| `nperseg_sec` | float | 2 | s | Welch segment length |
| `edge_margin_hz` | float | −1 | Hz | QC margin; negative means auto |
| `peak_half_width_hz` | float | 0.5 | Hz | Band-concentration half-width |
| `agree_tol_bpm` | float | 30 | bpm | Wrapper only |
| `do_segments` | bool | false | | Wrapper only |
| `seg_win_sec` | float | 6 | s | Wrapper only |
| `seg_step_sec` | float | 1 | s | Wrapper only |
| `seg_min_valid_frac` | float | 0.5 | | Wrapper only |

No field has `choices`. Types are checked; relationships between fields are
not.

Constants that affect the result and are not in the schema: the 256-sample
minimum, the MAD scale `1.4826`, and the segment path's forced Welch
method.

### Outputs

Sidecar JSON is the nested summary. There is no CSV table
(`result.table = None`). Pool columns are the flat `summary_columns` list;
`get_summary_values` projects `lomb.*`, `welch.*`, `agreement.*`, and
`segments_summary.*` into names such as `lomb_bpm` and
`agreement_abs_delta_bpm`.

Top-level summary keys after `finalize_summary` prepends run metadata:

| Key | Meaning |
| --- | --- |
| `version` | `1` (`HEART_RATE_SUMMARY_VERSION`) |
| `n_total`, `n_valid`, `valid_frac` | Counts on the raw parent series, before preprocessing |
| `t_min`, `t_max` | Extent of finite parent samples, or null |
| `lomb`, `welch` | Per-method blocks |
| `agreement` | Present only when both bpm values exist |
| `status`, `status_note` | Rollup |
| `segments_summary` | Present only when `do_segments` is true |

Each method block stores `method`, `bpm`, `f_hz`, `snr`, `edge_flag`,
`edge_hz_distance`, `band_concentration`, `n_samples`, `n_valid`,
`t_start`, `t_end`, `status`, `status_note`, and `reason` (null when an
estimate exists). `bpm = 60 * f_hz`.

Spectral arrays (`f_grid`, `power`, `Pxx`, interpolated traces) stay in the
core debug dict and are not copied into the summary.

`HeartRateAnalysis.load_json_dict` re-validates detection params.
`get_plot_data` is not overridden, so heart rate has no canonical plot.

### Engineering choices

- The dependency boundary is `AnalysisPlotData`. Heart-rate code never
  names Radon table columns. Replacing the parent estimator is possible
  for any analysis that exposes a `(time, velocity)` plot and is declared
  in `depends_on`. Today that parent is fixed as `radon_velocity`.
- Both spectral estimators are part of every successful run, and the
  comparison is a stored result rather than a debug print. That is the QC
  contract: Lomb–Scargle keeps the true clock; Welch fills sub-50 ms holes
  and splices out longer ones, so the two functionals differ on gappy
  input, and `agreement` is where that difference is measured.
- Parameter normalization is a separate module (`heart_rate_params.py`)
  shared with the plotting helpers, so a script and a persisted run pass
  the same kwargs into the core.
- The schema is wide on purpose: band edges, gap tolerance, filter order,
  and the agreement tolerance are scientific inputs and are versioned with
  the result. The 256-sample gate is not, so changing it would change
  results without a detection-param diff.
- Failure is structured (`HRStatus`) rather than an exception, except for
  an invalid Lomb band, which still raises. Welch failures are caught and
  recorded, and the Lomb result can still produce rollup `ok`.
- Optional segments are a stationarity check summarized by median and IQR.
  They reuse the global estimator unchanged, which is why the 256-sample
  floor applies inside each 6 s window.

### Numerical behavior worth keeping

- Default `|velocity|` folds direction into a non-negative series. Signed
  velocity is available with `use_abs=false`. A series that reverses will
  not have the same spectrum as its absolute value.
- Lomb–Scargle resolution is `(high_hz - low_hz) / (n_freq - 1)` because
  `linspace` includes both endpoints. On the default band that is
  `6 / 511` Hz, about 0.7 bpm per bin.
- Welch resolution is `fs / nperseg`, and `nperseg` is clamped. A very high
  `fs` with the 8192 cap coarsens the PSD relative to `nperseg_sec`.
- `filtfilt` needs a series longer than its padding. A slice that passes
  the 256-sample check is long enough for the default order. A future
  lowering of that floor could turn into `other_error` from the filter.
- `n_valid` in the summary is the raw parent count. `n_valid` inside a
  method block is the count that method actually used, which for Welch can
  differ after interpolation.
- Segment windows and the global 256-sample rule are easy to satisfy
  individually and fail together. That interaction is the main reason
  segment medians can be null on short or coarsely sampled velocity series.

### Docstring drift

- The core module says the Welch path is "interpolation and band-pass
  filtering". It does not say that NaN runs longer than
  `interp_max_gap_sec` are spliced out before `filtfilt` and `welch`, which
  changes the time base those routines see.
- `detrend_finite` removes the mean of finite samples. The name suggests a
  more general detrend than the body implements. The docstring itself
  ("Remove mean from finite values") matches the body.
- `edge_margin_hz` schema text says to use `-1.0` for auto. Normalization
  treats every negative value as auto.
- `estimate_heart_rate_segment_series` documents the finite-fraction gate
  and does not document the 256-sample gate inside
  `estimate_heart_rate_global`, which still applies to every window.
- The core module says the algorithms were ported verbatim and are meant to
  stay numerically unchanged. This inventory does not verify that claim
  against an upstream repository.

## Diameter (`diameter`)

Source: `diameter_analysis/diameter_core.py`,
`diameter_analysis/diameter_analysis.py`.

Class `DiameterAnalysis`. `analysis_version = 1`.
`exclusive_group = "primary_kymograph"`. No `depends_on`.

### Distillate

Vessel width is measured on a line-scan kymograph, rows as time and columns
as space. At center rows spaced by `stride`, an odd time window is reduced
to one spatial profile (mean or median). `dark_on_bright` polarity flips
that profile to `max − profile` so both detectors see a bright peak. Two
detectors are implemented. Threshold width cuts the profile at half-max
(10th to 90th percentile) or at an absolute level and takes the first and
last columns at or above the cut. Gradient edges smooth the profile, take
`np.gradient`, and place the left edge at the maximum derivative and the
right edge at the minimum. Diameter in pixels is `right − left`; microns are
that difference times `µm` per pixel. Gradient mode can then blank a sample
whose edges, width, or center jump too far from the previous sample.
A NaN-safe median filter writes a second diameter column. The public result
is the per-row table, a summary (mean, median, CV, QC counts), a
diameter-versus-time plot of the filtered column, and left/right edge
overlays.

- Measurement problem. Track left and right vessel edges, and the width
  between them, along a `(time, space)` kymograph.
- Estimator. Time-windowed 1D profile, then either a half-max (or absolute)
  width or a smoothed derivative pair, optional jump gating, then a median
  post-filter.
- Engineering boundary. Numeric core on a plain array plus a detection-param
  dict. The wrapper serializes the full schema, including parameters that
  belong only to the detector not in use. Thread count is a runtime option
  and is not stored. The same `primary_kymograph` exclusion group as Radon
  velocity means the two analyses cannot share a channel and ROI.

### Profile

Centers are `range(0, n_time, stride)` with default stride 1. The window
half-width is `window_rows_odd // 2` (default 5 rows, half-width 2). The
window is clipped at the ends of the crop, so the first and last centers
average fewer rows. Reduction is `nanmean` or `nanmedian` across rows.
`time_s` is `center_row * seconds_per_line`.

Baseline and peak, used by QC and by the half-max rule, are the 10th and
90th percentiles of the polarity-adjusted profile. `sum_intensity` on each
row is the sum of that same profile. It is a column of this table, not the
separate `sum_intensity` analysis.

### Threshold width

Default method (`diameter_method = "threshold_width"`).

Half-max sets the cut at `baseline + 0.5 * (peak − baseline)`, using the
10th and 90th percentiles of the finite profile. Absolute mode uses
`threshold_value`. The left edge is the first index at or above the cut;
the right edge is the last. Diameter is the index difference. An edge that
lands on the first or last column is treated as missing and stored as NaN,
and the diameter is NaN with it. Edge strengths are NaN for this method.
This path does not run motion gating, even when `enable_motion_gating` is
true.

### Gradient edges

The profile's NaNs are filled by 1D linear interpolation (or zeros if
nothing is finite). It is then smoothed. `gradient_sigma <= 0` skips
smoothing. Otherwise the core uses `scipy.ndimage.gaussian_filter1d` with
`mode="nearest"`. If that import fails, it falls back to a truncated
Gaussian convolution of radius `round(3σ)`.

The derivative is `np.gradient` of the smoothed profile. The parameter
`gradient_kernel` must be `"central_diff"` and is not otherwise branched on.
Left edge is `argmax` of the derivative; right edge is `argmin`. Strengths
are `max(0, derivative)` at the left index and `max(0, −derivative)` at the
right. If the left index is not strictly before the right, both edges are
NaN and the flag is `gradient_invalid_order`. A strength below
`gradient_min_edge_strength` (default 0.02) flags the row and still keeps
the edges.

### Motion gating

Runs only when the method is `gradient_edges` and `enable_motion_gating`
is true (the default flag, but not the default method). Thresholds are in
microns and are divided by `µm` per pixel before comparison. Each sample
is compared with the previous stored center, which is the previous row
only when `stride` is 1.

In order: a left or right edge that moves more than `max_edge_shift_um`
is set to NaN; a diameter change above `max_diameter_change_um` clears
both edges; a center shift above `max_center_shift_um` clears both edges.
Center is the midpoint of the two edges. A check that already cleared an
edge can keep a later check from firing, because diameter and center need
both edges finite. Violations are sticky flags on that row. The raw
diameter column is updated to match the gated edges.

### Post-filter and summary

An odd median kernel (default 3, minimum 3) is applied to `diameter_px`.
Non-finite samples are left non-finite and are ignored inside the window
of their neighbors. The filtered series is stored as `diameter_px_filt`
and `diameter_um_filt`. `diameter_was_filtered` is true when both the raw
and filtered values are finite and not equal. Raw `diameter_px` is kept.

The summary uses `diameter_um_filt`. Mean and median are over finite
values. CV is `std / mean` (`ddof=0`) and is NaN when there are no finite
values or the mean is 0 or non-finite. QC summaries are the mean of
`qc_score` and the counts of the three violation columns.

### Row QC score

The score starts at 1 and subtracts fixed penalties, then clips to
`[0, 1]`. A flag subtracts once even if it was recorded twice.

| Flag | Penalty | Typical cause |
| --- | --- | --- |
| `low_contrast` | 0.55 | `peak − baseline` not finite or not positive |
| `missing_left_edge`, `missing_right_edge` | 0.25 each | Threshold run touches the first or last column |
| `gradient_invalid_order` | 0.35 | Rising-edge index is not left of the falling edge |
| `gradient_low_edge_strength` | 0.20 | Strength below the minimum, or below `0.2` times contrast |
| `saturation` | 0.10 | Dynamic range is 0, or the 1st/99th percentile sits in the outer 1% of the range |
| `double_peak` | 0.15 | Two or more interior local maxima at or above `baseline + 0.8 * contrast` |

`qc_edge_violation` is true for a missing edge, invalid gradient order,
low edge strength, or an empty profile. Motion-gating violations are
separate booleans and do not change `qc_score`.

### Parameters

The wrapper schema type-checks every field. The core then rejects an even
`window_rows_odd`, a non-positive stride, a negative sigma or motion
limit, an even or too-small post-filter kernel, a `gradient_kernel` other
than `central_diff`, and a non-finite absolute threshold. Oddness is not
expressed in the schema.

| Name | Type | Default | Applies when | Role |
| --- | --- | --- | --- | --- |
| `window_rows_odd` | int | 5 | both | Odd time window |
| `stride` | int | 1 | both | Step between centers |
| `binning_method` | enum | `mean` | both | `mean` or `median` |
| `polarity` | enum | `bright_on_dark` | both | `dark_on_bright` flips the profile |
| `diameter_method` | enum | `threshold_width` | always | `threshold_width` or `gradient_edges` |
| `post_filter_kernel_size` | int | 3 | always | Odd median kernel |
| `threshold_mode` | enum | `half_max` | threshold | `half_max` or `absolute` |
| `threshold_value` | float | 0 | threshold | Cut for absolute mode |
| `gradient_sigma` | float | 1.5 | gradient | Gaussian sigma in pixels |
| `gradient_kernel` | enum | `central_diff` | gradient | Required value; derivative is `np.gradient` |
| `gradient_min_edge_strength` | float | 0.02 | gradient | QC floor on derivative magnitude |
| `enable_motion_gating` | bool | true | gradient | Jump gating |
| `max_edge_shift_um` | float | 2 | gradient | Per-step edge jump |
| `max_diameter_change_um` | float | 2 | gradient | Per-step width jump |
| `max_center_shift_um` | float | 2 | gradient | Per-step center jump |

Execution options, not serialized: `use_threads` (default true) and
`max_workers` (`None` lets the executor choose). Threading is used when
there is more than one center. Chunk size is the constant 512.

Physical scale is `(seconds_per_line, um_per_pixel)` from the data
provider. Both must be strictly positive. There is no pixel-only fallback
in this core.

### Outputs

Summary keys match `summary_columns` after the usual run metadata:
`num_rows`, `diameter_um_mean`, `diameter_um_median`, `diameter_um_cv`,
`qc_score_mean`, and the three violation counts. The summary is flat.

The table always has the columns in `DIAMETER_TABLE_COLUMNS`: time and
center row; left/right edges in pixels and microns; raw and filtered
diameter in pixels and microns; `diameter_was_filtered`; `peak`,
`baseline`, `sum_intensity`; both edge strengths; `qc_score` and the three
violation flags. Coordinates are ROI-local. The crop origin is index 0.

Plot data uses `time_s` and prefers `diameter_um_filt` when that column
exists and has any finite value, otherwise `diameter_um`. The y label is
`"Diameter (um)"`. Rows with a missing time or diameter are dropped.

Overlay traces, when the edge columns have finite values, are
`diameter_left_edge` and `diameter_right_edge`. `x` is `time_s`, `y` is
the edge in microns.

### Engineering choices

- Two detectors share one table schema. Unused detector parameters are
  still validated and serialized, so a saved run records the gradient
  settings even when the method is threshold width. Switching method does
  not require inventing defaults.
- Motion gating and the low-strength flag do different jobs. Low strength
  keeps the edge and lowers `qc_score`. A jump that fails the gate removes
  the edge. The score does not include the jump flags; those are counts
  in the summary.
- The median filter is a second series, not a replacement. Downstream plot
  and summary prefer the filtered column; the raw column remains for
  inspection.
- Cancellation is polled between thread chunks (or between rows in the
  serial path) and translated from `DiameterCancelled` to
  `AnalysisCancelled`.
- Overlay traces are part of the analysis contract, in ROI-local physical
  units, so a viewer can draw edges without reading table column names
  beyond what this class already chose.

### Numerical behavior worth keeping

- Diameter is an index difference, `right − left`, not an inclusive pixel
  count. A span from index 10 through 20 is 10 pixels.
- End windows are shorter than `window_rows_odd`. The core does not pad
  them.
- Gradient low-strength and the contrast ratio `0.2` can both request the
  same flag. The score subtracts 0.20 once.
- Motion limits are compared in pixels after dividing microns by
  `um_per_pixel`. The same micron limit is a different pixel limit on a
  differently calibrated image.
- `qc_score` penalties can exceed 1 and are clipped at 0. They are a fixed
  schedule, not a probability.

### Docstring drift

- `gradient_kernel` is documented as the derivative kernel. The core
  requires the value `central_diff` and always calls `np.gradient`.
- Motion-limit descriptions say "per-frame". The code compares consecutive
  stored centers, so with `stride > 1` the limit is per step, not per row.
- `DiameterAnalysis.run` says the table columns depend on the method. The
  table always has the full `DIAMETER_TABLE_COLUMNS` set. Threshold mode
  fills edge strengths with NaN rather than omitting columns.
- The class docstring says diameter is reported in microns when the file
  provides calibration. The core always multiplies by `um_per_pixel` and
  rejects a non-positive scale.

## Sum intensity (`sum_intensity`)

Source: `sum_intensity_analysis/sum_intensity_core.py`,
`sum_intensity_analysis/sum_intensity_analysis.py`,
`sum_intensity_analysis/sum_intensity_features.py`,
`sum_intensity_analysis/sum_intensity_presets.py`.

Class `SumIntensityAnalysis`. `analysis_version = 1`. No `depends_on`.
`exclusive_group` is unset.

Peak detection here is similar to our other package, SanPy. SanPy itself
is outside this repository and is not catalogued in this file.

### Distillate

A kymograph ROI is reduced to a 1D intensity trace by summing each time
row, optionally smoothing that sum with a clipped rolling mean, and
dividing by the number of spatial pixels. A median filter and a
single-exponential bleach fit are optional. Delta-F over F0 is
`(trace − F0) / F0`, with F0 a percentile of the detrended trace or a
manual scalar. Onsets are rising crossings of a threshold, by default on
the time derivative of df/f0, then thinned by an onset-to-onset
refractory period. Each accepted onset is refined to a peak inside a
forward window, and the event is measured at fractional amplitudes
(widths, 10–90 rise, 90–10 decay, slopes, area, prominence). Failures of
a fit or of one feature are stored on the result. They do not abort the
run.

- Measurement problem. Turn a `(time, space)` ROI into a normalized
  intensity trace and a list of peaks with kinetic features.
- Estimator. Row-sum, df/f0, then 1D detection: threshold crossings,
  refractory rejection, peak search, and fractional-amplitude widths
  and kinetics.
- Engineering boundary. Numeric core on a plain array and a parameter
  dict. The wrapper serializes the detection schema. Event records live
  in the summary; the sample-by-sample traces live in the table. A
  feature schema documents the per-event measurements. Presets are copied
  parameter sets for callers; constructing the analysis with no params
  uses the schema defaults, which are not any one preset.

### Trace

Time is `index * seconds_per_line`. The spatial scale must be positive
and is not used.

`sum_intensity` is a rolling mean of the row sums. Radius 0 leaves the
row sum unchanged. The window is clipped at the ends of the trace, so
edge samples average fewer points. `norm_sum_intensity` divides by the
spatial width of the ROI.

The median filter (`scipy.ndimage.median_filter`, `mode="nearest"`) runs
when `filter_method` is `median`. An even kernel is incremented to the
next odd size and that change is recorded as a warning. Kernel size 1
or `filter_method="none"` copies the trace.

Bleach removal fits `a exp(−b t) + c` with `scipy.optimize.curve_fit`
(`maxfev=10000`). Guesses are `a = y0 − y_last`, `b = 1 / duration`,
`c = y_last`. The stored trace is `y − fit + fit[0]`, so the correction
is zero at the first sample. A trace shorter than 4 samples, or a
constant trace, skips the fit with a warning. A fit that raises is
recorded in `errors` and the filtered trace is kept.

F0 is the given percentile of the finite detrended samples (default the
20th) or `manual_f0_baseline`. A non-finite F0, or one smaller in
magnitude than `baseline_min_value` (default `1e-12`), is replaced by
that floor, sign preserved. `df_f_signal = (y − F0) / F0`.

### Detection

`detection_source` chooses which continuous trace is searched. The
default is `df_f_signal`. The choices are the row sum, the normalized
sum, the filtered sum, the detrended sum, and df/f0. The derivative used
for detection is `np.gradient` of that selected trace against time.
The column `d_df_f_signal` is always the derivative of df/f0, even when
detection uses a different source.

`derivative_threshold` (the default) thresholds that derivative.
`absolute_threshold` thresholds the selected trace itself. Positive
polarity keeps samples at or above the threshold. Negative polarity
keeps samples at or below `−abs(threshold)`. An onset is the first
sample of each run above threshold.

The refractory rule keeps an onset only when its index is greater than
the last kept onset plus `refractory_period_ms` converted to points
(`round(ms/1000 / seconds_per_line)`).

The peak is the max (positive) or min (negative) of the detection trace
from the onset through `peak_search_window_ms`. Amplitude is peak minus
onset value, or the reverse for negative polarity. A non-positive
amplitude is kept and marked `non_positive_amplitude`.

### Event measurements

Each measurement is an `EventFeature` with a
value and a status. A missing input fails that feature and leaves the
others intact.

The level for fraction `f` is `onset + f * (peak − onset)`. The left
crossing is the interpolated rising (or falling, for negative polarity)
crossing between onset and peak. The right crossing is the same search
forward from the peak, stopping at the next onset or at
`width_search_window_ms`, whichever comes first. Width is the index
difference and that difference times seconds per line. Default fractions
are 0.1, 0.2, 0.5, 0.8, and 0.9.

| Feature | Definition |
| --- | --- |
| `baseline_mean`, `baseline_std` | Mean and sample standard deviation (`ddof=1`) of the detection trace on `[onset − window, onset)` |
| `prominence` | Peak minus that baseline mean (sign flipped for negative peaks). Distinct from amplitude, which is relative to the onset sample |
| `rise_10_90_sec` | Time from the left 10% crossing to the left 90% crossing |
| `decay_90_10_sec` | Time from the right 90% crossing to the right 10% crossing |
| `decay_time_sec` | Same value and status as `decay_90_10_sec` |
| `max_rise_slope` | Max derivative from onset through the peak; min derivative when polarity is negative |
| `max_decay_slope` | Min derivative from the peak through the right 10% crossing; max when polarity is negative |
| `auc` | Trapezoidal integral, from the left 10% crossing to the right 10% crossing, of the detection trace above the onset value. Samples below the onset contribute 0 |

`SumIntensityFeatureSchema` is a second schema, for these outputs rather
than for inputs. Each entry has a name, unit, category (baseline,
amplitude, kinetics, slope, area), and a short algorithm string. Pool
peak columns are generated from that schema.

### Parameters

Schema defaults are what `SumIntensityAnalysis()` uses when the caller
does not pass `detection_params`. Presets are separate complete
dictionaries. They set `window_radius_points` to 0 (schema default 6)
and `derivative_threshold_per_sec` to 1 (schema default 3), and they
differ only in the three kinetic windows:

| Preset | Refractory | Peak search | Width search |
| --- | --- | --- | --- |
| `fast` | 10 ms | 50 ms | 150 ms |
| `medium` | 250 ms | 150 ms | 500 ms |
| `slow` | 500 ms | 250 ms | 750 ms |

The schema default for `width_search_window_ms` is 750, matching `slow`,
while `refractory_period_ms` and `peak_search_window_ms` match `fast`.
Preset display descriptions are empty strings. Callers receive a deep
copy.

The core repeats the range checks the schema does not express: radius
and refractory and baseline window at least 0, percentile in `[0, 100]`,
`baseline_min_value > 0`, manual F0 non-zero when that method is
selected, and search windows strictly positive. Level fractions must
lie in `(0, 1)`.

`methods` tags on the schema mix filter names (`median`), baseline
names (`percentile`, `manual`), and detection names. The core does not
read `methods`. It always receives the full dict and branches on
`filter_method`, `baseline_method`, and `detection_method` itself.

There is no execution-option setter. The wrapper checks cancellation
before the core and after it returns. The core does not poll.

### Outputs

The table is one row per time index: the five intensity stages, scalar
F0 repeated on every row, `df_f_signal`, `d_df_f_signal`, and boolean
onset and peak masks plus `peak_id`. That is the CSV.

The summary is flat run metadata plus `warnings`, `errors`, and
`peak_events`, a list of per-event JSON objects (indices, times,
amplitude, intervals, feature records, level crossings). Run `status`
is `ok`, `ok_with_warnings` when a warning or a non-ok event exists, or
`ok_with_errors` when the error list is non-empty. Mean and median peak
amplitude ignore missing amplitudes.

`summary_columns` includes `errors` but not `warnings` or `peak_events`.
Pool tables replace `errors` with `error_count` and `errors_text`, and
expose peaks through `get_pool_peak_rows`, which is not what the
sidecar stores.

The canonical plot is `time_sec` against `df_f_signal`, not the
detection source when those differ. There are no overlay traces.

### Engineering choices

- Image work stops at the row sum. Everything after that is 1D peak
  detection, with its own feature schema so the measurements are a
  documented result contract rather than unnamed dict keys.
- Detection source is a parameter, so onset finding can run on df/f0
  or on an earlier stage. The saved derivative column and the canonical
  plot stay on df/f0 either way.
- A failed exponential fit or a failed width does not fail the run.
  The step records a warning or an error string, or a per-feature
  status, and continues. That is a different QC style from heart rate,
  which returns a method status and may omit an estimate, and from
  diameter, which writes a numeric score.
- Presets and schema defaults are both public and they disagree. A CV
  description should say which surface a number came from.
- `um_per_pixel` is required and unused. Keeping the same
  `(seconds_per_line, um_per_pixel)` pair as the other kymograph
  analyses avoids a special-case provider call.

### Numerical behavior worth keeping

- Amplitude is relative to the onset sample. Prominence is relative to
  the mean of the preceding window. They answer different questions and
  both are stored.
- The right-hand search for a width stops at the next onset, so a close
  following event can mark a falling crossing as not found even when
  the width window is long.
- Area integrates only the part of the trace on the peak side of the
  onset value, between the 10% crossings.
- Negative polarity flips the threshold comparison, the peak search,
  and the sign of slopes and prominence. It does not change the trace
  pipeline before detection.
- Detrend and df/f0 still run when detection is aimed at the raw row
  sum. The summary always reports the F0 that built `df_f_signal`.

### Docstring drift

- The class docstring says peak detection uses
  `sum_intensity / image.shape[1]`. That is the normalization step.
  The default detection source is `df_f_signal`, and `detection_source`
  can select the un-normalized row sum.
- Built-in preset `description` fields are empty. The intended sentences
  are comments in `sum_intensity_presets.py`.
- Schema defaults and the three presets are easy to describe as one
  set of defaults. They are not.

## Docstring drift

Collected from the sections above, for a later docstring edit. No claim here
has been edited in source.

| Location | Code | Docstring currently says |
| --- | --- | --- |
| `analyze_radon_windows` | Step is `0.25 * window_width` (75% overlap) | "25 percent window overlap" |
| `estimate_heart_rate_global` Welch path | Long gaps are dropped by concatenating finite samples | Module overview mentions interpolation and band-pass only |
| `normalize_heart_rate_detection_params` | Any `edge_margin_hz < 0` is auto | Schema text singles out `-1.0` |
| `estimate_heart_rate_segment_series` | Each window also requires 256 finite samples | Documents the fraction gate only |
| `detrend_finite` | Mean removal | Name implies detrending; the one-line docstring matches the code |
| `gradient_kernel` | Always `np.gradient`; value must be `central_diff` | Described as the derivative kernel in use |
| Diameter motion-limit schema text | Compared between consecutive stored centers | "Per-frame" |
| `DiameterAnalysis.run` | Table always has `DIAMETER_TABLE_COLUMNS` | Columns depend on the detection method |
| `DiameterAnalysis` class docstring | Scale is required and always applied | Microns "when the source file provides physical calibration" |
| `SumIntensityAnalysis` class docstring | Default detection source is `df_f_signal`; source is selectable, including the raw row sum | Peak detection uses normalized intensity `sum / n_space` |
| `sum_intensity_presets.py` | `description` is `""` | Intended sentences exist only as comments |
| `RadonVelocityBatchStrategy` | Calls `set_execution_options` with `use_multiprocessing` and `processes` | Docstring says those arguments are stored and not applied |

## Event detection on signed Radon velocity

An explicit `event` run uses the selected channel and ROI's Radon time and
velocity arrays. It preserves manual `USER` intervals and replaces all other
types, including when the detector finds no candidates. Automatically
refreshing dependents after a Radon rerun only recalculates statistics.

At each sample time t, compare signed velocity in two adjacent windows of
width w (`window_sec`). Subtract the mean in [t − w, t) from the mean in
[t, t + w). Assign the difference to t. Averaging can suppress oscillations
and attenuate brief changes. Require at least two consecutive differences
of the same sign with magnitude at least `min_change_mm_s`. Positive runs
are rises and negative runs are falls. An increase from −2 to −1 mm/s
is a rise. Each interval spans the first through last qualifying timestamps.
Its duration measures time above threshold, which depends on the averaging
window and need not match the duration of a physiological transition.

Both windows must fit within the recording. Each mean ignores missing
Radon estimates (NaNs). If either window has no finite measurements, the
comparison is undefined and breaks the run. A rise or fall can span missing
samples, so the precise timing of a change within a gap is uncertain.
Gap reporting is independent and can overlap a rise or fall. Enabling
`detect_nan_gaps` reports a run when the time from its first to last NaN
is at least `min_nan_gap_sec`, including runs at either recording boundary.
A gap alone does not establish that blood flow stopped.

After accepting a rise or fall, skip any rise or fall starting less than
`refractory_sec` (default 1.0 s) after its last qualifying timestamp.
Skipped events and NaN gaps do not restart the timer. Set it to zero to
keep every qualifying velocity event.

Defaults are 0.2 s per window, a 0.35 mm/s threshold, gap reporting on,
and a 0.22 s minimum gap duration. The independent `pre_post_win_sec` setting
defaults to 1 s and affects statistics only.
