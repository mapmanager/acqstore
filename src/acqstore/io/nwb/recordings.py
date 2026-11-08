"""Standard intracellular NWB mappings independent of application models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class ElectrodeMetadata:
    """Explicit recording hardware and electrode description.

    Args:
        name: NWB electrode name.
        description: Intracellular electrode description.
        device_name: Recording device name.
        device_description: Recording device description.
        cell_id: Optional application-owned cell identifier.
    """

    name: str
    description: str
    device_name: str
    device_description: str
    cell_id: str | None = None


@dataclass(frozen=True)
class RecordingData:
    """Materialized regularly sampled intracellular response and command.

    Args:
        name: NWB response series name.
        mode: Current-clamp or voltage-clamp acquisition mode.
        response: Response samples in SI units, with NWB conversion and offset
            applied: volts for current clamp, amperes for voltage clamp.
        stimulus: Command samples in SI units, or None if absent.
        rate_hz: Regular sampling frequency in hertz.
        starting_time: First returned sample's session-relative time in seconds.
        electrode_name: NWB intracellular electrode name.
    """

    name: str
    mode: Literal['current_clamp', 'voltage_clamp']
    response: np.ndarray
    stimulus: np.ndarray | None
    rate_hz: float
    starting_time: float
    electrode_name: str


def add_recording(
    nwb: Any,
    *,
    name: str,
    mode: Literal['current_clamp', 'voltage_clamp'],
    response: np.ndarray,
    stimulus: np.ndarray | None,
    rate_hz: float,
    starting_time: float,
    electrode: ElectrodeMetadata,
) -> None:
    """Add a standard intracellular recording with SI-unit samples.

    Uses the same current/voltage clamp series and intracellular-recordings
    pairing as SanPy's exporter. Names must be unique. Existing electrode and
    device names may be reused only with identical descriptive metadata.

    Args:
        nwb: Destination NWBFile, internal to the shared implementation.
        name: Unique response series name; command uses ``name + '_stimulus'``.
        mode: Intracellular clamp mode.
        response: One-dimensional finite response samples in volts for current
            clamp or amperes for voltage clamp.
        stimulus: Optional same-length command in amperes for current clamp or
            volts for voltage clamp.
        rate_hz: Finite positive regular sampling frequency.
        starting_time: Finite session-relative first sample time in seconds.
        electrode: Explicit electrode and device metadata.

    Raises:
        ValueError: Names, samples, timing, or reused metadata are invalid.
    """
    from pynwb.icephys import (
        CurrentClampSeries,
        CurrentClampStimulusSeries,
        VoltageClampSeries,
        VoltageClampStimulusSeries,
    )

    if mode not in {'current_clamp', 'voltage_clamp'}:
        raise ValueError('Expected current_clamp or voltage_clamp')
    for value in (name, electrode.name, electrode.description, electrode.device_name, electrode.device_description):
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Recording and electrode metadata require nonempty strings')
    if not np.isfinite(rate_hz) or rate_hz <= 0 or not np.isfinite(starting_time):
        raise ValueError('Require a positive finite sample rate and finite starting time')
    response = np.asarray(response)
    stimulus = None if stimulus is None else np.asarray(stimulus)
    for array in (response, stimulus):
        if array is not None and (array.ndim != 1 or not len(array) or array.dtype.kind not in 'iuf' or not np.isfinite(array).all()):
            raise ValueError('Recording samples must be nonempty finite one-dimensional real arrays')
    if stimulus is not None and stimulus.shape != response.shape:
        raise ValueError('Response and stimulus lengths must match')
    stimulus_name = f'{name}_stimulus'
    if name in nwb.acquisition or stimulus_name in nwb.stimulus:
        raise ValueError(f'Recording name already exists: {name!r}')
    device = nwb.devices.get(electrode.device_name)
    if device is not None and device.description != electrode.device_description:
        raise ValueError('Existing device metadata differs')
    existing = nwb.icephys_electrodes.get(electrode.name)
    if existing is not None and (
        existing.description != electrode.description
        or existing.device.name != electrode.device_name
        or existing.cell_id != electrode.cell_id
    ):
        raise ValueError('Existing electrode metadata differs')
    if device is None:
        device = nwb.create_device(name=electrode.device_name, description=electrode.device_description)
    if existing is None:
        existing = nwb.create_icephys_electrode(
            name=electrode.name, description=electrode.description, device=device, cell_id=electrode.cell_id
        )
    current = mode == 'current_clamp'
    response_class = CurrentClampSeries if current else VoltageClampSeries
    stimulus_class = CurrentClampStimulusSeries if current else VoltageClampStimulusSeries
    common = dict(electrode=existing, rate=float(rate_hz), starting_time=float(starting_time))
    response_series = response_class(name=name, data=response, unit='volts' if current else 'amperes', **common)
    stimulus_series = (
        None if stimulus is None else stimulus_class(name=stimulus_name, data=stimulus, unit='amperes' if current else 'volts', **common)
    )
    nwb.add_intracellular_recording(electrode=existing, response=response_series, stimulus=stimulus_series)


def list_recordings(nwb: Any) -> list[str]:
    """List supported raw intracellular response series without reading samples.

    Args:
        nwb: Open source NWBFile.

    Returns:
        Sorted names of current-clamp and voltage-clamp response series.
    """
    from pynwb.icephys import CurrentClampSeries, VoltageClampSeries

    return sorted(name for name, series in nwb.acquisition.items() if isinstance(series, (CurrentClampSeries, VoltageClampSeries)))


def read_recording(nwb: Any, name: str, *, start: int = 0, stop: int | None = None) -> RecordingData:
    """Read a sample range using authoritative intracellular recording links.

    Import supports full-series, regularly sampled intracellular recording rows
    such as those produced by this API and SanPy. Unsupported timing and partial
    series references fail explicitly instead of being inferred.

    Args:
        nwb: Open source NWBFile.
        name: Response acquisition series name.
        start: Inclusive sample index.
        stop: Exclusive sample index, or end of series.

    Returns:
        Requested response and command samples with SI conversions applied.

    Raises:
        KeyError: The response series is absent.
        ValueError: Timing, references, units, or sample bounds are unsupported.
    """
    from pynwb.icephys import CurrentClampSeries, VoltageClampSeries

    response = nwb.acquisition[name]
    if not isinstance(response, (CurrentClampSeries, VoltageClampSeries)):
        raise ValueError('Expected a current-clamp or voltage-clamp response')
    if response.rate is None or response.starting_time is None or response.timestamps is not None:
        raise ValueError('Only regularly sampled responses are supported')
    if not np.isfinite(response.rate) or response.rate <= 0 or not np.isfinite(response.starting_time):
        raise ValueError('Response has invalid sampling rate or starting time')
    count = response.data.shape[0]
    stop = count if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= count:
        raise ValueError('Sample bounds must satisfy 0 <= start <= stop <= sample count')
    stimulus = None
    found = False
    recordings = nwb.intracellular_recordings
    if recordings is None:
        raise ValueError('Import requires intracellular-recordings pairing')
    for row in range(len(recordings)):
        reference = recordings.category_tables['responses']['response'][row]
        if reference.timeseries is not response:
            continue
        if found:
            raise ValueError('Multiple intracellular rows reference this response')
        found = True
        if reference.idx_start != 0 or reference.count != count:
            raise ValueError('Partial-series intracellular references are not supported')
        command = recordings.category_tables['stimuli']['stimulus'][row]
        if command.timeseries is not None and command.idx_start is not None and command.idx_start >= 0:
            stimulus = command.timeseries
            if command.idx_start != 0 or command.count != count:
                raise ValueError('Partial-series stimulus references are not supported')
    if not found:
        raise ValueError('Response has no intracellular-recordings row')
    current = isinstance(response, CurrentClampSeries)
    expected_response_unit = 'volts' if current else 'amperes'
    if response.unit != expected_response_unit:
        raise ValueError('Response has unexpected physical units')
    stimulus_values = None
    if stimulus is not None:
        from pynwb.icephys import CurrentClampStimulusSeries, VoltageClampStimulusSeries

        expected_class = CurrentClampStimulusSeries if current else VoltageClampStimulusSeries
        if (
            not isinstance(stimulus, expected_class)
            or stimulus.unit != ('amperes' if current else 'volts')
            or stimulus.rate != response.rate
            or stimulus.starting_time != response.starting_time
            or stimulus.timestamps is not None
            or stimulus.data.shape != response.data.shape
        ):
            raise ValueError('Stimulus type, units, or timing differs from response')
        stimulus_values = np.asarray(stimulus.data[start:stop]) * stimulus.conversion + stimulus.offset
    return RecordingData(
        name=name,
        mode='current_clamp' if current else 'voltage_clamp',
        response=np.asarray(response.data[start:stop]) * response.conversion + response.offset,
        stimulus=stimulus_values,
        rate_hz=float(response.rate),
        starting_time=float(response.starting_time) + start / response.rate,
        electrode_name=response.electrode.name,
    )
