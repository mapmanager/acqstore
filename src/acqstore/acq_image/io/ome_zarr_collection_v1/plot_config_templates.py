"""Collection v1 plot config templates for NicePool and Plotly.

Defaults live here; consumers load the declared JSON companions. Peak-event
overlay execution belongs to the viewer, not this producer.

``NICEPOOL_TEMPLATES`` are plot presets (``*.nicepool.json``).
"""

from typing import Any

NICEPOOL_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    'velocity': [
        {
            'name': 'Velocity Figure',
            'state': {
                'layout': '1x2',
                'plots': [
                    {
                        'plotType': 'swarm',
                        'yColumn': 'velocity_mean',
                        'groupColumn': 'treatment',
                        'useAbsoluteValue': True,
                        'showPlotlyToolbar': False,
                        'preFilters': {
                            'accept': True,
                            'roi_id': 1,
                        },
                    },
                    {
                        'plotType': 'swarm',
                        'yColumn': 'event_user_events',
                        'groupColumn': 'treatment',
                        'useAbsoluteValue': True,
                        'showMean': False,
                        'showPlotlyToolbar': False,
                        'preFilters': {
                            'accept': True,
                            'roi_id': 1,
                        },
                    },
                ],
            },
        },
        {
            'name': 'Heart Rate Analysis',
            'state': {
                'layout': '1x1',
                'plots': [
                    {
                        'plotType': 'scatter',
                        'xColumn': 'hr_lomb_bpm',
                        'yColumn': 'velocity_mean',
                        'colorColumn': 'hr_agreement_agree_ok',
                        'useAbsoluteValue': True,
                        'showPlotlyToolbar': False,
                        'preFilters': {
                            'accept': True,
                            'roi_id': 1,
                        },
                    },
                ],
            },
        },
    ],
    'event': [
        {
            'name': 'Event Default',
            'state': {
                'layout': '1x1',
                'plots': [
                    {
                        'plotType': 'swarm',
                        'yColumn': 'duration',
                        'groupColumn': 'treatment',
                        'showPlotlyToolbar': False,
                        'preFilters': {
                            'accept': True,
                            'roi_id': 1,
                            'event_type': 'user',
                        },
                    },
                ],
            },
        },
    ],
    'sum_intensity': [
        {
            'name': 'Diameter Default',
            'state': {
                'layout': '1x1',
                'plots': [
                    {
                        'plotType': 'scatter',
                        'xColumn': 'onset_time_sec',
                        'yColumn': 'peak_value',
                    },
                ],
            },
        },
    ],
}

PLOTLY_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    'radon_velocity': [
        {
            'id': 'velocity-over-time',
            'title': 'Velocity over time',
            'source': {'analysisName': 'radon_velocity', 'resource': 'table'},
            'data': {'xColumn': 'time_s', 'yColumn': 'velocity'},
            # Bare label: CloudScope-Web / signal-viewer appends unit as `Time (s)`.
            'presentation': {'xLinkGroup': 'time', 'xLabel': 'Time', 'yLabel': 'Velocity', 'seriesName': 'Velocity', 'mode': 'lines'},
        }
    ],
    'sum_intensity': [
        {
            'id': 'sum-intensity-over-time',
            'title': 'Sum intensity over time',
            'source': {'analysisName': 'sum_intensity', 'resource': 'table'},
            'data': {'xColumn': 'time_sec', 'yColumn': 'df_f_signal'},
            'presentation': {
                'xLinkGroup': 'time',
                'xLabel': 'Time',
                'yLabel': 'ΔF/F',
                'seriesName': 'Sum intensity ΔF/F',
                'mode': 'lines',
            },
            'overlays': [
                {
                    'id': 'detected-peaks',
                    'title': 'Detected peaks',
                    'source': {'summary': 'peak_events'},
                    'presentation': {'seriesName': 'Detected peaks', 'mode': 'markers', 'color': '#ffb44c', 'size': 8},
                }
            ],
        }
    ],
    'diameter': [
        {
            'id': 'diameter-over-time',
            'title': 'Diameter over time',
            'source': {'analysisName': 'diameter', 'resource': 'table'},
            'data': {'xColumn': 'time_s', 'yColumn': 'diameter_um_filt'},
            'presentation': {
                'xLinkGroup': 'time',
                'xLabel': 'Time',
                'yLabel': 'Diameter (um)',
                'seriesName': 'Diameter',
                'mode': 'lines',
            },
        }
    ],
}
