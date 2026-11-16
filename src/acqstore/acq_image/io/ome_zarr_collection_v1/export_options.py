"""Export-time policy for AcqStore OME-Zarr Collection v1.

Defaults preserve today's full export behavior. Dataset-specific presets (for
example Manning) pass an options instance into the collection exporter so
presentation and row/column reductions stay out of shared module defaults.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class CollectionV1ExportOptions:
    """Collection v1 export presentation and content policy.

    Args:
        hide_members_columns: Members-table catalog ``name`` values forced to
            ``visible: False``. Unknown names are ignored.
        event_types: When set, restrict exported event interval rows to these
            ``event_type`` values (per-image and pool), adjust event NicePool
            companions, and apply pool column reductions for the filtered
            publish. ``None`` keeps all event rows and the default schema.
        gui_config: Optional viewer presentation document written as
            ``acqstore/gui_config.json`` and linked from
            ``resources.gui_config``. ``None`` omits the companion. When set,
            the mapping must be schema-valid (``format`` / ``version`` required).
    """

    hide_members_columns: frozenset[str] = field(default_factory=frozenset)
    event_types: frozenset[str] | None = None
    gui_config: Mapping[str, Any] | None = None


# Manning / declan-stall CloudScope-Web layout (smoke-tested).
MANNING_VIEWER_GUI_CONFIG: Mapping[str, Any] = MappingProxyType(
    {
        'format': 'acqstore-viewer-gui-config',
        'version': 1,
        'page': {
            'collection_table_height_px': 130,
            'image_viewer_height_px': 280,
            'signal_plot_height_px': 320,
            'nicepool_open': True,
            'nicepool_width_px': 600,
        },
        'image_viewer': {
            'roi_chrome_enabled': False,
            'roi_toolbar_visible': False,
            'roi_editing_enabled': False,
        },
        'signal_viewer': {
            'legend_visible': False,
        },
    }
)

# Manning / declan-stall publish profile: hide redundant members columns and
# publish user-typed events only (Signal Viewer + NicePool consume the CSV).
MANNING_COLLECTION_V1_EXPORT_OPTIONS = CollectionV1ExportOptions(
    hide_members_columns=frozenset({'num_channels', 'num_rois', 'time'}),
    event_types=frozenset({'user'}),
    gui_config=MANNING_VIEWER_GUI_CONFIG,
)
