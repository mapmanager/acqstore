"""Export-time policy for AcqStore OME-Zarr Collection v1.

Defaults preserve today's full export behavior. Dataset-specific presets (for
example Manning) pass an options instance into the collection exporter so
presentation and row/column reductions stay out of shared module defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
    """

    hide_members_columns: frozenset[str] = field(default_factory=frozenset)
    event_types: frozenset[str] | None = None


# Manning / declan-stall publish profile: hide redundant members columns and
# publish user-typed events only (Signal Viewer + NicePool consume the CSV).
MANNING_COLLECTION_V1_EXPORT_OPTIONS = CollectionV1ExportOptions(
    hide_members_columns=frozenset({'num_channels', 'num_rois', 'time'}),
    event_types=frozenset({'user'}),
)
