"""Metadata sections exposed by ``AcqImage`` for schema-driven editing.

Main entry points:

- :class:`ExperimentMetadata`: strict pydantic model of user-provided
  experimental metadata; :data:`EXPERIMENT_METADATA_SCHEMA` is derived from it.
- :class:`ImageHeaderMetadata`: editable view of image header calibration.
- :class:`ReferenceImageMetadata`: read-only view of reference-image metadata.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields, replace
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import pandas as pd
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

from acqstore.acq_image.file_loaders.base_file_loader import ImageHeader, ReferenceImage
from acqstore.schema import (
    FieldSchema,
    SchemaDefinition,
    ValueType,
    metadata_field,
    schema_definition_from_model,
    validate_patch_for_schema,
    validate_values_for_schema,
)
from acqstore.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FieldMetadata:
    """Structured metadata for form field definitions.

    Provides type-safe field metadata to avoid typos in metadata dictionaries.
    Used by GUI forms to configure field visibility, editability, and layout.

    Attributes:
        editable: Whether the field can be edited by the user.
        label: Display label for the field.
        widget_type: Type of widget to use (e.g., "text", "number").
        grid_span: Number of grid columns this field spans.
        visible: Whether the field should be visible in forms.
        description: Human-readable description of the field for documentation.
    """

    editable: bool = True
    label: str = ""
    widget_type: str = "text"
    grid_span: int = 1
    visible: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for use in field(metadata=...).

        Returns:
            Dictionary containing all field metadata attributes
        """
        result = {
            "editable": self.editable,
            "label": self.label,
            "widget_type": self.widget_type,
            "grid_span": self.grid_span,
            "visible": self.visible,
            "description": self.description,
        }
        return result


def field_metadata(
    editable: bool = True,
    label: str = "",
    widget_type: str = "text",
    grid_span: int = 1,
    visible: bool = True,
    description: str = "",
) -> dict[str, Any]:
    """Create field metadata dictionary.

    Convenience function that creates a FieldMetadata instance and converts
    it to a dictionary suitable for use in dataclass field metadata.

    Args:
        editable: Whether the field can be edited by the user.
        label: Display label for the field.
        widget_type: Type of widget to use (e.g., "text", "number").
        grid_span: Number of grid columns this field spans.
        visible: Whether the field should be visible in forms.
        description: Human-readable description of the field for documentation.

    Returns:
        Dictionary containing field metadata attributes.
    """
    return FieldMetadata(
        editable=editable,
        label=label,
        widget_type=widget_type,
        grid_span=grid_span,
        visible=visible,
        description=description,
    ).to_dict()


def generate_schema_docs(schema: SchemaDefinition, print_markdown: bool = True) -> pd.DataFrame:
    """Generate documentation DataFrame from a SchemaDefinition.
    Args:
        schema: Semantic schema to document.
        print_markdown: If True, print markdown table to console.
    Returns:
        DataFrame with schema field documentation.
    """
    rows: list[dict[str, object]] = []
    for fs in schema.fields:
        rows.append(
            {
                'name': fs.name,
                'display_name': fs.display_name or fs.name,
                'value_type': fs.value_type.value,
                'default_value': repr(fs.default_value),
                'editable': fs.editable,
                'group': fs.group or '',
                'description': fs.description or '',
            }
        )
    df = pd.DataFrame(
        rows,
        columns=['name', 'display_name', 'value_type', 'default_value', 'editable', 'group', 'description'],
    )
    if print_markdown:
        try:
            print(f'\n## {schema.schema_id} (v{schema.version})\n')
            print(df.to_markdown(index=False))
            print()
        except ImportError as exc:
            print(df.to_string(index=False))
            print("\nNote: Install 'tabulate' for markdown table format")
            print(f'  -->> e:{exc}')
            print()
    return df
    
def _generateDocs(dc: type, print_markdown: bool = True) -> pd.DataFrame:
    """Generate documentation DataFrame from a dataclass.

    Extracts field information from a dataclass including name, display name,
    default value, and description. Optionally prints a markdown table to console.

    Args:
        dc: The dataclass type to document.
        print_markdown: If True, print markdown table to console. Defaults to True.

    Returns:
        pandas DataFrame with columns: name, display_name, default_value, description.
    """
    rows = []
    for field_obj in fields(dc):
        # Get metadata
        meta = field_obj.metadata
        
        # Extract field information
        name = field_obj.name
        display_name = meta.get("label", "") or name
        description = meta.get("description", "")
        
        # Handle default value
        if field_obj.default is not MISSING:
            # Regular default value
            default_value = field_obj.default
        elif field_obj.default_factory is not MISSING:
            # default_factory case
            factory_name = getattr(field_obj.default_factory, '__name__', 'callable')
            default_value = f"<factory: {factory_name}>"
        else:
            # No default (required field)
            default_value = "<required>"
        
        # Convert default to string representation
        if default_value is None:
            default_str = "None"
        elif isinstance(default_value, str):
            default_str = f'"{default_value}"'
        else:
            default_str = str(default_value)
        
        rows.append({
            "name": name,
            "display_name": display_name,
            "default_value": default_str,
            "description": description,
        })
    
    df = pd.DataFrame(rows)
    
    if print_markdown:
        try:
            # Try using pandas to_markdown (requires tabulate)
            print(f"\n## {dc.__name__}\n")
            print(df.to_markdown(index=False))
            print()
        except (ImportError) as e:
            # Fallback if tabulate is not available
            # print(f"\n## {dc.__name__}\n")
            print(df.to_string(index=False))
            print("\nNote: Install 'tabulate' for markdown table format")
            print(f"  -->> e:{e}")
            print()
    
    return df


class ExperimentMetadata(BaseModel):
    """User-provided experimental metadata for one acquisition file.

    This pydantic model is the single source of truth for the
    ``experiment_metadata`` section: :data:`EXPERIMENT_METADATA_SCHEMA` is
    derived from its fields, and sidecar JSON is its ``model_dump``.

    Validation is strict: values must already have the declared type (an
    ``int`` is accepted for a ``float`` field). Strings are whitespace-stripped.
    Clear a string with ``''`` and a numeric field with ``None``. Unknown keys
    are rejected. Loose external input (for example KymFlow v1 metadata) must be
    converted at its own import boundary before reaching this model.

    Edits go through :meth:`update_values`, which validates the whole patch
    before applying any of it and tracks dirty state. Direct attribute
    assignment is type-validated but bypasses dirty tracking.

    Attributes:
        accepted: User's decision to include this acquisition file in
            downstream analysis. Defaults to ``True``. Independent of ROI
            selection, per-event acceptance, and automated QC.
        species: Animal species (e.g., "mouse", "rat").
        sex: Biological sex or experimental sex label.
        genotype: Genotype or strain label.
        age: Animal age label (e.g., "P30", "8 weeks").
        region: Brain region or anatomical location.
        cell_type: Type of cell or vessel being imaged.
        depth: Imaging depth in micrometers, or ``None`` when unknown.
        branch_order: Branch order for vascular structures, or ``None``.
        direction: Flow direction or vessel orientation.
        condition: Experimental condition or treatment.
        condition2: Second condition field.
        treatment: Treatment applied.
        treatment2: Second treatment field.
        date: User-editable date (e.g., experiment date).
        note: Free-form notes or comments.
    """

    model_config = ConfigDict(
        strict=True,
        extra='forbid',
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    metadata_section_id: ClassVar[str] = 'experiment_metadata'
    display_section_title: ClassVar[str] = 'Experiment Metadata'

    # Declaration order is schema order (UI order) for EXPERIMENT_METADATA_SCHEMA.
    # ``accepted`` comes first and has no group, so UIs show it at the top
    # without a group header while the other groups keep their order.
    accepted: bool = metadata_field(
        True,
        display_name='Accepted',
        description=(
            "User's decision to include this acquisition file in downstream analysis."
        ),
        group=None,
    )
    species: str = metadata_field(
        '', display_name='Species', description='Animal species (e.g., mouse, rat).', group='Animal'
    )
    sex: str = metadata_field(
        '', display_name='Sex', description='Biological sex or experimental sex label.', group='Animal'
    )
    genotype: str = metadata_field(
        '', display_name='Genotype', description='Genotype or strain label.', group='Animal'
    )
    age: str = metadata_field(
        '', display_name='Age', description='Animal age label (e.g., P30, 8 weeks).', group='Animal'
    )
    region: str = metadata_field(
        '', display_name='Region', description='Brain region or anatomical location.', group='Sample'
    )
    cell_type: str = metadata_field(
        '', display_name='Cell type', description='Type of cell or vessel being imaged.', group='Sample'
    )
    depth: float | None = metadata_field(
        None, display_name='Depth', description='Imaging depth in micrometers.', group='Sample'
    )
    branch_order: int | None = metadata_field(
        None, display_name='Branch order', description='Branch order for vascular structures.', group='Sample'
    )
    direction: str = metadata_field(
        '', display_name='Direction', description='Flow direction or vessel orientation.', group='Sample'
    )
    condition: str = metadata_field(
        '', display_name='Condition', description='Experimental condition or treatment.', group='Experiment'
    )
    condition2: str = metadata_field(
        '', display_name='Condition 2', description='Second condition field.', group='Experiment'
    )
    treatment: str = metadata_field(
        '', display_name='Treatment', description='Treatment applied.', group='Experiment'
    )
    treatment2: str = metadata_field(
        '', display_name='Treatment 2', description='Second treatment field.', group='Experiment'
    )
    date: str = metadata_field(
        '', display_name='Date', description='User-editable date (e.g., experiment date).', group='Experiment'
    )
    note: str = metadata_field(
        '', display_name='Note', description='Free-form notes or comments.', group='Notes'
    )

    _is_dirty: bool = PrivateAttr(default=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> ExperimentMetadata:
        """Create a clean instance from a persisted dictionary.

        Missing fields take their defaults. Values are validated strictly.

        Args:
            payload: Mapping of field values, or ``None`` for all defaults.

        Returns:
            Validated ``ExperimentMetadata`` with a clean dirty flag.

        Raises:
            ValueError: If a key is unknown or a value has the wrong type. The
                message names the offending field.
        """
        try:
            return cls.model_validate(dict(payload or {}))
        except ValidationError as exc:
            raise ValueError(_format_validation_error(exc)) from exc

    def to_dict(self) -> dict[str, Any]:
        """Return all field values as a JSON-serializable dictionary.

        Private state such as the dirty flag is excluded.

        Returns:
            Mapping from field name to value.
        """
        return self.model_dump()

    def is_dirty(self) -> bool:
        """Return whether metadata was edited since the last :meth:`set_clean`."""
        return self._is_dirty

    def set_clean(self) -> None:
        """Reset the dirty flag after persisting metadata changes."""
        self._is_dirty = False

    def get_schema(self) -> SchemaDefinition:
        """Return the semantic schema for this metadata section."""
        return EXPERIMENT_METADATA_SCHEMA

    def get_values(self) -> dict[str, object]:
        """Return values keyed by schema field name.

        Returns:
            Mapping covering every field of :meth:`get_schema`.
        """
        values: dict[str, object] = self.model_dump()
        validate_values_for_schema(self.get_schema(), values)
        return values

    def update_values(self, patch: Mapping[str, object]) -> None:
        """Apply an edit patch atomically to editable fields.

        The merged result is validated before any field changes, so a failing
        patch leaves both values and dirty state untouched. The instance is
        marked dirty only when at least one value actually changes.

        Args:
            patch: Mapping from schema field names to new values.

        Raises:
            KeyError: If a patch key is not declared by the schema.
            ValueError: If a patch targets a non-editable field, or a value has
                the wrong type.
        """
        validate_patch_for_schema(self.get_schema(), patch)
        candidate = self.from_dict({**self.to_dict(), **patch})
        changed = False
        for name in patch:
            new_value = getattr(candidate, name)
            if getattr(self, name) != new_value:
                # Already validated as part of ``candidate``; this assignment
                # re-validates the same value and cannot fail.
                setattr(self, name, new_value)
                changed = True
        if changed:
            self._is_dirty = True


def _format_validation_error(exc: ValidationError) -> str:
    """Format a pydantic error as an ``experiment_metadata`` field message.

    Args:
        exc: Validation error raised by :class:`ExperimentMetadata`.

    Returns:
        One line per error, each naming the field and the reason.
    """
    parts = []
    for error in exc.errors():
        location = '.'.join(str(item) for item in error['loc']) or '<root>'
        parts.append(
            f"Invalid experiment_metadata field {location!r}: {error['msg']} "
            f"(got {error.get('input')!r})"
        )
    return '; '.join(parts)


EXPERIMENT_METADATA_SCHEMA: SchemaDefinition = schema_definition_from_model(
    ExperimentMetadata,
    schema_id='experiment_metadata',
    version=2,
)
"""Semantic schema for :class:`ExperimentMetadata`, derived from its fields."""


IMAGE_HEADER_METADATA_SCHEMA = SchemaDefinition(
    schema_id='acq_image_header',
    version=1,
    fields=(
        FieldSchema(
            name='shape', display_name='Shape', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='dims', display_name='Dims', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='sizes', display_name='Sizes', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='dtype', display_name='DType', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='num_channels',
            display_name='Channels',
            value_type=ValueType.INT,
            default_value=0,
            editable=False,
            group='Header',
        ),
        FieldSchema(
            name='num_scenes',
            display_name='Scenes',
            value_type=ValueType.INT,
            default_value=0,
            editable=False,
            visible=False,
            group='Header',
        ),
        FieldSchema(
            name='date', display_name='Date', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='time', display_name='Time', value_type=ValueType.STR, default_value='', editable=False, group='Header'
        ),
        FieldSchema(
            name='physical_unit_y',
            display_name='Physical Unit Y',
            value_type=ValueType.FLOAT,
            default_value=1.0,
            editable=True,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_unit_x',
            display_name='Physical Unit X',
            value_type=ValueType.FLOAT,
            default_value=1.0,
            editable=True,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_label_y',
            display_name='Physical Label Y',
            value_type=ValueType.STR,
            default_value='Pixels',
            editable=True,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_label_x',
            display_name='Physical Label X',
            value_type=ValueType.STR,
            default_value='Pixels',
            editable=True,
            group='Calibration',
        ),
    ),
)


class ImageHeaderMetadata:
    """Schema-driven metadata adapter for ``ImageHeader``.

    Exposes loader header details as read-only schema fields, while allowing
    editing of Y/X physical unit and label calibration.
    """

    metadata_section_id: ClassVar[str] = 'acq_image_header'
    display_section_title: ClassVar[str] = 'Image Header'

    def __init__(self, image_header: ImageHeader, apply_header: Callable[[ImageHeader], None]) -> None:
        """Construct adapter around a snapshot header.

        The header is normalized with
        :meth:`ImageHeader.with_coerced_physical_calibration` so displayed values
        match loader/header defaults rather than ad hoc coercion in this layer.

        Args:
            image_header: Current ``ImageHeader`` (typically from a file loader).
            apply_header: Callback invoked after calibration edits; must persist
                the header on the backing loader (for example
                :meth:`BaseFileLoader.replace_header`).
        """
        self._header = image_header.with_coerced_physical_calibration()
        self._apply_header = apply_header
        self._is_dirty = False

    def is_dirty(self) -> bool:
        """Return whether metadata was edited since last ``set_clean``."""
        return self._is_dirty

    def set_clean(self) -> None:
        """Reset dirty flag after persisting metadata changes."""
        self._is_dirty = False

    def get_schema(self) -> SchemaDefinition:
        """Return schema for the header metadata section."""
        return IMAGE_HEADER_METADATA_SCHEMA

    def _dim_index(self, dim: str) -> int:
        if dim not in self._header.dims:
            raise ValueError(f'Image header missing required {dim!r} dim: {self._header.dims!r}')
        return self._header.dims.index(dim)

    def _header_unit(self, dim: str) -> float:
        idx = self._dim_index(dim)
        return float(self._header.physical_units[idx])

    def _header_label(self, dim: str) -> str:
        idx = self._dim_index(dim)
        return str(self._header.physical_units_labels[idx])

    def get_values(self) -> dict[str, object]:
        """Return header values keyed by schema field names."""
        values: dict[str, object] = {
            'shape': str(self._header.shape),
            'dims': str(self._header.dims),
            'sizes': str(self._header.sizes),
            'dtype': str(self._header.dtype),
            'num_channels': int(self._header.num_channels),
            'num_scenes': int(self._header.num_scenes),
            'date': str(self._header.date),
            'time': str(self._header.time),
            'physical_unit_y': self._header_unit('Y'),
            'physical_unit_x': self._header_unit('X'),
            'physical_label_y': self._header_label('Y'),
            'physical_label_x': self._header_label('X'),
        }
        validate_values_for_schema(self.get_schema(), values)
        return values

    @classmethod
    def editable_field_names(cls) -> frozenset[str]:
        """Return schema field names that may be hydrated from a sidecar patch."""
        return frozenset(
            field.name for field in IMAGE_HEADER_METADATA_SCHEMA.fields if field.editable
        )

    @classmethod
    def editable_patch_from_sidecar(cls, raw: Mapping[str, object]) -> dict[str, object]:
        """Return editable calibration keys present in one sidecar header dict.

        Non-editable and unknown keys are ignored so file-derived structural
        header fields remain authoritative on load.

        Args:
            raw: ``image_header_metadata`` object from an AcqImage sidecar.

        Returns:
            Patch suitable for :meth:`update_values` (may be empty).
        """
        editable = cls.editable_field_names()
        return {name: raw[name] for name in raw if name in editable}

    def apply_sidecar_calibration(self, raw: Mapping[str, object]) -> None:
        """Apply editable calibration from sidecar without marking the section dirty.

        Args:
            raw: ``image_header_metadata`` object from an AcqImage sidecar.

        Raises:
            ValueError: If ``raw`` contains invalid editable calibration values.
        """
        patch = self.editable_patch_from_sidecar(raw)
        if not patch:
            return
        self.update_values(patch)
        self.set_clean()

    def update_values(self, patch: dict[str, object]) -> None:
        """Apply editable calibration patch and write back to loader header.

        Editable keys are ``physical_unit_y``, ``physical_unit_x``,
        ``physical_label_y``, and ``physical_label_x``. Always set units and
        labels together when correcting calibration; incorrect X/Y spacing
        produces incorrect quantitative analysis.

        Args:
            patch: Partial mapping of editable header fields.

        Raises:
            ValueError: If units are not finite and ``> 0``, or if the patch
                fails schema validation.
        """
        schema = self.get_schema()
        validate_patch_for_schema(schema, patch)
        if not patch:
            return
        current = self.get_values()
        merged = dict(current)
        merged.update(patch)
        unit_y = float(merged['physical_unit_y'])  # raises on invalid
        unit_x = float(merged['physical_unit_x'])
        if unit_y <= 0 or unit_x <= 0:
            raise ValueError('physical_unit_y and physical_unit_x must be > 0')
        label_y = '' if merged['physical_label_y'] is None else str(merged['physical_label_y'])
        label_x = '' if merged['physical_label_x'] is None else str(merged['physical_label_x'])

        units = list(self._header.physical_units)
        labels = list(self._header.physical_units_labels)
        y_idx = self._dim_index('Y')
        x_idx = self._dim_index('X')
        changed = False
        if float(units[y_idx]) != unit_y:
            units[y_idx] = unit_y
            changed = True
        if float(units[x_idx]) != unit_x:
            units[x_idx] = unit_x
            changed = True
        if str(labels[y_idx]) != label_y:
            labels[y_idx] = label_y
            changed = True
        if str(labels[x_idx]) != label_x:
            labels[x_idx] = label_x
            changed = True
        if not changed:
            return

        self._header = replace(
            self._header,
            physical_units=tuple(units),
            physical_units_labels=tuple(labels),
        )
        self._apply_header(self._header)
        self._is_dirty = True


def _normalize_reference_physical_label(label: str) -> str:
    """Return a stable physical-unit label for reference-image metadata."""
    normalized = label.strip().lower()
    if normalized in ('micrometer', 'µm', 'um'):
        return 'um'
    return label


REFERENCE_IMAGE_METADATA_SCHEMA = SchemaDefinition(
    schema_id='reference_image_metadata',
    version=2,
    fields=(
        FieldSchema(
            name='shape',
            display_name='Shape',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            group='Reference',
        ),
        FieldSchema(
            name='dims',
            display_name='Dims',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            group='Reference',
        ),
        FieldSchema(
            name='sizes',
            display_name='Sizes',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            group='Reference',
        ),
        FieldSchema(
            name='dtype',
            display_name='DType',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            group='Reference',
        ),
        FieldSchema(
            name='num_channels',
            display_name='Channels',
            value_type=ValueType.INT,
            default_value=0,
            editable=False,
            group='Reference',
        ),
        FieldSchema(
            name='physical_unit_y',
            display_name='Physical Unit Y',
            value_type=ValueType.FLOAT,
            default_value=1.0,
            editable=False,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_unit_x',
            display_name='Physical Unit X',
            value_type=ValueType.FLOAT,
            default_value=1.0,
            editable=False,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_label_y',
            display_name='Physical Label Y',
            value_type=ValueType.STR,
            default_value='um',
            editable=False,
            group='Calibration',
        ),
        FieldSchema(
            name='physical_label_x',
            display_name='Physical Label X',
            value_type=ValueType.STR,
            default_value='um',
            editable=False,
            group='Calibration',
        ),
        FieldSchema(
            name='has_scan_path',
            display_name='Has Scan Path',
            value_type=ValueType.BOOL,
            default_value=False,
            editable=False,
            group='Scan path',
        ),
        FieldSchema(
            name='scan_path_num_points',
            display_name='Scan Path Points',
            value_type=ValueType.INT,
            default_value=0,
            editable=False,
            group='Scan path',
        ),
        FieldSchema(
            name='line_roi',
            display_name='Line ROI',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            group='Scan path',
        ),
        FieldSchema(
            name='scan_path_x_pixels',
            display_name='Scan Path X (px)',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            visible=False,
            group='Scan path',
        ),
        FieldSchema(
            name='scan_path_y_pixels',
            display_name='Scan Path Y (px)',
            value_type=ValueType.STR,
            default_value='',
            editable=False,
            visible=False,
            group='Scan path',
        ),
    ),
)


class ReferenceImageMetadata:
    """Schema-driven metadata adapter for a reference/overview image snapshot."""

    metadata_section_id: ClassVar[str] = 'reference_image_metadata'
    display_section_title: ClassVar[str] = 'Reference Image'

    def __init__(self, reference_image: ReferenceImage) -> None:
        """Construct adapter around one frozen :class:`ReferenceImage`.

        Args:
            reference_image: Reference snapshot from the backing file loader.
        """
        self._reference_image = reference_image
        self._is_dirty = False

    @classmethod
    def from_reference_image(cls, reference_image: ReferenceImage) -> ReferenceImageMetadata:
        """Build metadata from one loader reference snapshot.

        Args:
            reference_image: Frozen reference image from a file loader.

        Returns:
            Metadata adapter for the reference image.
        """
        return cls(reference_image)

    def is_dirty(self) -> bool:
        """Return whether metadata was edited since last ``set_clean``."""
        return self._is_dirty

    def set_clean(self) -> None:
        """Reset dirty flag after persisting metadata changes."""
        self._is_dirty = False

    def get_schema(self) -> SchemaDefinition:
        """Return schema for the reference-image metadata section."""
        return REFERENCE_IMAGE_METADATA_SCHEMA

    def _scale_for_dim(self, dim: str) -> float:
        mapping = dict(self._reference_image.coord_scales)
        value = mapping.get(dim)
        if value is None:
            return 1.0
        scale = float(value)
        if scale <= 0.0:
            return 1.0
        return scale

    def _label_for_dim(self, dim: str) -> str:
        unit = dict(self._reference_image.coord_units).get(dim)
        if unit:
            return _normalize_reference_physical_label(str(unit))
        return 'um'

    def _scan_path_values(self) -> dict[str, object]:
        """Return scan-path summary and coordinate lists for metadata export."""
        line_roi = self._reference_image.get_line_roi()
        line_roi_str = '' if line_roi is None else str(tuple(float(v) for v in line_roi))
        if not self._reference_image.has_scan_path():
            return {
                'has_scan_path': False,
                'scan_path_num_points': 0,
                'line_roi': line_roi_str,
                'scan_path_x_pixels': [],
                'scan_path_y_pixels': [],
            }
        scan_path_plot = self._reference_image.get_scan_path_plot()
        if scan_path_plot is None:
            return {
                'has_scan_path': False,
                'scan_path_num_points': 0,
                'line_roi': line_roi_str,
                'scan_path_x_pixels': [],
                'scan_path_y_pixels': [],
            }
        x_pixels, y_pixels = scan_path_plot
        return {
            'has_scan_path': True,
            'scan_path_num_points': int(len(x_pixels)),
            'line_roi': line_roi_str,
            'scan_path_x_pixels': [float(value) for value in x_pixels],
            'scan_path_y_pixels': [float(value) for value in y_pixels],
        }

    def get_values(self) -> dict[str, object]:
        """Return reference-image values keyed by schema field names."""
        plane = self._reference_image.get_plane(channel=0)
        y_size, x_size = (int(plane.array.shape[0]), int(plane.array.shape[1]))
        dims = ('Y', 'X')
        sizes = {'Y': y_size, 'X': x_size}
        values: dict[str, object] = {
            'shape': str((y_size, x_size)),
            'dims': str(dims),
            'sizes': str(sizes),
            'dtype': str(self._reference_image.array.dtype),
            'num_channels': int(self._reference_image.num_channels),
            'physical_unit_y': self._scale_for_dim('Y'),
            'physical_unit_x': self._scale_for_dim('X'),
            'physical_label_y': self._label_for_dim('Y'),
            'physical_label_x': self._label_for_dim('X'),
        }
        values.update(self._scan_path_values())
        validate_values_for_schema(self.get_schema(), values)
        return values

    def apply_sidecar_calibration(self, raw: Mapping[str, object]) -> None:
        """No-op for v1: reference metadata fields are file-derived and read-only.

        Args:
            raw: ``reference_image_metadata`` object from an AcqImage sidecar.
        """
        _ = raw

    def update_values(self, patch: dict[str, object]) -> None:
        """Reject edits because reference metadata is read-only in v1.

        Args:
            patch: Field patch for this section.

        Raises:
            ValueError: If ``patch`` contains any keys.
        """
        validate_patch_for_schema(self.get_schema(), patch)
        if patch:
            raise ValueError('reference_image_metadata fields are read-only')


