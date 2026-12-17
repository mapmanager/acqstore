"""Tests for file acceptance owned by ``experiment_metadata.accepted``.

Acceptance is read with ``get_metadata_section("experiment_metadata")`` and
edited with ``apply_metadata_patch("experiment_metadata", {"accepted": ...})``.
The file-list row exposes it as the derived ``accept`` column.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.metadata import EXPERIMENT_METADATA_SCHEMA
from acqstore.schema import ACQ_FILE_LIST_SCHEMA, ValueType

_SECTION = 'experiment_metadata'


def _write_tif(path: Path) -> None:
    tifffile.imwrite(path, np.zeros((10, 20), dtype=np.uint8))


def _accepted(acq: AcqImage) -> object:
    return acq.get_metadata_section(_SECTION).get_values()['accepted']


def _new_image(tmp_path: Path) -> AcqImage:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    return AcqImage(str(path))


def test_accepted_defaults_true_and_clean(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)

    assert _accepted(acq) is True
    assert acq.get_schema_row()['accept'] is True
    assert acq.is_dirty is False


def test_accept_api_is_removed_from_acq_image(tmp_path: Path) -> None:
    """Acceptance has one owner; AcqImage no longer has a parallel API."""
    acq = _new_image(tmp_path)

    for name in ('accept', 'set_accept', '_set_accept', '_accept', '_accept_dirty'):
        assert not hasattr(acq, name)


def test_same_value_patch_is_noop(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)

    acq.apply_metadata_patch(_SECTION, {'accepted': True})

    assert acq.is_dirty is False


def test_changed_value_marks_dirty_and_updates_row(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)

    acq.apply_metadata_patch(_SECTION, {'accepted': False})
    assert _accepted(acq) is False
    assert acq.get_schema_row()['accept'] is False
    assert acq.get_schema_row()['saved'] is False
    assert acq.is_dirty is True

    acq.apply_metadata_patch(_SECTION, {'accepted': True})
    assert _accepted(acq) is True
    assert acq.is_dirty is True


@pytest.mark.parametrize('value', [0, 1, 'false', 'True', None, 1.0])
def test_non_bool_patch_is_rejected_without_change(tmp_path: Path, value: object) -> None:
    acq = _new_image(tmp_path)

    with pytest.raises(ValueError, match='accepted'):
        acq.apply_metadata_patch(_SECTION, {'accepted': value})

    assert _accepted(acq) is True
    assert acq.is_dirty is False


def test_dirty_until_save_and_persisted_only_in_metadata(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)
    acq.apply_metadata_patch(_SECTION, {'accepted': False})

    acq.save()

    assert acq.is_dirty is False
    payload = json.loads(Path(acq.get_sidecar_json_path()).read_text(encoding='utf-8'))
    assert 'accepted' not in payload
    assert payload['experiment_metadata']['accepted'] is False


def test_rejected_file_reopens_clean(tmp_path: Path) -> None:
    source = _new_image(tmp_path)
    source.apply_metadata_patch(_SECTION, {'accepted': False})
    source.save()

    loaded = AcqImage(source.path)

    assert _accepted(loaded) is False
    assert loaded.get_schema_row()['accept'] is False
    assert loaded.is_dirty is False


def test_second_edit_after_save_is_tracked_and_persisted(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)
    acq.apply_metadata_patch(_SECTION, {'accepted': False})
    acq.save()

    acq.apply_metadata_patch(_SECTION, {'accepted': True})
    assert acq.is_dirty is True
    acq.save()

    assert acq.is_dirty is False
    assert _accepted(AcqImage(acq.path)) is True


def test_acceptance_is_independent_of_other_metadata(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)

    acq.apply_metadata_patch(_SECTION, {'note': 'motion artifact', 'accepted': False})

    values = acq.get_metadata_section(_SECTION).get_values()
    assert values['note'] == 'motion artifact'
    assert values['accepted'] is False


def test_schema_accept_column_is_editable_bool() -> None:
    fields = {field.name: field for field in ACQ_FILE_LIST_SCHEMA.fields}
    assert fields['accept'].editable is True
    assert fields['accept'].value_type.name == 'BOOL'


def _non_default_value(field_name: str) -> object:
    """Return a valid value that differs from the field's default.

    Args:
        field_name: Experiment metadata schema field name.

    Returns:
        A value of the field's declared type that is not its default.
    """
    field = {fs.name: fs for fs in EXPERIMENT_METADATA_SCHEMA.fields}[field_name]
    by_type = {
        ValueType.STR: 'edited',
        ValueType.INT: 3,
        ValueType.FLOAT: 1.5,
        ValueType.BOOL: not field.default_value,
    }
    return by_type[field.value_type]


@pytest.mark.parametrize('field_name', EXPERIMENT_METADATA_SCHEMA.field_names())
def test_every_experiment_metadata_edit_marks_image_dirty(tmp_path: Path, field_name: str) -> None:
    acq = _new_image(tmp_path)
    value = _non_default_value(field_name)

    acq.apply_metadata_patch(_SECTION, {field_name: value})

    assert acq.is_dirty is True
    acq.save()
    reloaded = AcqImage(acq.path)
    assert reloaded.get_metadata_section(_SECTION).get_values()[field_name] == value


def test_section_attribute_assignment_cannot_bypass_dirty_tracking(tmp_path: Path) -> None:
    acq = _new_image(tmp_path)
    section = acq.get_metadata_section(_SECTION)

    with pytest.raises(ValueError, match='frozen'):
        section.species = 'rat'

    assert acq.is_dirty is False
    assert section.species == ''
