"""Tests for AcqImage public accept API and dirty tracking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from acqstore.acq_image.acq_image import AcqImage
from acqstore.schema import ACQ_FILE_LIST_SCHEMA


def _write_tif(path: Path) -> None:
    tifffile.imwrite(path, np.zeros((10, 20), dtype=np.uint8))


def test_accept_getter_defaults_true(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    acq = AcqImage(str(path))
    assert acq.accept is True
    assert acq.is_dirty is False


def test_set_accept_round_trip_and_noop(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    acq = AcqImage(str(path))

    acq.set_accept(False)
    assert acq.accept is False
    assert acq.is_dirty is True

    acq.set_accept(False)
    assert acq.accept is False
    assert acq.is_dirty is True

    acq.set_accept(True)
    assert acq.accept is True
    assert acq.is_dirty is True


def test_set_accept_same_as_default_does_not_dirty(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    acq = AcqImage(str(path))
    assert acq.accept is True

    acq.set_accept(True)
    assert acq.is_dirty is False


def test_set_accept_rejects_non_bool(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    acq = AcqImage(str(path))

    with pytest.raises(TypeError, match='accept must be bool'):
        acq.set_accept(0)  # type: ignore[arg-type]


def test_set_accept_dirty_cleared_by_save_and_persists(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    acq = AcqImage(str(path))
    acq.set_accept(False)
    assert acq.is_dirty is True

    acq.save()
    assert acq.is_dirty is False
    assert acq.accept is False

    sidecar = Path(acq.get_sidecar_json_path())
    payload = json.loads(sidecar.read_text(encoding='utf-8'))
    assert payload['accepted'] is False

    loaded = AcqImage(str(path))
    assert loaded.accept is False
    assert loaded.is_dirty is False


def test_load_sidecar_accepted_false_is_not_dirty(tmp_path: Path) -> None:
    path = tmp_path / 'sample.tif'
    _write_tif(path)
    source = AcqImage(str(path))
    source.set_accept(False)
    source.save()

    loaded = AcqImage(str(path))
    assert loaded.accept is False
    assert loaded.is_dirty is False
    assert loaded.get_schema_row()['accept'] is False


def test_schema_accept_is_editable() -> None:
    fields = {field.name: field for field in ACQ_FILE_LIST_SCHEMA.fields}
    assert fields['accept'].editable is True
    assert fields['accept'].value_type.name == 'BOOL'
