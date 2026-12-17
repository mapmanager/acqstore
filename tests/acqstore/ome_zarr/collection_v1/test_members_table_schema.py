"""Tests for collection members-table column catalog and summary discovery fields."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.io.ome_zarr_collection_v1.export_options import (
    CollectionV1ExportOptions,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import (
    AcqStoreOmeZarrCollectionExporter,
    members_table_document,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.validator import (
    get_schema_path,
    validate_collection,
)


def test_members_table_document_lists_static_discovery_columns() -> None:
    """Catalog names, labels, and visibility are owned by AcqStore."""
    catalog = members_table_document()
    columns = catalog['columns']
    assert [column['name'] for column in columns] == [
        'name',
        'dimensions',
        'num_channels',
        'date',
        'time',
        'treatment',
        'num_rois',
        'num_events',
        'analyses',
    ]
    assert [column['label'] for column in columns] == [
        'File',
        'Dimensions',
        'Channels',
        'Date',
        'Time',
        'Treatment',
        'ROIs',
        'Events',
        'Analyses',
    ]
    assert all(column['visible'] is True for column in columns)
    # Runtime-only UI columns stay out of the export contract.
    assert 'pixels' not in {column['name'] for column in columns}
    assert 'unload' not in {column['name'] for column in columns}


def test_members_table_document_hides_requested_columns() -> None:
    """Export options force visibility off without removing catalog entries."""
    catalog = members_table_document(
        CollectionV1ExportOptions(
            hide_members_columns=frozenset({'num_channels', 'num_rois', 'time'})
        )
    )
    by_name = {column['name']: column for column in catalog['columns']}
    assert by_name['num_channels']['visible'] is False
    assert by_name['num_rois']['visible'] is False
    assert by_name['time']['visible'] is False
    assert by_name['date']['visible'] is True
    assert by_name['num_events']['visible'] is True


def test_export_writes_members_table_and_summary_date_time(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Export denormalizes acquisition date/time/treatment into member.summary."""
    image = make_acq_image()
    header_section = image.get_metadata_section('acq_image_header')
    header_section._header = replace(
        header_section._header,
        date='20251015',
        time='12:23:57',
    )
    image.apply_metadata_patch('experiment_metadata', {'treatment': 'vehicle'})
    destination = tmp_path / 'members-table.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    assert manifest['members_table'] == members_table_document()
    summary = manifest['members'][0]['summary']
    assert summary['date'] == '20251015'
    assert summary['time'] == '12:23:57'
    assert summary['treatment'] == 'vehicle'
    assert summary['num_events'] == ''
    assert summary['analyses'] == ', '.join(summary['analysis_types'])
    assert 'acquired' not in summary
    assert summary['dimensions'] == 'Y:32 X:24'
    assert summary['dimensions'] == ' '.join(
        f'{dim.upper()}:{size}'
        for dim, size in zip(summary['dims'], summary['shape'], strict=True)
    )
    acqimage = json.loads(
        (destination / manifest['members'][0]['resources']['acqimage']).read_text()
    )
    assert acqimage['image_metadata']['date'] == '20251015'
    assert acqimage['image_metadata']['time'] == '12:23:57'
    assert acqimage['experiment_metadata']['treatment'] == 'vehicle'
    validate_collection(destination, get_schema_path())


def test_export_writes_empty_summary_date_time_when_absent(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Missing acquisition fields export as empty strings, not omitted keys."""
    image = make_acq_image()
    destination = tmp_path / 'empty-acquired.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    summary = json.loads((destination / 'acqstore' / 'collection.json').read_text())[
        'members'
    ][0]['summary']
    assert summary['date'] == ''
    assert summary['time'] == ''
    assert summary['treatment'] == ''
    assert 'acquired' not in summary
    assert summary['dimensions'] == 'Y:32 X:24'
    validate_collection(destination, get_schema_path())


def test_export_reports_rejected_acceptance_consistently(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Member summary, acqimage.json and nested metadata agree on rejection."""
    image = make_acq_image()
    image.apply_metadata_patch('experiment_metadata', {'accepted': False})
    destination = tmp_path / 'rejected.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    assert member['summary']['accepted'] is False
    acqimage = json.loads((destination / member['resources']['acqimage']).read_text())
    assert acqimage['accepted'] is False
    assert acqimage['experiment_metadata']['accepted'] is False
    validate_collection(destination, get_schema_path())
