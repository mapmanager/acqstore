"""Tests for object-oriented AcqStore OME-Zarr Collection v1 export."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.analysis.event_analysis.event_analysis import (
    AcqImageEvent,
    EventAnalysis,
    EventStats,
    EventType,
)
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.acq_image.file_loaders.base_file_loader import ReferenceImage
from acqstore.acq_image.io.ome_zarr import read_acq_pixels_ome_zarr
from acqstore.acq_image.io.ome_zarr_collection_v1.export_options import (
    MANNING_COLLECTION_V1_EXPORT_OPTIONS,
    MANNING_VIEWER_GUI_CONFIG,
    CollectionV1ExportOptions,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import (
    AcqStoreOmeZarrCollectionExporter,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.validator import (
    get_schema_path,
    validate_collection,
)


def test_exports_real_independent_ome_zarr_image(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Export a real image plus schema-valid additive v1 resources."""
    image = make_acq_image()
    collection = make_acq_image_list(image)
    destination = tmp_path / 'collection.ome.zarr'

    result = AcqStoreOmeZarrCollectionExporter(destination).export(collection)

    assert result == destination.resolve()
    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    assert manifest['format'] == 'acqstore-ome-zarr-collection'
    assert uuid.UUID(manifest['id']).version == 4
    assert len(manifest['members']) == 1
    member = manifest['members'][0]
    assert member['id'] == collection.export_member_id(image)
    assert member['id'] == 'image_tif'
    assert member['ome_zarr'] == f'images/{member["id"]}'
    assert (destination / member['ome_zarr']).is_dir()
    loaded = read_acq_pixels_ome_zarr(destination / member['ome_zarr'], lazy=False)
    assert loaded.shape == image.pixels.shape
    assert 'gui_config' not in manifest.get('resources', {})
    assert not (destination / 'acqstore' / 'gui_config.json').exists()


def test_rejects_duplicate_export_member_ids(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Fail fast when distinct relative paths sanitize to the same member id."""
    first = make_acq_image('a.b.tif')
    second = make_acq_image('a_b.tif')
    collection = make_acq_image_list(first, second)
    assert collection.export_member_id(first) == collection.export_member_id(second)

    with pytest.raises(ValueError, match='Duplicate export member id'):
        AcqStoreOmeZarrCollectionExporter(tmp_path / 'dup.ome.zarr').export(collection)


def test_writes_sparse_temporal_y_axis_display(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Write only the exceptional temporal interpretation of raster Y."""
    image = make_acq_image(
        'kymograph.tif',
        axis_units={'Y': 'seconds', 'X': 'micrometer'},
        axis_spacing={'Y': 0.002, 'X': 0.25},
    )
    destination = tmp_path / 'kymograph.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    acqimage_path = destination / manifest['members'][0]['resources']['acqimage']
    document = json.loads(acqimage_path.read_text())
    assert document['axis_display'] == {'y': {'type': 'time', 'unit': 'second', 'scale': 0.002}}


def test_exports_roi_analysis_and_csv_resource(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Preserve native ROI identity while allocating export resource identities."""
    image = make_acq_image()
    roi = image.rois.create_rect_roi(name='analysis ROI')
    analysis = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
    analysis.result.summary = {'velocity_mean': 2.5}
    analysis.result.table = pd.DataFrame({'time_s': [0.0, 1.0], 'velocity': [2.0, 3.0]})
    image.analysis_set.add(analysis)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'analysis.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    acqimage = json.loads((destination / member['resources']['acqimage']).read_text())
    analyses = json.loads((destination / member['resources']['analyses']).read_text())
    roi_id = acqimage['rois'][0]['id']
    analysis_document = analyses['analyses'][0]
    assert roi_id == roi.roi_id
    assert uuid.UUID(analysis_document['id']).version == 4
    assert analysis_document['roi_id'] == roi_id
    assert analysis_document['parameters'] == analysis.detection_params
    assert analysis_document['summary'] == {'velocity_mean': 2.5}
    analysis_table = pd.read_csv(destination / analysis_document['resources'][0]['path'])
    assert analysis_table[['channel', 'roi_id']].to_dict('records') == [
        {'channel': 0, 'roi_id': roi_id},
        {'channel': 0, 'roi_id': roi_id},
    ]
    collection_tables = manifest.get('resources', {}).get('tables', [])
    assert {resource['id'] for resource in collection_tables} == {'velocity'}
    assert all((destination / resource['path']).is_file() for resource in collection_tables)
    preset = json.loads((destination / collection_tables[0]['plot_config']['path']).read_text())
    assert preset[0]['name'] == 'Velocity Figure'
    assert preset[0]['state']['layout'] == '1x2'
    assert [plot['yColumn'] for plot in preset[0]['state']['plots']] == [
        'velocity_mean',
        'event_user_events',
    ]
    assert 'nicepool_dataset' not in collection_tables[0]
    velocity = pd.read_csv(destination / collection_tables[0]['path'])
    assert set(velocity['acq_image_id']) == {member['id']}
    assert set(velocity['roi_id']) == {roi_id}


def test_exports_empty_roi_name_without_inventing_fallback(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Preserve an empty native ROI name exactly."""
    image = make_acq_image()
    roi = image.rois.create_rect_roi(name='')
    destination = tmp_path / 'empty-roi-name.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    acqimage = json.loads((destination / member['resources']['acqimage']).read_text())
    assert acqimage['rois'][0]['id'] == roi.roi_id
    assert acqimage['rois'][0]['name'] == ''


def test_analysis_instances_share_native_combined_type_table(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Export the same combined analysis-type table used by normal persistence."""
    image = make_acq_image()
    first_roi = image.rois.create_rect_roi(name='')
    second_roi = image.rois.create_rect_roi(name='')
    for channel, roi_id, value in ((0, first_roi.roi_id, 2.0), (1, second_roi.roi_id, 4.0)):
        analysis = RadonVelocityAnalysis(channel=channel, roi_id=roi_id)
        analysis.result.summary = {'velocity_mean': value}
        analysis.result.table = pd.DataFrame({'time_s': [0.0], 'velocity': [value]})
        image.analysis_set.add(analysis)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'combined-analysis.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    analyses = json.loads((destination / member['resources']['analyses']).read_text())['analyses']
    paths = {analysis['resources'][0]['path'] for analysis in analyses}
    assert len(paths) == 1
    table = pd.read_csv(destination / paths.pop())
    assert table[['channel', 'roi_id', 'velocity']].to_dict('records') == [
        {'channel': 0, 'roi_id': first_roi.roi_id, 'velocity': 2.0},
        {'channel': 1, 'roi_id': second_roi.roi_id, 'velocity': 4.0},
    ]


def test_exports_reference_image_and_integer_scan_path(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Export reference pixels independently and scan points in full-resolution pixels."""
    image = make_acq_image('reference.oir')
    reference = ReferenceImage(
        array=np.arange(32 * 24, dtype=np.uint16).reshape(32, 24),
        dims=('Y', 'X'),
        num_channels=1,
        line_roi=(4.0, 5.0, 20.0, 18.0),
        coord_units=(('Y', 'um'), ('X', 'um')),
        coord_scales=(('Y', 0.5), ('X', 0.5)),
        coords=(),
        scan_path=np.asarray([[4.0, 20.0], [5.0, 18.0]]),
    )
    image.images._referenceImage = reference
    destination = tmp_path / 'reference.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    link = manifest['members'][0]['reference_image']
    metadata = json.loads((destination / link['metadata']).read_text())
    assert metadata['scan_path'] == {
        'coordinate_space': 'reference-image-full-resolution-pixels',
        'points': [[4, 5], [20, 18]],
    }
    loaded = read_acq_pixels_ome_zarr(destination / link['ome_zarr'], lazy=False)
    assert loaded.shape == reference.array.shape


def test_rejects_existing_destination_without_overwrite(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Protect an existing collection unless replacement is explicit."""
    collection = make_acq_image_list(make_acq_image())
    destination = tmp_path / 'existing.ome.zarr'
    AcqStoreOmeZarrCollectionExporter(destination).export(collection)

    with pytest.raises(FileExistsError, match='Destination already exists'):
        AcqStoreOmeZarrCollectionExporter(destination).export(collection)


def test_overwrite_creates_a_fresh_collection_identity(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Treat an explicit overwrite as a new collection id; member ids stay stable."""
    collection = make_acq_image_list(make_acq_image())
    destination = tmp_path / 'overwrite.ome.zarr'
    AcqStoreOmeZarrCollectionExporter(destination).export(collection)
    first = json.loads((destination / 'acqstore' / 'collection.json').read_text())

    AcqStoreOmeZarrCollectionExporter(destination, overwrite=True).export(collection)

    second = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    assert second['id'] != first['id']
    assert second['members'][0]['id'] == first['members'][0]['id']
    assert second['members'][0]['id'] == collection.export_member_id(collection.get_files()[0])


def test_rejects_fractional_reference_scan_coordinates(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Reject rather than round a scan path that violates integer v1 semantics."""
    image = make_acq_image('fractional-reference.oir')
    image.images._referenceImage = ReferenceImage(
        array=np.zeros((16, 16), dtype=np.uint16),
        dims=('Y', 'X'),
        num_channels=1,
        line_roi=None,
        coord_units=(('Y', 'um'), ('X', 'um')),
        coord_scales=(('Y', 1.0), ('X', 1.0)),
        coords=(),
        scan_path=np.asarray([[1.5, 10.0], [2.0, 12.0]]),
    )

    with pytest.raises(ValueError, match='non-negative integer'):
        AcqStoreOmeZarrCollectionExporter(tmp_path / 'fractional.ome.zarr').export(make_acq_image_list(image))
    assert not (tmp_path / 'fractional.ome.zarr').exists()


def test_exports_summary_only_analysis_without_csv_resource(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Preserve a completed summary-only analysis without inventing a table."""
    image = make_acq_image()
    roi = image.rois.create_rect_roi()
    analysis = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
    analysis.result.summary = {'velocity_mean': 2.5}
    image.analysis_set.add(analysis)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'summary-only.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    analyses = json.loads((destination / member['resources']['analyses']).read_text())['analyses']
    assert len(analyses) == 1
    assert analyses[0]['summary'] == {'velocity_mean': 2.5}
    assert 'resources' not in analyses[0]
    assert 'plot_config' not in analyses[0]


def test_exports_collection_event_table_with_no_events_and_event_rows(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Advertise tables/event.csv for no_events and per-event pool rows."""
    image = make_acq_image()
    empty_roi = image.rois.create_rect_roi(name='empty events')
    filled_roi = image.rois.create_rect_roi(name='filled events')

    for roi in (empty_roi, filled_roi):
        velocity = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
        velocity.result.summary = {'velocity_mean': 1.0}
        image.analysis_set.add(velocity)

    empty_events = EventAnalysis(channel=0, roi_id=empty_roi.roi_id)
    filled_events = EventAnalysis(channel=0, roi_id=filled_roi.roi_id)
    filled_events.add_events(
        [
            AcqImageEvent(
                id=1,
                x0=1.0,
                x1=2.0,
                event_type=EventType.RISE,
                event_stats=EventStats(
                    n=2, mean=5.0, min=4.0, max=6.0, std=1.0, se=0.5, cv=0.2
                ),
            )
        ]
    )
    image.analysis_set.add(empty_events)
    image.analysis_set.add(filled_events)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'events.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    collection_tables = manifest.get('resources', {}).get('tables', [])
    event_resources = [resource for resource in collection_tables if resource['id'] == 'event']
    assert len(event_resources) == 1
    assert event_resources[0]['path'] == 'tables/event.csv'
    preset = json.loads((destination / event_resources[0]['plot_config']['path']).read_text())
    assert preset[0]['name'] == 'Event Default'
    assert preset[0]['state']['plots'][0]['yColumn'] == 'duration'
    assert preset[0]['state']['plots'][0]['groupColumn'] == 'treatment'
    assert preset[0]['state']['plots'][0]['preFilters'] == {
        'accept': True,
        'roi_id': 1,
        'event_type': 'user',
    }
    assert preset[0]['state']['plots'][0]['showPlotlyToolbar'] is False
    assert 'channel' not in preset[0]['state']['plots'][0]['preFilters']
    assert 'dataLevel' not in preset[0]['state']['plots'][0]
    assert 'nicepool_dataset' not in event_resources[0]
    assert not (destination / 'tables' / 'event.nicepool.dataset.json').exists()
    event_table = pd.read_csv(destination / event_resources[0]['path'])
    analyzed = event_table.loc[event_table['event_row_type'] != 'not_analyzed']
    assert set(analyzed['event_row_type']) == {'no_events', 'event'}
    assert set(analyzed['acq_image_id']) == {member['id']}
    assert set(analyzed['roi_id']) == {empty_roi.roi_id, filled_roi.roi_id}
    event_rows = event_table.loc[event_table['event_row_type'] == 'event']
    assert list(event_rows['event_id']) == [1]
    assert list(event_rows['event_type']) == ['rise']
    assert list(event_rows['duration']) == [1.0]
    assert member['summary']['num_events'] == 1


def test_manning_options_filter_events_and_members_visibility(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Manning preset keeps user events, seeds zeros, and hides members columns."""
    image = make_acq_image()
    empty_roi = image.rois.create_rect_roi(name='empty events')
    mixed_roi = image.rois.create_rect_roi(name='mixed events')

    for roi in (empty_roi, mixed_roi):
        velocity = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
        velocity.result.summary = {'velocity_mean': 1.0}
        image.analysis_set.add(velocity)

    empty_events = EventAnalysis(channel=0, roi_id=empty_roi.roi_id)
    mixed_events = EventAnalysis(channel=0, roi_id=mixed_roi.roi_id)
    mixed_events.add_events(
        [
            AcqImageEvent(
                id=1,
                x0=1.0,
                x1=2.0,
                event_type=EventType.USER,
                event_stats=EventStats(
                    n=2, mean=5.0, min=4.0, max=6.0, std=1.0, se=0.5, cv=0.2
                ),
            ),
            AcqImageEvent(
                id=2,
                x0=3.0,
                x1=4.0,
                event_type=EventType.RISE,
                event_stats=EventStats(
                    n=2, mean=5.0, min=4.0, max=6.0, std=1.0, se=0.5, cv=0.2
                ),
            ),
        ]
    )
    image.analysis_set.add(empty_events)
    image.analysis_set.add(mixed_events)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'manning-events.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(
        destination,
        options=MANNING_COLLECTION_V1_EXPORT_OPTIONS,
    ).export(make_acq_image_list(image))

    validate_collection(destination, get_schema_path())
    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    by_name = {
        column['name']: column for column in manifest['members_table']['columns']
    }
    assert by_name['num_channels']['visible'] is False
    assert by_name['num_rois']['visible'] is False
    assert by_name['time']['visible'] is False
    assert by_name['num_events']['visible'] is True
    member = manifest['members'][0]
    assert member['summary']['num_events'] == 1

    analyses = json.loads(
        (destination / member['resources']['analyses']).read_text()
    )
    event_docs = [item for item in analyses['analyses'] if item['type'] == 'event']
    assert event_docs
    event_csv_path = destination / event_docs[0]['resources'][0]['path']
    per_image_event = pd.read_csv(event_csv_path)
    assert list(per_image_event['event_type']) == ['user']

    event_resources = [
        resource
        for resource in manifest.get('resources', {}).get('tables', [])
        if resource['id'] == 'event'
    ]
    assert len(event_resources) == 1
    preset = json.loads((destination / event_resources[0]['plot_config']['path']).read_text())
    assert preset[0]['state']['plots'][0]['preFilters'] == {
        'accept': True,
        'roi_id': 1,
    }
    assert 'nicepool_dataset' not in event_resources[0]
    assert not (destination / 'tables' / 'event.nicepool.dataset.json').exists()
    event_table = pd.read_csv(destination / event_resources[0]['path'])
    assert set(event_table['event_row_type']) <= {'event', 'no_events'}
    assert 'not_analyzed' not in set(event_table['event_row_type'])
    assert 'rise_events' not in event_table.columns
    assert 'num_events' not in event_table.columns
    assert 'user_events' in event_table.columns
    event_rows = event_table.loc[event_table['event_row_type'] == 'event']
    assert list(event_rows['event_type']) == ['user']
    no_events = event_table.loc[event_table['event_row_type'] == 'no_events']
    assert empty_roi.roi_id in set(no_events['roi_id'])
    assert no_events['mean_duration'].isna().all()
    columns_sidecar = json.loads(
        (destination / event_resources[0]['columns']['path']).read_text()
    )
    sidecar_names = {column['name'] for column in columns_sidecar}
    assert 'rise_events' not in sidecar_names
    assert 'user_events' in sidecar_names

    gui_link = manifest['resources']['gui_config']
    assert gui_link == {
        'media_type': 'application/json',
        'path': 'acqstore/gui_config.json',
    }
    gui_config = json.loads((destination / gui_link['path']).read_text())
    assert gui_config == dict(MANNING_VIEWER_GUI_CONFIG)


def test_exports_explicit_gui_config_without_tables(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """Write resources.gui_config even when no collection tables are exported."""
    destination = tmp_path / 'gui-only.ome.zarr'
    options = CollectionV1ExportOptions(gui_config=MANNING_VIEWER_GUI_CONFIG)

    AcqStoreOmeZarrCollectionExporter(
        destination,
        options=options,
    ).export(make_acq_image_list(make_acq_image()))

    validate_collection(destination, get_schema_path())
    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    assert 'tables' not in manifest['resources']
    assert manifest['resources']['gui_config']['path'] == 'acqstore/gui_config.json'
    gui_config = json.loads((destination / 'acqstore' / 'gui_config.json').read_text())
    assert gui_config == dict(MANNING_VIEWER_GUI_CONFIG)
