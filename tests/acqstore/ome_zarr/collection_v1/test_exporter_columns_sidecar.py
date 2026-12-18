"""Tests for Collection v1 CSV column-descriptor sidecars."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import (
    RadonVelocityAnalysis,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import (
    AcqStoreOmeZarrCollectionExporter,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.validator import (
    columns_sidecar_relative,
    get_schema_path,
    validate_collection,
)
from acqstore.analysis_pool.velocity_analysis_pool import VelocityAnalysisPool


def test_export_writes_analysis_and_pool_columns_sidecars(
    tmp_path: Path,
    make_acq_image: Callable[..., AcqImage],
    make_acq_image_list: Callable[..., AcqImageList],
) -> None:
    """CSV exports should write companion column-descriptor catalogs."""
    image = make_acq_image()
    roi = image.rois.create_rect_roi(name='analysis ROI')
    analysis = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
    analysis.result.summary = {'velocity_mean': 2.5}
    analysis.result.table = pd.DataFrame(
        {
            'time_s': [0.0, 1.0],
            'time_index': [0.0, 1.0],
            'theta_deg': [10.0, 11.0],
            'velocity': [2.0, 3.0],
        }
    )
    image.analysis_set.add(analysis)
    image.analysis_set._results_csv_loaded = True
    destination = tmp_path / 'columns.ome.zarr'

    AcqStoreOmeZarrCollectionExporter(destination).export(make_acq_image_list(image))

    manifest = json.loads((destination / 'acqstore' / 'collection.json').read_text())
    member = manifest['members'][0]
    analyses = json.loads((destination / member['resources']['analyses']).read_text())
    table_resource = analyses['analyses'][0]['resources'][0]
    csv_path = table_resource['path']
    assert table_resource['columns'] == {
        'media_type': 'application/json',
        'path': columns_sidecar_relative(csv_path),
    }
    analysis_sidecar = destination / columns_sidecar_relative(csv_path)
    assert analysis_sidecar.is_file()
    analysis_columns = json.loads(analysis_sidecar.read_text())
    assert analysis_columns[0]['name'] == 'channel'
    assert analysis_columns[1]['name'] == 'roi_id'
    assert [column['name'] for column in analysis_columns[2:]] == list(
        RadonVelocityAnalysis.get_table_column_names()
    )

    collection_tables = manifest['resources']['tables']
    velocity_table = next(
        resource for resource in collection_tables if resource['id'] == 'velocity'
    )
    velocity_csv = velocity_table['path']
    assert velocity_table['columns'] == {
        'media_type': 'application/json',
        'path': columns_sidecar_relative(velocity_csv),
    }
    pool_sidecar = destination / columns_sidecar_relative(velocity_csv)
    assert pool_sidecar.is_file()
    pool_columns = json.loads(pool_sidecar.read_text())
    expected = VelocityAnalysisPool.pool_column_schema_json()
    pool_row = expected.pop(0)
    assert pool_row['name'] == 'pool_row_id'
    expected.append(pool_row)
    expected.append(
        {
            'name': 'acq_image_id',
            'description': 'Opaque collection member image identifier.',
            'unit': None,
            'axis_label': None,
            'category': None,
            'visible': True,
            'value_type': 'str',
        }
    )
    assert pool_columns == expected
    assert [column['name'] for column in pool_columns[-2:]] == [
        'pool_row_id',
        'acq_image_id',
    ]
    velocity = pd.read_csv(destination / velocity_csv)
    assert list(velocity.columns[-2:]) == ['pool_row_id', 'acq_image_id']

    validate_collection(destination, get_schema_path())
