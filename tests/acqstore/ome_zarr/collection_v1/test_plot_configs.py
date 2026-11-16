"""Exercise declared plot companions against real staged exports."""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from acqstore.acq_image.analysis.diameter_analysis.diameter_analysis import DiameterAnalysis
from acqstore.acq_image.analysis.sum_intensity_analysis.sum_intensity_analysis import SumIntensityAnalysis
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import RadonVelocityAnalysis
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import AcqStoreOmeZarrCollectionExporter
from acqstore.acq_image.io.ome_zarr_collection_v1.plot_config_templates import (
    NICEPOOL_TEMPLATES,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.validator import ConformanceError, get_schema_path, validate_collection


def _read(path):
    return json.loads(path.read_text())


@pytest.fixture
def plotted_collection(tmp_path, make_acq_image, make_acq_image_list):
    image = make_acq_image()
    for _index in range(2):
        for cls, columns in (
            (RadonVelocityAnalysis, {'time_s': [0.0], 'velocity': [2.0]}),
            (SumIntensityAnalysis, {'time_sec': [0.0], 'df_f_signal': [0.5]}),
            (DiameterAnalysis, {'time_s': [0.0], 'diameter_um_filt': [3.0]}),
        ):
            roi = image.rois.create_rect_roi()
            analysis = cls(channel=0, roi_id=roi.roi_id)
            analysis.result.table = pd.DataFrame(columns)
            analysis.result.summary = (
                {'velocity_mean': 2.0}
                if cls is RadonVelocityAnalysis
                else {
                    'custom': {'preserved': [1, 'two', None]},
                    'peak_events': [],
                }
            )
            image.analysis_set.add(analysis)
    image.analysis_set._results_csv_loaded = True
    source = make_acq_image_list(image)
    root = tmp_path / 'plots.ome.zarr'
    AcqStoreOmeZarrCollectionExporter(root).export(source)
    return root, source


def _analysis_path(root):
    return root / _read(root / 'acqstore/collection.json')['members'][0]['resources']['analyses']


def test_all_analysis_templates_and_instance_links(plotted_collection):
    root, _ = plotted_collection
    analyses = _read(_analysis_path(root))['analyses']
    assert len(analyses) == 6
    assert len({item['plot_config']['path'] for item in analyses}) == 6
    assert len({item['resources'][0]['path'] for item in analyses}) == 3
    for item in analyses:
        assert item['plot_config']['path'].endswith(f'/plots/{item["id"]}.plotly.json')
        config = _read(root / item['plot_config']['path'])
        assert config[0]['source']['analysisName'] == item['type']
        if item['type'] == 'sum_intensity':
            assert config[0]['overlays'][0]['source'] == {'summary': 'peak_events'}
            assert item['summary']['custom'] == {'preserved': [1, 'two', None]}
    validate_collection(root, get_schema_path())


@pytest.mark.parametrize('table_id', ['velocity', 'sum_intensity', 'event'])
def test_nicepool_templates_validate_csv_references(plotted_collection, table_id):
    root, _ = plotted_collection
    path = root / 'acqstore/collection.json'
    manifest = _read(path)
    # Isolate each preset using an explicit CSV with its required fields.
    preset_header = (
        'velocity_mean,treatment,accept,channel,roi_id,hr_lomb_bpm,hr_agreement_agree_ok,'
        'grandparent,onset_time_sec,peak_value,duration,event_type,event_user_events'
    )
    (root / 'tables/preset.csv').write_text(
        f'{preset_header}\n2,14d Saline,True,0,1,300,True,parent,0,1,3,user,1\n'
    )
    (root / 'tables/preset.columns.json').write_text(
        json.dumps(
            [
                {
                    'name': name,
                    'description': '',
                    'unit': None,
                    'axis_label': None,
                    'category': None,
                    'visible': True,
                }
                for name in preset_header.split(',')
            ]
        )
    )
    (root / 'tables/preset.json').write_text(json.dumps(NICEPOOL_TEMPLATES[table_id]))
    manifest['resources']['tables'] = [
        {
            'id': table_id,
            'media_type': 'text/csv',
            'path': 'tables/preset.csv',
            'plot_config': {'media_type': 'application/json', 'path': 'tables/preset.json'},
        }
    ]
    path.write_text(json.dumps(manifest))
    validate_collection(root, get_schema_path())
    (root / 'tables/preset.csv').write_text('unrelated\n1\n')
    (root / 'tables/preset.columns.json').write_text(
        json.dumps(
            [
                {
                    'name': 'unrelated',
                    'description': '',
                    'unit': None,
                    'axis_label': None,
                    'category': None,
                    'visible': True,
                }
            ]
        )
    )
    with pytest.raises(ConformanceError, match='missing CSV columns'):
        validate_collection(root, get_schema_path())


@pytest.mark.parametrize('failure', ['missing', 'malformed', 'shape', 'column', 'source', 'media', 'path', 'no_csv'])
def test_rejects_invalid_companions(plotted_collection, failure):
    root, _ = plotted_collection
    path = _analysis_path(root)
    document = _read(path)
    item = document['analyses'][0]
    config_path = root / item['plot_config']['path']
    config = _read(config_path)
    if failure == 'missing':
        config_path.unlink()
    elif failure == 'malformed':
        config_path.write_text('{')
    elif failure == 'shape':
        config_path.write_text('{}')
    elif failure == 'column':
        config[0]['data']['xColumn'] = 'absent'
        config_path.write_text(json.dumps(config))
    elif failure == 'source':
        config[0]['source']['analysisName'] = 'wrong'
        config_path.write_text(json.dumps(config))
    elif failure == 'media':
        item['plot_config']['media_type'] = 'text/csv'
    elif failure == 'path':
        item['plot_config']['path'] = '../outside.json'
    else:
        item.pop('resources')
    path.write_text(json.dumps(document))
    with pytest.raises(ConformanceError):
        validate_collection(root, get_schema_path())


def test_failed_plot_validation_preserves_destination(plotted_collection):
    root, source = plotted_collection
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    for analysis in source._files[0].analysis_set.as_list():
        if analysis.key.analysis_name == 'radon_velocity':
            analysis.result.table = pd.DataFrame({'wrong_time': [0.0], 'velocity': [2.0]})
    with pytest.raises(ConformanceError, match='missing CSV columns'):
        AcqStoreOmeZarrCollectionExporter(root, overwrite=True).export(source)
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert not list(root.parent.glob(f'.{root.name}.staging-*'))


def test_optional_companions_and_strict_envelopes(plotted_collection):
    root, _ = plotted_collection
    path = _analysis_path(root)
    document = _read(path)
    original = copy.deepcopy(document)
    for item in document['analyses']:
        item.pop('plot_config')
    path.write_text(json.dumps(document))
    validate_collection(root, get_schema_path())
    original['analyses'][0]['unexpected'] = True
    path.write_text(json.dumps(original))
    with pytest.raises(ConformanceError, match='Schema error'):
        validate_collection(root, get_schema_path())


def test_export_does_not_import_development_tools(tmp_path):
    """Run a fresh interpreter that refuses development-only imports."""
    import subprocess
    import sys

    script = '''
import sys
class NoDevImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pytest', 'pytest_cov', 'coverage', 'ruff'}:
            raise ImportError('Development dependency is unavailable: ' + fullname)
sys.meta_path.insert(0, NoDevImports())
import numpy as np
import pandas as pd
from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.analysis.velocity_analysis.radon_velocity_analysis import RadonVelocityAnalysis
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import AcqStoreOmeZarrCollectionExporter
image = AcqImage.from_array(np.zeros((32, 24), dtype=np.uint16), axes=('Y', 'X'), source_id='runtime.tif')
roi = image.rois.create_rect_roi()
analysis = RadonVelocityAnalysis(channel=0, roi_id=roi.roi_id)
analysis.result.summary = {'velocity_mean': 2.0}
analysis.result.table = pd.DataFrame({'time_s': [0.0], 'velocity': [2.0]})
image.analysis_set.add(analysis)
image.analysis_set._results_csv_loaded = True
collection = AcqImageList.__new__(AcqImageList)
collection.path = 'memory://runtime'
collection.source_root_path = None
collection.file_list = [image.file_id]
collection._files = [image]
collection._files_by_id = {image.file_id: image}
collection._attach_analysis_pools()
AcqStoreOmeZarrCollectionExporter(sys.argv[1]).export(collection)
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path / 'runtime.ome.zarr')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'runtime.ome.zarr/tables/velocity.nicepool.json').is_file()


@pytest.mark.parametrize('failure', ['missing', 'shape', 'unknown_field', 'column'])
def test_rejects_invalid_nicepool_companion(plotted_collection, failure):
    root, _ = plotted_collection
    manifest = _read(root / 'acqstore/collection.json')
    table = next(item for item in manifest['resources']['tables'] if item['id'] == 'velocity')
    path = root / table['plot_config']['path']
    payload = _read(path)
    if failure == 'missing':
        path.unlink()
    elif failure == 'shape':
        path.write_text('{}')
    elif failure == 'unknown_field':
        payload[0]['state']['unexpected'] = True
        path.write_text(json.dumps(payload))
    else:
        payload[0]['state']['plots'][0]['groupColumn'] = 'absent'
        path.write_text(json.dumps(payload))
    with pytest.raises(ConformanceError):
        validate_collection(root, get_schema_path())


@pytest.mark.parametrize('failure', ['missing', 'shape', 'unknown_field', 'column', 'aggregation_shape'])
def test_rejects_invalid_nicepool_dataset_companion(plotted_collection, failure):
    root, _ = plotted_collection
    path = root / 'acqstore/collection.json'
    manifest = _read(path)
    header = 'accept,channel,roi_id,event_type,treatment,duration'
    (root / 'tables/event-dataset.csv').write_text(f'{header}\nTrue,0,1,user,saline,1\n')
    (root / 'tables/event-dataset.columns.json').write_text(
        json.dumps(
            [
                {
                    'name': name,
                    'description': '',
                    'unit': None,
                    'axis_label': None,
                    'category': None,
                    'visible': True,
                }
                for name in header.split(',')
            ]
        )
    )
    # Optional companion remains schema-valid for older collections even though
    # the producer no longer emits nicepool_dataset.
    dataset_payload = {
        'preFilterColumns': ['accept', 'channel', 'roi_id', 'event_type'],
        'aggregation': {'groupByColumn': 'treatment', 'preserveColumns': []},
    }
    dataset_path = root / 'tables/event.nicepool.dataset.json'
    dataset_path.write_text(json.dumps(dataset_payload))
    manifest['resources']['tables'] = [
        {
            'id': 'event',
            'media_type': 'text/csv',
            'path': 'tables/event-dataset.csv',
            'columns': {
                'media_type': 'application/json',
                'path': 'tables/event-dataset.columns.json',
            },
            'nicepool_dataset': {
                'media_type': 'application/json',
                'path': 'tables/event.nicepool.dataset.json',
            },
        }
    ]
    path.write_text(json.dumps(manifest))
    if failure == 'missing':
        dataset_path.unlink()
    elif failure == 'shape':
        dataset_path.write_text('[]')
    elif failure == 'unknown_field':
        payload = _read(dataset_path)
        payload['unexpected'] = True
        dataset_path.write_text(json.dumps(payload))
    elif failure == 'column':
        payload = _read(dataset_path)
        payload['aggregation']['groupByColumn'] = 'absent'
        dataset_path.write_text(json.dumps(payload))
    else:
        dataset_path.write_text(json.dumps({'aggregation': {'groupByColumn': 'treatment'}}))
    with pytest.raises(ConformanceError):
        validate_collection(root, get_schema_path())
