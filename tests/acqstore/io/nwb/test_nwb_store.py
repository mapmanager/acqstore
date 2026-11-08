"""Verify shared NWB content storage against both real storage backends."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('pynwb')
from pynwb import NWBFile, NWBHDF5IO, TimeSeries, validate

from acqstore.io.nwb.store import NwbStore


@pytest.fixture(params=['hdf5', 'zarr'])
def backend(request: pytest.FixtureRequest) -> str:
    """Select an installed storage backend.

    Args:
        request: Parametrized pytest fixture request.

    Returns:
        Backend name.
    """
    if request.param == 'zarr':
        pytest.importorskip('hdmf_zarr')
    return request.param


def _io(path: Path, backend: str, mode: str) -> Any:
    """Construct an independent NWB backend handle.

    Args:
        path: Storage location.
        backend: Backend name.
        mode: Open mode.

    Returns:
        NWB backend handle.
    """
    if backend == 'hdf5':
        return NWBHDF5IO(str(path), mode)
    from hdmf_zarr import NWBZarrIO

    return NWBZarrIO(str(path), mode)


def _metadata() -> dict[str, Any]:
    """Return explicit session metadata.

    Returns:
        NWBFile constructor values.
    """
    return dict(identifier='test-session', session_description='Test', session_start_time=datetime(2026, 1, 1, tzinfo=UTC))


def _raw_snapshot(path: Path, backend: str) -> Any:
    """Capture raw storage bytes and physical identity.

    Args:
        path: NWB storage location.
        backend: Storage backend.

    Returns:
        Raw bytes and HDF5 dataset address or Zarr file bytes and timestamps.
    """
    if backend == 'hdf5':
        import h5py

        with h5py.File(path, 'r') as root:
            ds = root['acquisition/raw/data']
            return ds[:].tobytes(), h5py.h5o.get_info(ds.id).addr
    folder = path / 'acquisition' / 'raw' / 'data'
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob('*') if p.is_file()}


def test_replace_content_preserves_raw(tmp_path: Path, backend: str) -> None:
    """Replace differently sized content without rewriting raw datasets.

    Args:
        tmp_path: Isolated temporary directory.
        backend: Selected NWB storage backend.
    """
    path = tmp_path / ('test.nwb' if backend == 'hdf5' else 'test.nwb.zarr')
    nwb = NWBFile(**_metadata())
    raw = np.arange(64, dtype=np.float64)
    nwb.add_acquisition(TimeSeries(name='raw', data=raw, unit='volts', rate=1000.0))
    nwb.add_scratch('keep me', name='foreign_content', description='Other application')
    with _io(path, backend, 'w') as io:
        io.write(nwb)
    snapshot = _raw_snapshot(path, backend)

    class Key(StrEnum):
        """An application-owned analysis name."""

        PARAMETERS = 'parameters/α'

    with NwbStore(path, 'a') as store:
        store.set_json(Key.PARAMETERS, {'threshold': 1}, schema={'type': 'object'})
        store.set_table('results', pd.DataFrame({'value': [1.0, 2.0], 'label': ['a', 'b']}), schema={'title': 'first'})
        store.set_json(Key.PARAMETERS, {'threshold': [2, 3, 4]}, schema={'title': 'updated'})
        store.set_table('results', pd.DataFrame({'value': [4.0], 'label': ['c']}), schema={'title': 'updated'})
        # JSON and tables may share an application name.
        store.set_json('results', [], schema={})
    assert _raw_snapshot(path, backend) == snapshot
    with NwbStore(path) as store:
        assert store.get_json(Key.PARAMETERS) == {'threshold': [2, 3, 4]}
        assert store.get_schema(Key.PARAMETERS, kind='json') == {'title': 'updated'}
        assert store.get_schema('results', kind='table') == {'title': 'updated'}
        pd.testing.assert_frame_equal(store.get_table('results'), pd.DataFrame({'value': [4.0], 'label': ['c']}))
        assert store.list_names(kind='table') == ['results']
        assert store.list_names(kind='json') == ['parameters/α', 'results']
        with pytest.raises(PermissionError):
            store.set_json('x', {}, schema={})
        with pytest.raises(KeyError):
            store.get_json('missing')
    with _io(path, backend, 'r') as io:
        assert validate(io=io) == []
        assert io.read().scratch['foreign_content'].data == 'keep me'
        np.testing.assert_array_equal(io.read().acquisition['raw'].data[:], raw)


def test_create_and_invalid_inputs(tmp_path: Path, backend: str) -> None:
    """Create files and reject invalid writes before replacing saved data.

    Args:
        tmp_path: Isolated temporary directory.
        backend: Selected NWB storage backend.
    """
    path = tmp_path / ('create.nwb' if backend == 'hdf5' else 'create.nwb.zarr')
    with NwbStore(path, 'w', metadata=_metadata()) as store:
        store.set_json('x', {'original': True}, schema={})
        with pytest.raises(ValueError):
            store.set_json('x', float('nan'), schema={})
        with pytest.raises(TypeError):
            store.set_json('x', {}, schema=[])
        with pytest.raises(ValueError):
            store.set_table('x', pd.DataFrame({'id': [1]}), schema={})
        assert store.get_json('x') == {'original': True}
    with pytest.raises(ValueError, match='closed'):
        store.get_json('x')
    with pytest.raises(FileExistsError):
        NwbStore(path, 'w', metadata=_metadata())
    with pytest.raises(FileNotFoundError):
        NwbStore(tmp_path / 'absent.nwb', 'a')
    with pytest.raises(ValueError, match='timezone'):
        NwbStore(tmp_path / 'invalid.nwb', 'w', metadata={**_metadata(), 'session_start_time': datetime(2026, 1, 1)})


def test_empty_tables_and_unsupported_values(tmp_path: Path, backend: str) -> None:
    """Preserve empty result columns and reject lossy replacements.

    Args:
        tmp_path: Isolated temporary directory.
        backend: Selected NWB storage backend.
    """
    path = tmp_path / ('empty.nwb' if backend == 'hdf5' else 'empty.nwb.zarr')
    frame = pd.DataFrame({'value': pd.Series([], dtype=float), 'label': pd.Series([], dtype=str)})
    with NwbStore(path, 'w', metadata=_metadata()) as store:
        store.set_table('empty', frame, schema={})
        loaded = store.get_table('empty')
        assert loaded.empty
        assert list(loaded.columns) == ['value', 'label']
        store.set_table('result', pd.DataFrame({'value': [1.0, np.nan]}), schema={'title': 'original'})
        for unsupported in [['x', None], [{'nested': 1}], [pd.Timestamp('2026-01-01')]]:
            with pytest.raises(ValueError, match='requires numeric'):
                store.set_table('result', pd.DataFrame({'value': unsupported}), schema={})
        assert store.get_schema('result', kind='table') == {'title': 'original'}
        np.testing.assert_allclose(store.get_table('result')['value'], [1.0, np.nan], equal_nan=True)
