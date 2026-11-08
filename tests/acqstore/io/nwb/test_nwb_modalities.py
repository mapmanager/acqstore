"""Verify standard intracellular and static-image mappings on both backends."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pynwb')
from pynwb import validate
from pynwb.icephys import CurrentClampSeries, VoltageClampSeries
from pynwb.image import GrayscaleImage, Images

from acqstore.io.nwb.recordings import ElectrodeMetadata
from acqstore.io.nwb.store import NwbStore


@pytest.mark.parametrize('backend', ['hdf5', 'zarr'])
def test_raw_modalities_round_trip(tmp_path: Path, backend: str) -> None:
    """Round-trip mixed raw modalities through standard NWB objects.

    Args:
        tmp_path: Isolated output directory.
        backend: NWB storage format.
    """
    if backend == 'zarr':
        pytest.importorskip('hdmf_zarr')
    path = tmp_path / ('mixed.nwb' if backend == 'hdf5' else 'mixed.nwb.zarr')
    electrode = ElectrodeMetadata('electrode', 'Patch electrode', 'amplifier', 'Test amplifier', 'cell')
    response = np.arange(16, dtype=float) / 1000
    stimulus = np.arange(16, dtype=float) * 1e-12
    image_yx = np.arange(35, dtype=np.uint16).reshape(5, 7)
    image_cyx = np.stack([image_yx, image_yx + 1])
    with NwbStore(
        path,
        'w',
        metadata=dict(identifier='mixed', session_description='Mixed modalities', session_start_time=datetime(2026, 1, 1, tzinfo=UTC)),
    ) as store:
        store.add_recording(
            'cc', mode='current_clamp', response=response, stimulus=stimulus, rate_hz=1000.0, starting_time=0.1, electrode=electrode
        )
        store.add_recording(
            'vc', mode='voltage_clamp', response=stimulus, stimulus=response, rate_hz=1000.0, starting_time=1.0, electrode=electrode
        )
        store.add_recording(
            'no_command', mode='current_clamp', response=response, stimulus=None, rate_hz=1000.0, starting_time=2.0, electrode=electrode
        )
        store.add_image('yx', image_yx, axes='YX')
        store.add_image('cyx', image_cyx, axes='CYX')
        store.add_image('singleton', image_cyx[:1], axes='CYX')
        store.set_json('analysis', {'updated': True}, schema={'type': 'object'})
        store.set_json('analysis', {'updated': False}, schema={'type': 'object'})
    with NwbStore(path, 'a') as store:
        store.set_json('analysis', {'updated': 'after saving'}, schema={'type': 'object'})
    with NwbStore(path) as store:
        assert store.get_json('analysis') == {'updated': 'after saving'}
        assert store.list_recordings() == ['cc', 'no_command', 'vc']
        assert store.list_images() == ['cyx', 'singleton', 'yx']
        cc = store.get_recording('cc', start=3, stop=7)
        np.testing.assert_array_equal(cc.response, response[3:7])
        np.testing.assert_array_equal(cc.stimulus, stimulus[3:7])
        assert cc.mode == 'current_clamp'
        assert cc.starting_time == pytest.approx(0.103)
        assert cc.rate_hz == 1000.0
        assert store.get_recording('no_command').stimulus is None
        np.testing.assert_array_equal(store.get_recording('vc').response, stimulus)
        for name, expected in [('yx', image_yx), ('cyx', image_cyx), ('singleton', image_cyx[:1])]:
            np.testing.assert_array_equal(store.get_image(name), expected)
    # Inspect independently of the shared API to check the actual NWB types.
    with store._io('r') as io:
        nwb = io.read()
        assert isinstance(nwb.acquisition['cc'], CurrentClampSeries)
        assert isinstance(nwb.acquisition['vc'], VoltageClampSeries)
        assert isinstance(nwb.acquisition['cyx'], Images)
        assert isinstance(nwb.acquisition['cyx'].images['channel_0000'], GrayscaleImage)
        assert nwb.acquisition['cc'].unit == 'volts'
        assert nwb.stimulus['cc_stimulus'].unit == 'amperes'
        assert len(nwb.intracellular_recordings) == 3
        assert validate(io=io) == []


@pytest.mark.parametrize('backend', ['hdf5', 'zarr'])
def test_raw_validation_and_creation_failure(tmp_path: Path, backend: str) -> None:
    """Reject invalid raw input and discard a failed creation context.

    Args:
        tmp_path: Isolated output directory.
        backend: NWB storage format.
    """
    if backend == 'zarr':
        pytest.importorskip('hdmf_zarr')
    path = tmp_path / ('invalid.nwb' if backend == 'hdf5' else 'invalid.nwb.zarr')
    metadata = dict(identifier='invalid', session_description='Invalid inputs', session_start_time=datetime(2026, 1, 1, tzinfo=UTC))
    electrode = ElectrodeMetadata('e', 'Patch', 'd', 'Amplifier')
    with pytest.raises(ValueError, match='lengths'):
        with NwbStore(path, 'w', metadata=metadata) as store:
            store.add_recording(
                'bad',
                mode='current_clamp',
                response=np.ones(3),
                stimulus=np.ones(2),
                rate_hz=1000.0,
                starting_time=0.0,
                electrode=electrode,
            )
    assert not path.exists()
    with NwbStore(path, 'w', metadata=metadata) as store:
        with pytest.raises(ValueError, match='YX or CYX'):
            store.add_image('volume', np.zeros((2, 3, 4)), axes='ZYX')
        store.add_recording(
            'valid', mode='current_clamp', response=np.ones(3), stimulus=None, rate_hz=1000.0, starting_time=0.0, electrode=electrode
        )
        with pytest.raises(ValueError, match='already exists'):
            store.add_recording(
                'valid', mode='current_clamp', response=np.ones(3), stimulus=None, rate_hz=1000.0, starting_time=0.0, electrode=electrode
            )
    with NwbStore(path) as store:
        with pytest.raises(ValueError, match='bounds'):
            store.get_recording('valid', start=-1)
    with NwbStore(path, 'a') as store:
        with pytest.raises(ValueError, match='creation'):
            store.add_image('later', np.ones((2, 3)), axes='YX')


@pytest.mark.parametrize('backend', ['hdf5', 'zarr'])
def test_import_applies_si_conversion_and_offset(tmp_path: Path, backend: str) -> None:
    """Import standard external series without an application payload.

    Args:
        tmp_path: Isolated output directory.
        backend: NWB storage format.
    """
    from pynwb import NWBFile, NWBHDF5IO
    from pynwb.icephys import CurrentClampStimulusSeries

    if backend == 'zarr':
        pytest.importorskip('hdmf_zarr')
        from hdmf_zarr import NWBZarrIO

        io_class = NWBZarrIO
    else:
        io_class = NWBHDF5IO
    path = tmp_path / ('external.nwb' if backend == 'hdf5' else 'external.nwb.zarr')
    nwb = NWBFile(identifier='external', session_description='External', session_start_time=datetime(2026, 1, 1, tzinfo=UTC))
    device = nwb.create_device(name='device')
    electrode = nwb.create_icephys_electrode(name='electrode', description='Patch', device=device)
    response = CurrentClampSeries(
        name='response',
        data=np.array([1.0, 2.0, 3.0]),
        conversion=0.001,
        offset=0.002,
        unit='volts',
        electrode=electrode,
        rate=1000.0,
        starting_time=0.0,
    )
    stimulus = CurrentClampStimulusSeries(
        name='command',
        data=np.array([1.0, 2.0, 3.0]),
        conversion=1e-12,
        unit='amperes',
        electrode=electrode,
        rate=1000.0,
        starting_time=0.0,
    )
    nwb.add_intracellular_recording(electrode=electrode, stimulus=stimulus, response=response)
    with io_class(str(path), 'w') as io:
        io.write(nwb)
    with NwbStore(path) as store:
        result = store.get_recording('response', start=1)
        np.testing.assert_allclose(result.response, [0.004, 0.005])
        np.testing.assert_allclose(result.stimulus, [2e-12, 3e-12])
