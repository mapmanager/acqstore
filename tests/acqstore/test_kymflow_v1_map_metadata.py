"""Tests for KymFlow v1 experiment-metadata normalization.

v1 metadata is stored loosely. ``map_v1_experiment_metadata`` converts it at the
import boundary so the strict ``ExperimentMetadata`` model never sees v1 shapes.
"""

from __future__ import annotations

import pytest

from acqstore.acq_image.io.kymflow_v1.map import map_v1_experiment_metadata
from acqstore.acq_image.metadata import ExperimentMetadata


@pytest.mark.parametrize(
    ('key', 'raw', 'expected'),
    [
        ('species', None, ''),
        ('species', '  mouse ', 'mouse'),
        ('species', 7, '7'),
        ('age', 30, '30'),
        ('depth', None, None),
        ('depth', '', None),
        ('depth', '   ', None),
        ('depth', '75', 75.0),
        ('depth', 75, 75.0),
        ('depth', 1.5, 1.5),
        ('branch_order', None, None),
        ('branch_order', '', None),
        ('branch_order', '2', 2),
        ('branch_order', '2.0', 2),
        ('branch_order', 2.0, 2),
        ('branch_order', 3, 3),
    ],
)
def test_map_v1_experiment_metadata_converts_lenient_values(
    key: str, raw: object, expected: object
) -> None:
    """Lenient v1 values convert to the exact types ExperimentMetadata requires."""
    mapped = map_v1_experiment_metadata({key: raw})

    assert mapped[key] == expected
    assert type(mapped[key]) is type(expected)
    # The mapped value must pass the strict model unchanged.
    assert getattr(ExperimentMetadata.from_dict(mapped), key) == expected


@pytest.mark.parametrize(
    ('key', 'raw'),
    [
        ('depth', 'deep'),
        ('branch_order', '2.5'),
        ('branch_order', 2.5),
        ('branch_order', 'two'),
    ],
)
def test_map_v1_experiment_metadata_rejects_unconvertible_numbers(key: str, raw: object) -> None:
    with pytest.raises(ValueError, match=key):
        map_v1_experiment_metadata({key: raw})


def test_map_v1_experiment_metadata_passes_unknown_keys_through() -> None:
    """Unknown v1 keys are left for the metadata patch to reject, as before."""
    mapped = map_v1_experiment_metadata({'species': 'rat', 'legacy_field': None})

    assert mapped == {'species': 'rat', 'legacy_field': None}


def test_map_v1_experiment_metadata_empty_and_full_record() -> None:
    assert map_v1_experiment_metadata({}) == {}
    raw = {
        'species': None,
        'genotype': ' wt ',
        'depth': '',
        'branch_order': '3',
        'note': 'ok',
    }
    metadata = ExperimentMetadata.from_dict(map_v1_experiment_metadata(raw))

    assert metadata.species == ''
    assert metadata.genotype == 'wt'
    assert metadata.depth is None
    assert metadata.branch_order == 3
    assert metadata.note == 'ok'
