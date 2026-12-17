"""End-to-end tests for file acceptance through the KymFlow v1 folder importer.

Each test builds a minimal synthetic v1 folder in ``tmp_path``: one TIFF, a
stem JSON with one ROI and optional metadata, and an optional flow-analysis
JSON carrying the file-level ``accepted`` flag. No real datasets are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from acqstore.acq_image.acq_image import AcqImage
from acqstore.acq_image.io.kymflow_v1.import_folder import import_kymflow_v1_folder

_REL_TIF = "day1/kym.tif"


def _make_v1_folder(
    root: Path,
    *,
    experiment_metadata: dict[str, object] | None,
    flow_analysis: dict[str, object] | None,
) -> Path:
    """Write a synthetic v1 folder and return its root.

    Args:
        root: Parent directory for the v1 folder.
        experiment_metadata: v1 stem ``experiment_metadata`` (omitted when None).
        flow_analysis: v1 ``flow-analysis/<stem>_kymanalysis.json`` content, or
            ``None`` to leave the file out.

    Returns:
        Path of the v1 folder root.
    """
    source = root / "v1"
    tif = source / _REL_TIF
    tif.parent.mkdir(parents=True)
    # Kymograph convention: rows are time (dim0), columns are space (dim1).
    tifffile.imwrite(tif, np.zeros((40, 20), dtype=np.uint8))
    stem: dict[str, object] = {
        "rois": [
            {"id": 1, "dim0_start": 0, "dim0_stop": 30, "dim1_start": 2, "dim1_stop": 15},
        ]
    }
    if experiment_metadata is not None:
        stem["experiment_metadata"] = experiment_metadata
    tif.with_suffix(".json").write_text(json.dumps(stem), encoding="utf-8")
    if flow_analysis is not None:
        flow_dir = tif.parent / "flow-analysis"
        flow_dir.mkdir()
        # v1 flow-analysis JSON always carries an ``analysis_metadata`` object.
        payload = {"analysis_metadata": {}, **flow_analysis}
        (flow_dir / "kym_kymanalysis.json").write_text(json.dumps(payload), encoding="utf-8")
    return source


def _reopen(destination: Path) -> AcqImage:
    return AcqImage(str(destination / _REL_TIF))


def test_rejected_file_with_empty_metadata_survives_import_and_reload(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata={}, flow_analysis={"accepted": False})
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination)

    status = report.files[0]
    assert status.errors == []
    assert status.saved is True
    loaded = _reopen(destination)
    metadata = loaded.get_metadata_section("experiment_metadata")
    assert metadata.accepted is False
    assert loaded.get_schema_row()["accept"] is False
    assert loaded.is_dirty is False
    sidecar = json.loads(Path(loaded.get_sidecar_json_path()).read_text(encoding="utf-8"))
    assert "accepted" not in sidecar
    assert sidecar["experiment_metadata"]["accepted"] is False


def test_lenient_v1_metadata_is_normalized_and_flag_wins(tmp_path: Path) -> None:
    """v1 loose values convert at import; the flow flag overrides a stem key."""
    source = _make_v1_folder(
        tmp_path,
        experiment_metadata={
            "species": None,
            "genotype": " wt ",
            "depth": "",
            "branch_order": "2",
            "accepted": True,
        },
        flow_analysis={"accepted": False},
    )
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination)

    assert report.files[0].errors == []
    metadata = _reopen(destination).get_metadata_section("experiment_metadata")
    assert metadata.species == ""
    assert metadata.genotype == "wt"
    assert metadata.depth is None
    assert metadata.branch_order == 2
    assert metadata.accepted is False


def test_missing_flow_analysis_warns_and_defaults_accepted_true(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata=None, flow_analysis=None)
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination)

    status = report.files[0]
    assert status.errors == []
    assert any("defaulting accepted=True" in warning for warning in status.warnings)
    assert _reopen(destination).get_metadata_section("experiment_metadata").accepted is True


def test_non_bool_flow_flag_is_a_file_error(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata={}, flow_analysis={"accepted": "false"})
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination)

    status = report.files[0]
    assert status.saved is False
    assert any("'accepted' must be bool" in error for error in status.errors)
    assert not Path(f"{destination / _REL_TIF}.json").exists()


def test_dry_run_reports_non_bool_flow_flag_without_writing(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata={}, flow_analysis={"accepted": 1})
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination, dry_run=True)

    status = report.files[0]
    assert report.succeeded is False
    assert any(
        f"Invalid v1 metadata for {_REL_TIF}" in error and "'accepted' must be bool" in error
        for error in status.errors
    )
    # Planning continues after a metadata error so dry-run reports everything.
    assert status.selected_roi_ids == [1]
    assert not destination.exists()


@pytest.mark.parametrize(
    ("experiment_metadata", "message"),
    [
        ({"branch_order": "2.5"}, "branch_order"),
        ({"depth": "deep"}, "depth"),
        ({"not_a_field": "x"}, "not_a_field"),
    ],
)
def test_dry_run_reports_invalid_v1_metadata(
    tmp_path: Path, experiment_metadata: dict[str, object], message: str
) -> None:
    source = _make_v1_folder(
        tmp_path, experiment_metadata=experiment_metadata, flow_analysis={"accepted": True}
    )

    report = import_kymflow_v1_folder(source, tmp_path / "out", dry_run=True)

    errors = report.files[0].errors
    assert report.succeeded is False
    assert any(f"Invalid v1 metadata for {_REL_TIF}" in e and message in e for e in errors)


def test_dry_run_warns_when_accepted_flag_defaults(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata={}, flow_analysis=None)

    report = import_kymflow_v1_folder(source, tmp_path / "out", dry_run=True)

    status = report.files[0]
    assert report.succeeded is True
    assert status.errors == []
    assert [w for w in status.warnings if "defaulting accepted=True" in w] == [
        f"No flow-analysis accepted flag for {_REL_TIF}; defaulting accepted=True"
    ]


def test_real_import_rejects_invalid_metadata_before_copying(tmp_path: Path) -> None:
    source = _make_v1_folder(
        tmp_path, experiment_metadata={"branch_order": "2.5"}, flow_analysis={"accepted": True}
    )
    destination = tmp_path / "out"

    report = import_kymflow_v1_folder(source, destination)

    status = report.files[0]
    assert status.saved is False
    assert status.copied is False
    assert not (destination / _REL_TIF).exists()


def test_real_import_warns_once_when_accepted_flag_defaults(tmp_path: Path) -> None:
    source = _make_v1_folder(tmp_path, experiment_metadata={}, flow_analysis=None)

    report = import_kymflow_v1_folder(source, tmp_path / "out")

    warnings = [w for w in report.files[0].warnings if "defaulting accepted=True" in w]
    assert len(warnings) == 1
