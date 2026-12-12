"""Export primary/reference TIFFs plus JSON sidecars from a folder.

Loads acquisitions with ``AcqImageList.load_safe`` (folder discovery uses all
allowed import extensions: oir/tif/czi/...). For each loaded file, writes
mirrored outputs under ``oir_folder_path_output``:

- Primary stack: ``{stem}.tif``
- Reference overview (when present): ``{stem}_reference.tif``
- Reference with scan-path overlay (when present): ``{stem}_reference_line.tif``
- Image header metadata: ``{stem}.json`` from ``acq.images.header.as_json_dict()``
- Reference metadata: ``{stem}_reference.json`` from
  ``acq.get_metadata_section("reference_image_metadata").get_values()``

If a file has no reference image, the primary TIFF and primary header JSON are
still written and a warning is logged. If a reference exists but has no scan
path, the plain reference TIFF/JSON are written and the line overlay TIFF is
skipped with a warning. Load warnings from ``load_safe`` and per-file save
errors are reported; the script continues when possible.

Replace the placeholder ``oir_folder_path`` before running. Paths are hardcoded
module variables (no CLI).

Run from the acqstore repo root::

    uv run python scripts/declan_dec_2026/export_oir_primary_and_reference_tif.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from skimage.draw import line as draw_line

from acqstore.acq_image import AcqImageList
from acqstore.utils.logging import get_logger, setup_logging

# --- CONFIGURATION ---
oir_folder_path = Path(
    '/Users/cudmore/data/declan-manuscript-2026/data/pilot-pip-dec-2026/OIRs'
)
oir_folder_path_output = Path(str(oir_folder_path) + '_output')
FOLDER_DEPTH = 4  # matches AcqImageList default; covers ~3 nested levels
OVERWRITE = True
# ---------------------

logger = get_logger(__name__)


def _write_json(path: Path, payload: object, *, overwrite: bool) -> None:
    """Write one JSON sidecar, honoring overwrite.

    Args:
        path: Destination JSON path.
        payload: JSON-serializable object.
        overwrite: Whether to replace an existing file.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is false.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f'JSON exists: {path}')
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2)
        handle.write('\n')


def _save_reference_with_scan_path_line(
    reference: Any,
    path: Path,
    *,
    overwrite: bool,
) -> None:
    """Burn the scan-path polyline onto channel-0 reference pixels and save TIFF.

    AcqStore intentionally does not burn scan paths into ``save_reference_as_tif``.
    This script-local helper draws the path into a display RGB copy and writes it
    with :mod:`tifffile`.

    Args:
        reference: Loaded ``ReferenceImage`` from ``acq.images.reference_image``.
        path: Destination TIFF path (``{stem}_reference_line.tif``).
        overwrite: Whether to replace an existing TIFF.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is false.
        ValueError: If there is no usable scan path.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f'Reference line TIFF exists: {path}')

    plane = np.asarray(reference.get_plane(channel=0).array)
    scan = reference.get_scan_path_plot()
    if scan is None:
        raise ValueError('Reference image has no scan path to overlay')
    x_pixels, y_pixels = scan
    if int(len(x_pixels)) < 2 or int(len(y_pixels)) < 2:
        raise ValueError('Scan path needs at least two points')

    img = plane.astype(np.float64, copy=False)
    lo = float(np.min(img))
    hi = float(np.max(img))
    if hi > lo:
        norm = (img - lo) / (hi - lo)
    else:
        norm = np.zeros_like(img, dtype=np.float64)
    gray = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)

    height, width = rgb.shape[:2]
    color = np.asarray((0, 255, 0), dtype=np.uint8)
    for index in range(int(len(x_pixels)) - 1):
        row0 = int(round(float(y_pixels[index])))
        col0 = int(round(float(x_pixels[index])))
        row1 = int(round(float(y_pixels[index + 1])))
        col1 = int(round(float(x_pixels[index + 1])))
        rows, cols = draw_line(row0, col0, row1, col1)
        in_bounds = (
            (rows >= 0)
            & (rows < height)
            & (cols >= 0)
            & (cols < width)
        )
        rgb[rows[in_bounds], cols[in_bounds]] = color

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, rgb)


def main() -> int:
    """Load a folder via AcqImageList and export mirrored TIFF + JSON sidecars.

    Returns:
        Process exit status. Zero when every loaded file saved successfully
        (missing reference / missing scan path are warnings, not failures).
        Non-zero if load warnings or save failures occurred.
    """
    setup_logging()
    if logging.getLogger().level > logging.WARNING:
        logging.getLogger().setLevel(logging.WARNING)

    root = oir_folder_path.expanduser().resolve()
    output_root = oir_folder_path_output.expanduser().resolve()

    if not root.is_dir():
        logger.error('oir_folder_path is not a directory: %s', root)
        return 1

    print(f'Loading folder: {root}')
    print(f'Output root: {output_root}')
    print(f'FOLDER_DEPTH={FOLDER_DEPTH} OVERWRITE={OVERWRITE}')

    result = AcqImageList.load_safe(
        str(root),
        kind='folder',
        folder_depth=FOLDER_DEPTH,
    )
    images = result.acq_image_list
    load_failed = len(result.warnings)

    for warning in result.warnings:
        logger.warning('Load warning: %s (%s)', warning.message, warning.path)
        print(f'  load warning: {warning.message} ({warning.path})')

    if images.source_root_path is None:
        logger.error('AcqImageList has no source_root_path after folder load')
        return 1

    root_for_rel = Path(images.source_root_path)
    total = len(images)
    print(f'Loaded {total} file(s); load_warnings={load_failed}')

    ok = 0
    no_ref = 0
    no_scan_path = 0
    save_failed = 0

    for idx, acq in enumerate(images):
        rel = Path(acq.path).relative_to(root_for_rel)
        stem = Path(acq.path).stem
        out_dir = output_root / rel.parent
        primary_tif = out_dir / f'{stem}.tif'
        reference_tif = out_dir / f'{stem}_reference.tif'
        reference_line_tif = out_dir / f'{stem}_reference_line.tif'
        header_json = out_dir / f'{stem}.json'
        reference_json = out_dir / f'{stem}_reference.json'
        label = str(rel)

        print(f'[{idx + 1}/{total}] {label}')

        try:
            out_dir.mkdir(parents=True, exist_ok=True)

            acq.save_as_tif(primary_tif, overwrite=OVERWRITE)
            print(f'  wrote primary: {primary_tif}')

            _write_json(
                header_json,
                acq.images.header.as_json_dict(),
                overwrite=OVERWRITE,
            )
            print(f'  wrote header json: {header_json}')

            if acq.images.has_reference_image:
                reference = acq.images.reference_image
                acq.save_reference_as_tif(reference_tif, overwrite=OVERWRITE)
                print(f'  wrote reference: {reference_tif}')

                reference_metadata = acq.get_metadata_section(
                    'reference_image_metadata'
                ).get_values()
                _write_json(
                    reference_json,
                    reference_metadata,
                    overwrite=OVERWRITE,
                )
                print(f'  wrote reference json: {reference_json}')

                if reference is not None and reference.has_scan_path():
                    _save_reference_with_scan_path_line(
                        reference,
                        reference_line_tif,
                        overwrite=OVERWRITE,
                    )
                    print(f'  wrote reference line: {reference_line_tif}')
                else:
                    no_scan_path += 1
                    logger.warning(
                        'No scan path; skipped reference line TIFF: %s',
                        label,
                    )
                    print('  skipped reference line (no scan path)')
            else:
                no_ref += 1
                logger.warning(
                    'No reference image; skipped reference outputs: %s',
                    label,
                )
                print('  skipped reference (none present)')

            ok += 1
        except Exception as exc:
            save_failed += 1
            logger.error('Failed %s: %s', label, exc)
            print(f'  FAILED: {exc}')

    failed = load_failed + save_failed
    print(
        f'Done. ok={ok} no_reference={no_ref} no_scan_path={no_scan_path} '
        f'load_warnings={load_failed} save_failed={save_failed} total_loaded={total}'
    )
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
