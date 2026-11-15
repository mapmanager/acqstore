"""Export the Manning / declan-stall collection with Manning v1 options."""

from __future__ import annotations

import argparse
from pathlib import Path

from acqstore.acq_image.acq_image_list import AcqImageList
from acqstore.acq_image.io.ome_zarr_collection_v1.export_options import (
    MANNING_COLLECTION_V1_EXPORT_OPTIONS,
)
from acqstore.acq_image.io.ome_zarr_collection_v1.exporter import (
    AcqStoreOmeZarrCollectionExporter,
)


def _print_progress(completed: int, total: int, message: str) -> None:
    """Print one short progress line for load or export.

    Args:
        completed: Completed item count.
        total: Total item count.
        message: Short status text.
    """
    print(f'[{completed}/{total}] {message}', flush=True)


def main() -> int:
    """Load Manning acquisitions and export with Manning Collection v1 options.

    Returns:
        Process exit status. Zero indicates successful export.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Acquisition file, folder, or manifest CSV.')
    parser.add_argument('destination', type=Path, help='Destination ending in .ome.zarr.')
    parser.add_argument('--name', help='Optional human-readable collection name.')
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing destination.')
    args = parser.parse_args()

    print(f'Loading source: {args.source}', flush=True)
    images = AcqImageList(
        str(args.source),
        load_images=True,
        load_analysis_csv=True,
    )
    print(f'Loaded {len(images)} file(s)', flush=True)

    print(f'Exporting to: {args.destination}', flush=True)
    destination = AcqStoreOmeZarrCollectionExporter(
        args.destination,
        name=args.name,
        overwrite=args.overwrite,
        options=MANNING_COLLECTION_V1_EXPORT_OPTIONS,
    ).export(images, progress_callback=_print_progress)
    print(destination, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
