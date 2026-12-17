"""Acquisition-file object for images, metadata, ROIs, and analysis results.

``AcqImage`` is the central per-file object in ``acqstore``. It wraps one
acquisition file, exposes image data through the file-loader API, owns
experiment/image-header metadata, owns the ROI set, and owns the analysis set
for that file. CloudScope GUI views, scripts, and notebooks all use this same
object so analysis behavior does not depend on whether work is done in the GUI
or in Python code.

This module is intended for public scripting use. The most common entry points
are ``AcqImage`` for one file and ``AcqImageList`` for collections of files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from acqstore.schema import ACQ_FILE_LIST_SCHEMA, SchemaDefinition, validate_values_for_schema
from acqstore.utils.logging import get_logger
from .acq_pixels import AcqPixels
from .file_loaders.base_file_loader import BaseFileLoader, ImageHeader
from .file_loaders.in_memory_file_loader import InMemoryFileLoader
from .io.tiff import save_pixels_as_tif
from .io.store_utils import (
    is_s3_path,
    is_zip_store_path,
    join_store_path,
    path_exists,
    read_json_file,
    write_json_file,
    zip_directory_store,
)
from .metadata import ExperimentMetadata, ImageHeaderMetadata, ReferenceImageMetadata
from .roi import ImageBounds, LineROI, RectROI, RoiSet
from .file_loaders.file_loader_factory import create_file_loader
from .supported_import_extensions import (
    DEFAULT_IMPORT_EXTENSIONS,
    add_allowed_import_extension,
    get_allowed_import_extensions,
    get_supported_import_extensions,
    remove_allowed_import_extension,
    reset_allowed_import_extensions,
    set_allowed_import_extensions,
)
from .acq_analysis_set import AcqAnalysisSet
from .analysis.data_provider import AcqImageAnalysisDataProvider
from .analysis.model import AnalysisKey
from .image_contrast import ImageContrast, contrast_clip_min_max
from .tree_rows import (
    ACQ_TREE_ANALYSIS_CHANNEL_FIELD,
    ACQ_TREE_ANALYSIS_NAME_FIELD,
    ACQ_TREE_ANALYSIS_ROI_ID_FIELD,
    ACQ_TREE_PATH_FIELD,
    ACQ_TREE_ROW_ID_FIELD,
    ACQ_TREE_ROW_TYPE_ANALYSIS,
    ACQ_TREE_ROW_TYPE_FIELD,
    ACQ_TREE_ROW_TYPE_FILE,
    build_analysis_tree_row_id,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from acqstore.nwb_io import NwbMetadata
    from .persistence import AcqPersistenceBackend


_ACQIMAGE_SIDECAR_VERSION = 2
_ACQIMAGE_SIDECAR_REQUIRED_KEYS = {
    'version',
    'accepted',
    'rois',
    'experiment_metadata',
    'image_header_metadata',
    'analysis',  # [dict], one dict per item in analysis set
}
# Keys that may appear in the sidecar without being required. They are tolerated
# on load (no "unknown key" warning) and written on save when present.
# To disable image_contrast persistence entirely, comment out 'image_contrast'
# below and the region-marked blocks in _build_sidecar_payload and
# _apply_loaded_sidecar_payload; the in-memory defaults flow continues to work.
_ACQIMAGE_SIDECAR_OPTIONAL_KEYS = {'image_contrast', 'reference_image_metadata'}


def parent_grandparent_folder_names(
    file_path: str,
    *,
    loaded_from_stream: bool,
) -> tuple[str, str]:
    """Return ``(parent_folder_name, grandparent_folder_name)`` for a file path.

    Used for file-list schema fields derived from the acquisition path. Returns
    ``(\"\", \"\")`` when there is no reliable filesystem layout (stream upload,
    unresolvable path, missing parent directory, or I/O errors while checking).

    Args:
        file_path: Path to the acquisition file (typically absolute and resolved).
        loaded_from_stream: When true, the acquisition is not tied to a real
            on-disk file path (e.g. loader opened from a stream); names are empty.

    Returns:
        Two strings suitable for schema ``parent`` / ``grandparent`` (each may be
        empty). Names are :attr:`pathlib.Path.name` of the parent and grandparent
        directories when those directories exist.
    """
    if loaded_from_stream:
        return '', ''
    raw = (file_path or '').strip()
    if not raw:
        return '', ''
    try:
        p = Path(raw).expanduser()
        p = p.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return '', ''

    parent = p.parent
    if not str(parent) or parent == p:
        return '', ''
    try:
        if not parent.is_dir():
            return '', ''
    except OSError:
        return '', ''

    parent_name = parent.name or ''

    gp = parent.parent
    grandparent_name = ''
    if str(gp) and gp != parent:
        try:
            if gp.is_dir():
                grandparent_name = gp.name or ''
        except OSError:
            grandparent_name = ''

    return parent_name, grandparent_name


__all__ = [
    'DEFAULT_IMPORT_EXTENSIONS',
    'get_allowed_import_extensions',
    'get_supported_import_extensions',
    'set_allowed_import_extensions',
    'add_allowed_import_extension',
    'remove_allowed_import_extension',
    'reset_allowed_import_extensions',
    'AcqImage',
    'parent_grandparent_folder_names',
]


class AcqImage:
    """Root object for one acquisition-backed microscopy file.

    An ``AcqImage`` represents one loaded acquisition file and its sidecar state.
    It owns the file loader, metadata sections, ROI set, image-contrast state,
    and ``AcqAnalysisSet`` for this file. It is the preferred starting point for
    scripts and notebooks that need to load one file, set physical units, manage
    ROIs, run analysis, or save results. Consuming GUIs may wrap the same object.

    The constructor loads image-header information from the source file and then
    attempts to hydrate persisted sidecar state from ``<source-file>.json`` when
    that file exists. Calling :meth:`save` writes the sidecar JSON and analysis
    CSV files next to the source file.

    Array conventions:
        Two-dimensional image arrays use ``(Y, X)`` order, which corresponds to
        ``(rows, columns)``. For line-scan kymographs, AcqStore interprets ``Y``
        as time/line index and ``X`` as distance along the sampled line. ROI
        bounds use the same row/column coordinate system.

    Physical units:
        Quantitative analysis depends on correct Y/X pixel spacing. Read spacing
        with :meth:`get_image_physical_units`. Edit calibration through the
        ``acq_image_header`` metadata section
        (``physical_unit_y`` / ``physical_unit_x`` and matching labels), then
        :meth:`save`.

    Examples:
        Load a file, access the default channel, crop the first ROI, and inspect
        physical pixel spacing::

            from acqstore.acq_image import AcqImage

            acq = AcqImage("example.tif")
            channel = acq.get_default_channel()
            roi_id = acq.get_default_roi()
            if channel is not None and roi_id is not None:
                roi_image = acq.get_roi_image(channel, roi_id)
                step_y, step_x = acq.get_image_physical_units()

            header = acq.get_metadata_section("acq_image_header")
            header.update_values(
                {
                    "physical_unit_y": 0.002,
                    "physical_unit_x": 0.2,
                    "physical_label_y": "s",
                    "physical_label_x": "um",
                }
            )
            acq.save()

    Args:
        path: Filesystem path for one supported acquisition file.

    Raises:
        ValueError: If the file extension is not a supported acquisition format.
    """

    def __init__(
        self,
        path: str,
        *,
        load_images: bool = True,
        load_analysis_csv: bool = True,
    ):
        """Create and hydrate an acquisition file object.

        The source file is opened through the appropriate file loader, default
        metadata/ROI/analysis containers are created, and sidecar JSON is loaded
        when present. The constructor does not run analysis.

        Args:
            path: Filesystem path for this acquisition file.
            load_images: When true, materialize primary image pixels during
                construction. When false, only header/reference/sidecar state is
                loaded and callers must use :meth:`load_images` or
                :meth:`load_lazy_data` before reading primary pixels.
            load_analysis_csv: When true, load analysis CSV result tables during
                construction. Analysis JSON summaries are always loaded.

        Raises:
            ValueError: If the file extension is not a supported acquisition format.
        """
        if is_s3_path(path):
            self.path = str(path).rstrip('/')
        else:
            self.path = str(Path(path).expanduser().resolve(strict=False))

        images = create_file_loader(self.path)
        from .file_loaders.nwb_file_loader import NwbFileLoader

        is_nwb = isinstance(images, NwbFileLoader)
        self._initialize(
            images=images,
            load_images=load_images,
            load_analysis_csv=load_analysis_csv,
            load_persisted_state=True,
            is_memory_backed=False,
            file_id=f"{self.path}#{images.member_id}" if is_nwb else None,
            display_name=images.member.display_name if is_nwb else None,
        )

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        *,
        axes: Sequence[str],
        source_id: str,
        axis_spacing: Mapping[str, float] | None = None,
        axis_units: Mapping[str, str] | None = None,
        load_images: bool = True,
    ) -> Self:
        """Create an acquisition backed by an existing in-memory NumPy array.

        This factory does not read or write a source file or sidecar. The original
        array is retained without copying. Explicit exports such as
        :meth:`save_as_tif` and :meth:`save_as_ome_zarr` remain available, while
        implicit :meth:`save` is rejected because no persistence destination exists.

        Args:
            data: Nonempty array with a real integer or floating dtype.
            axes: Explicit dimensions, exactly YX, CYX, ZYX, or CZYX.
            source_id: Nonempty logical identity for this in-memory acquisition.
            axis_spacing: Optional finite positive spacing keyed by declared axis.
            axis_units: Optional nonempty physical unit labels keyed by declared axis.
            load_images: Whether to create the normalized :class:`AcqPixels`
                wrapper immediately. The source array remains in memory either way.

        Returns:
            A fully initialized in-memory acquisition model.

        Raises:
            TypeError: If data is not a NumPy array.
            ValueError: If dtype, axes, shape, source identity, or metadata is invalid.
        """
        images = InMemoryFileLoader(
            data,
            axes,
            source_id=source_id,
            axis_spacing=axis_spacing,
            axis_units=axis_units,
        )
        instance = cls.__new__(cls)
        instance.path = images.path
        instance._initialize(
            images=images,
            load_images=load_images,
            load_analysis_csv=False,
            load_persisted_state=False,
            is_memory_backed=True,
        )
        return instance

    @classmethod
    def from_synthetic(
        cls,
        shape: Sequence[int],
        *,
        axes: Sequence[str],
        source_id: str,
        dtype: np.dtype | str | type = np.uint16,
        axis_spacing: Mapping[str, float] | None = None,
        axis_units: Mapping[str, str] | None = None,
    ) -> Self:
        """Create a deterministic coordinate-coded in-memory acquisition.

        The generic pattern proves axis selection, spatial addressing, dtype, and
        metadata behavior. It is not a scientific simulation.

        Args:
            shape: Positive sizes corresponding exactly to axes.
            axes: Explicit dimensions, exactly YX, CYX, ZYX, or CZYX.
            source_id: Nonempty logical identity for this synthetic acquisition.
            dtype: Real NumPy integer or floating output dtype. Defaults to uint16.
            axis_spacing: Optional finite positive spacing keyed by declared axis.
            axis_units: Optional nonempty physical unit labels keyed by declared axis.

        Returns:
            A loaded in-memory AcqImage with deterministic pixels.

        Raises:
            ValueError: If axes, shape, dtype, source identity, or metadata is invalid.
        """
        from .synthetic import synthetic_pixels

        data = synthetic_pixels(axes, shape, dtype=dtype)
        return cls.from_array(
            data,
            axes=axes,
            source_id=source_id,
            axis_spacing=axis_spacing,
            axis_units=axis_units,
        )

    def _initialize(
        self,
        *,
        images: BaseFileLoader,
        load_images: bool,
        load_analysis_csv: bool,
        load_persisted_state: bool,
        is_memory_backed: bool,
        persistence_backend: AcqPersistenceBackend | None = None,
        file_id: str | None = None,
        display_name: str | None = None,
    ) -> None:
        """Initialize state shared by file-backed, NWB-backed, and memory construction.

        Args:
            images: Pixel/header loader for the acquisition.
            load_images: Whether primary pixels should be materialized now.
            load_analysis_csv: Whether lazy tabular analysis results should be
                materialized while persisted JSON is hydrated.
            load_persisted_state: Whether persisted JSON state should be loaded.
            is_memory_backed: Whether no source persistence destination exists.
            persistence_backend: Optional explicit non-pixel persistence backend.
                When omitted, AcqStore selects the existing sidecar/native-Zarr
                backend from ``self.path``.
            file_id: Optional logical identity distinct from the physical source
                path, used by container formats such as NWB.
            display_name: Optional human-readable name distinct from the physical
                container filename.

        Returns:
            None.
        """
        from .persistence import create_persistence_backend

        self._accept = True
        self._accept_dirty = False
        self._is_memory_backed = is_memory_backed
        self._file_id = file_id or self.path
        self._display_name = display_name
        self._persistence_backend = persistence_backend or create_persistence_backend(
            self.path,
            is_memory_backed=is_memory_backed,
            file_loader=images,
        )
        self._images = images
        # ``_images`` is the source-file loader and owns header/reference access.
        # ``_pixels`` is the normalized AcqPixels wrapper and exists only while
        # primary image pixels are intentionally loaded. Clearing it on unload is
        # critical because it can otherwise keep a second reference to large arrays.
        self._pixels: AcqPixels | None = None
        self._load_analysis_csv_on_sidecar_load = bool(load_analysis_csv)
        self._experimental_metadata = ExperimentMetadata()
        self._image_header_metadata = ImageHeaderMetadata(self._images.header, self._apply_image_header)
        self._reference_image_metadata: ReferenceImageMetadata | None = None
        self._rois = RoiSet(self._infer_image_bounds())
        self._acq_analysis_set = AcqAnalysisSet(
            self.path,
            data_provider=AcqImageAnalysisDataProvider(self),
        )
        self._image_contrasts: dict[int, ImageContrast] = {}
        self._image_contrast_dirty = False

        if load_persisted_state and self._persistence_backend is not None:
            self._persistence_backend.load_sidecar(self)

        if load_images:
            self.load_images()

    @property
    def file_id(self) -> str:
        """Return the stable logical identifier for this acquisition.

        Returns:
            The source path for ordinary files, or a container-qualified logical
            ID for formats such as NWB that hold multiple AcqImages.
        """
        return self._file_id

    @property
    def is_memory_backed(self) -> bool:
        """Return whether this acquisition was constructed from an in-memory array."""
        return self._is_memory_backed

    @property
    def name(self) -> str:
        """Return a human-readable display name for this acquisition.

        Returns:
            The logical member name when supplied by a container loader,
            otherwise the source filename.
        """
        return self._display_name or Path(self.path).name

    @property
    def accept(self) -> bool:
        """Return whether this acquisition file is marked accepted.

        Returns:
            ``True`` when the file is accepted, otherwise ``False``.
        """
        return bool(self._accept)

    def set_accept(self, value: bool) -> None:
        """Set file acceptance and mark dirty when the value changes.

        Same-value updates are no-ops and do not mark the file dirty (important
        for GUI checkbox re-entrancy). Loaders and import paths should use
        :meth:`_set_accept` with ``mark_dirty=False`` instead.

        Args:
            value: New acceptance flag.

        Raises:
            TypeError: If ``value`` is not a ``bool``.
        """
        if not isinstance(value, bool):
            raise TypeError(f'accept must be bool, got {type(value).__name__}')
        self._set_accept(value, mark_dirty=True)

    def _set_accept(self, value: bool, *, mark_dirty: bool) -> None:
        """Assign acceptance without or with dirty tracking.

        Args:
            value: New acceptance flag (coerced with ``bool``).
            mark_dirty: When ``True``, mark accept dirty if the value changes.
        """
        new_value = bool(value)
        if self._accept == new_value:
            return
        self._accept = new_value
        if mark_dirty:
            self._accept_dirty = True

    @property
    def is_dirty(self) -> bool:
        """Return whether this file has unsaved changes."""
        dirty_sections = (
            self._rois.is_dirty()
            or self._acq_analysis_set.is_dirty()
            or getattr(self, '_image_contrast_dirty', False)
            or getattr(self, '_accept_dirty', False)
            or self._experimental_metadata.is_dirty()
            or self._image_header_metadata.is_dirty()
        )
        # Do not force-decode reference pixels just to check dirty state.
        if self._reference_image_metadata is not None:
            dirty_sections = dirty_sections or self._reference_image_metadata.is_dirty()
        return dirty_sections

    def save(self) -> None:
        """Persist metadata, ROIs, contrast state, and analysis results.

        ``save`` writes the JSON sidecar for this acquisition and asks the
        analysis set to write CSV result files. It then marks metadata sections,
        ROI state, contrast state, and analysis state as clean.

        Notes:
            Source image pixels are not modified. Analysis CSV files are written
            by analysis type, while per-file state is stored in the sidecar JSON.
        """

        self._require_file_backed('save sidecar and analysis state')
        if (
            self._persistence_backend is not None
            and not self._persistence_backend.supports_source_save
        ):
            raise RuntimeError(
                'NWB-backed AcqImages are read/import objects. In-place NWB mutation '
                'is not supported; use save_nwb() or save_nwb_collection() for an '
                'explicit export.'
            )

        # save one json file for each acq image
        self.save_sidecar_json()

        # save the analysis results to csv files (one file per analysis type)
        self._acq_analysis_set.save_results_df(self.path)

        # set dirty flags to false
        self._mark_clean_after_save()

    @classmethod
    def from_nwb(
        cls,
        path: str | Path,
        *,
        load_images: bool = False,
        load_analysis_csv: bool = False,
        remote_cache_dir: str | Path | None = None,
    ) -> Self:
        """Load one local or read-only remote NWB source.

        Args:
            path: Local NWB path, public HTTPS URL, or supported ``dandi://`` URI.
            load_images: Whether to materialize primary pixels before returning.
            load_analysis_csv: Whether to materialize analysis tables before
                returning.
            remote_cache_dir: Optional persistent byte-range cache directory for
                remote reads.

        Returns:
            NWB-backed AcqImage, lazy by default.
        """
        from acqstore.nwb_io import load_nwb

        return load_nwb(
            path,
            load_images=load_images,
            load_analysis_csv=load_analysis_csv,
            remote_cache_dir=remote_cache_dir,
        )

    def save_as_nwb(
        self,
        path: str | Path,
        *,
        metadata: NwbMetadata | None = None,
        overwrite: bool = False,
    ) -> None:
        """Explicitly export this AcqImage to a new local NWB file.

        Args:
            path: Destination local ``.nwb`` path.
            metadata: Optional structured NWB metadata.
            overwrite: Whether an existing destination may be replaced.

        Returns:
            None.
        """
        from acqstore.nwb_io import save_nwb

        save_nwb(self, path, metadata=metadata, overwrite=overwrite)

    def export_web(
        self,
        destination: str | Path,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Export this acquisition as an AcqStore Web AcqImage v1 package.

        The implementation lives in :mod:`acqstore.acq_image.web_export` so the
        core acquisition class remains independent of frontend/export details.
        """
        from .web_export import export_acq_image

        return export_acq_image(self, destination, overwrite=overwrite)

    def save_native_zarr(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        zarr_format: int = 3,
    ) -> None:
        """Persist this acquisition as one acqstore-native OME-Zarr store.

        The image portion is written as an OME-NGFF/OME-Zarr-compatible group.
        CloudScope/acqstore-specific state is embedded under ``acqstore/`` so
        standards-aware tools can ignore it while acqstore can round-trip it.
        Existing :meth:`save` sidecar behavior is intentionally unchanged.

        Args:
            path: Destination store path, typically ending in ``.cs.ome.zarr``
                or ``.cs.ome.zarr.zip``. Local paths and ``s3://`` stores are
                supported by the OME-Zarr writer backend.
            overwrite: Whether to replace an existing local destination store.
            zarr_format: Target Zarr format. ``3`` writes NGFF 0.5; ``2``
                writes NGFF 0.4.

        Returns:
            None.
        """
        dest = str(path).rstrip('/')
        if is_zip_store_path(dest):
            if is_s3_path(dest):
                raise ValueError('ZIP-backed native Zarr writes are only supported for local paths')
            import tempfile

            with tempfile.TemporaryDirectory(prefix='acqstore_native_zarr_') as tmpdir:
                tmp_store = Path(tmpdir) / Path(dest[:-4]).name
                self._save_native_zarr_directory(tmp_store, overwrite=True, zarr_format=zarr_format)
                zip_directory_store(tmp_store, dest, overwrite=overwrite)
            self._mark_clean_after_save()
            return

        self._save_native_zarr_directory(dest, overwrite=overwrite, zarr_format=zarr_format)
        self._mark_clean_after_save()

    def _save_native_zarr_directory(
        self,
        path: str | Path,
        *,
        overwrite: bool,
        zarr_format: int,
    ) -> None:
        """Write one native directory-style OME-Zarr store.

        Args:
            path: Local directory or ``s3://`` store destination.
            overwrite: Whether to replace an existing local destination.
            zarr_format: Target Zarr format, ``3`` or ``2``.

        Returns:
            None.
        """
        from .io.native_analysis_resources import write_native_analysis_resources

        self.pixels.to_ome_zarr(path, overwrite=overwrite, zarr_format=zarr_format)
        write_json_file(join_store_path(path, 'acqstore', 'acq_image.json'), self._build_sidecar_payload())
        analyses = write_native_analysis_resources(self._acq_analysis_set, str(path))
        write_json_file(
            join_store_path(path, 'acqstore', 'manifest.json'),
            {
                'format': 'acqstore-native-ome-zarr',
                'version': 2,
                'image_group': '.',
                'sidecar': 'acqstore/acq_image.json',
                'zarr_format': int(zarr_format),
                'analyses': analyses,
            },
        )

    def save_as_ome_zarr(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        zarr_format: int = 3,
    ) -> None:
        """Export this acquisition as pure OME-Zarr without acqstore sidecars.

        Args:
            path: Destination ``.ome.zarr`` or ``.ome.zarr.zip`` path. Local
                paths and ``s3://`` stores are supported by the writer backend.
            overwrite: Whether to replace an existing local destination store.
            zarr_format: Target Zarr format. ``3`` writes NGFF 0.5; ``2``
                writes NGFF 0.4.

        Returns:
            None.
        """
        self.pixels.to_ome_zarr(
            path,
            overwrite=overwrite,
            zarr_format=zarr_format,
            include_acqstore_pixels=False,
        )

    def save_as_tif(
        self,
        path: str | Path,
        *,
        imagej_metadata: bool = True,
        overwrite: bool = False,
    ) -> None:
        """Export this acquisition's full pixel array to a TIFF file.

        Args:
            path: Explicit TIFF destination filename. No automatic filename is
                generated.
            imagej_metadata: When true, ask tifffile to include ImageJ/Fiji
                metadata for physical scale/time fields when available.
            overwrite: Whether to replace an existing TIFF file.

        Returns:
            None.
        """
        save_pixels_as_tif(
            self.pixels,
            path,
            imagej_metadata=imagej_metadata,
            overwrite=overwrite,
        )

    def _reference_acq_pixels(self) -> AcqPixels:
        """Return the reference/overview image normalized as :class:`AcqPixels`."""
        reference = self._images.reference_image
        if reference is None:
            raise ValueError(f'Acquisition has no reference image: {self.path}')

        data = np.asarray(reference.array)
        dims = tuple(str(dim).upper() for dim in reference.dims)
        if data.ndim != len(dims):
            raise ValueError(
                'Reference image array rank does not match dimensions: '
                f'shape={data.shape}, dims={dims!r}'
            )

        scales = {str(key).upper(): value for key, value in dict(reference.coord_scales).items()}
        labels = {str(key).upper(): value for key, value in dict(reference.coord_units).items()}
        physical_units: list[float] = []
        physical_labels: list[str] = []
        for dim in dims:
            raw_scale = scales.get(dim, 1.0)
            try:
                scale = float(raw_scale)
            except (TypeError, ValueError):
                scale = 1.0
            if not np.isfinite(scale) or scale <= 0.0:
                scale = 1.0
            physical_units.append(scale)
            label = str(labels.get(dim, 'Pixels')).strip()
            physical_labels.append(label or 'Pixels')

        header = ImageHeader(
            path=self.path,
            shape=tuple(int(size) for size in data.shape),
            dims=dims,
            sizes={dim: int(data.shape[index]) for index, dim in enumerate(dims)},
            dtype=data.dtype,
            num_channels=int(reference.num_channels),
            num_scenes=1,
            physical_units=tuple(physical_units),
            physical_units_labels=tuple(physical_labels),
        )
        return AcqPixels(
            data=data,
            header=header,
            source_path=self.path,
        )

    def save_reference_as_ome_zarr(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
        zarr_format: int = 3,
    ) -> None:
        """Export the complete reference image as pure OME-Zarr.

        Raises:
            ValueError: If this acquisition has no valid reference image.
        """
        self._reference_acq_pixels().to_ome_zarr(
            path,
            overwrite=overwrite,
            zarr_format=zarr_format,
            include_acqstore_pixels=False,
        )

    def save_reference_as_tif(
        self,
        path: str | Path,
        *,
        imagej_metadata: bool = True,
        overwrite: bool = False,
    ) -> None:
        """Export the complete reference-image array to a TIFF file.

        The exported pixels do not include scan-path or line-ROI overlays.
        Reference-image calibration uses the same normalized ``AcqPixels``
        representation as :meth:`save_reference_as_ome_zarr`.
        """
        save_pixels_as_tif(
            self._reference_acq_pixels(),
            path,
            imagej_metadata=imagej_metadata,
            overwrite=overwrite,
        )

    def _mark_clean_after_save(self) -> None:
        """Clear dirty flags after a successful save."""
        self._rois.set_clean()
        self._acq_analysis_set.set_clean()
        self._image_contrast_dirty = False
        self._accept_dirty = False
        for section in self.get_metadata_sections():
            section.set_clean()

    def _require_file_backed(self, operation: str) -> None:
        """Reject implicit filesystem operations for an in-memory acquisition."""
        if self._is_memory_backed:
            raise RuntimeError(
                f'Cannot {operation} for in-memory acquisition {self.file_id!r}; '
                'use an explicit export method with a destination path instead.'
            )

    def get_sidecar_json_path(self) -> str:
        """Return sidecar JSON path for this acquisition file.

        Returns:
            Sidecar path using full acquisition filename with extension plus
            ``.json`` suffix (for example, ``image.tif.json``).
        """
        self._require_file_backed('resolve a sidecar path')
        return str(Path(f'{self.path}.json'))

    def _build_sidecar_payload(self) -> dict[str, object]:
        """Build sidecar JSON payload for this acquisition file.

        Returns:
            JSON-serializable sidecar payload.
        """
        payload: dict[str, object] = {
            'version': _ACQIMAGE_SIDECAR_VERSION,
            'accepted': bool(self._accept),
            'rois': self._rois.to_list(),
            'experiment_metadata': self._experimental_metadata.to_dict(),
            'image_header_metadata': self._image_header_metadata.get_values(),

            'analysis': self._acq_analysis_set.serialize_json_analysis(),
        }
        # region image_contrast persistence
        # Comment out this region (and the matching one in
        # _apply_loaded_sidecar_payload) to disable image_contrast persistence;
        # in-memory defaults seeded by PrimaryPlaneLoaded continue to work.
        payload['image_contrast'] = self._serialize_image_contrast_for_sidecar()
        # endregion image_contrast persistence
        if self._images.has_reference_image:
            payload['reference_image_metadata'] = self._get_reference_image_metadata().get_values()
        return payload

    def _serialize_image_contrast_for_sidecar(self) -> dict[str, dict[str, object]]:
        """Return ``{str(channel): {...}}`` for the current ``_image_contrasts``.

        Returns:
            JSON-serializable mapping from stringified channel index to contrast
            fields. Empty dict when no entries exist (keeps file format predictable).
        """
        out: dict[str, dict[str, object]] = {}
        for channel, contrast in sorted(self._image_contrasts.items()):
            out[str(int(channel))] = {
                'color_lut': str(contrast.color_lut),
                'value_min': int(contrast.value_min),
                'value_max': int(contrast.value_max),
                'img_min': int(contrast.img_min),
                'img_max': int(contrast.img_max),
            }
        return out

    def _apply_loaded_sidecar_payload(self, payload: dict[str, object]) -> None:
        """Apply validated sidecar payload to runtime state.

        Args:
            payload: Parsed and validated sidecar payload.
        """
        rois_obj = payload['rois']
        if not isinstance(rois_obj, list):
            raise ValueError("Sidecar field 'rois' must be a list")
        if any(not isinstance(item, dict) for item in rois_obj):
            raise ValueError("Sidecar field 'rois' must contain dict entries")

        exp_obj = payload['experiment_metadata']
        if exp_obj is not None and not isinstance(exp_obj, dict):
            raise ValueError("Sidecar field 'experiment_metadata' must be an object")

        self._set_accept(bool(payload['accepted']), mark_dirty=False)
        self._accept_dirty = False
        self._rois.from_list(rois_obj)
        self._experimental_metadata = ExperimentMetadata.from_dict(exp_obj)
        self._apply_image_header_metadata_from_sidecar(payload['image_header_metadata'])
        if 'reference_image_metadata' in payload:
            self._apply_reference_image_metadata_from_sidecar(payload['reference_image_metadata'])

        analysis_obj = payload['analysis']
        if not isinstance(analysis_obj, list):
            raise ValueError("Sidecar field 'analysis' must be a list")
        self._acq_analysis_set.load_json_analysis(analysis_obj)
        if self._load_analysis_csv_on_sidecar_load:
            self.load_analysis_csv()

        # region image_contrast persistence
        # Comment out this region (and the matching one in
        # _build_sidecar_payload) to disable image_contrast persistence;
        # in-memory defaults seeded by PrimaryPlaneLoaded continue to work.
        self._image_contrasts = self._parse_image_contrast_from_sidecar(
            payload.get('image_contrast', {})
        )
        self._image_contrast_dirty = False
        # endregion image_contrast persistence

    def _parse_image_contrast_from_sidecar(
        self,
        raw: object,
    ) -> dict[int, ImageContrast]:
        """Parse a sidecar ``image_contrast`` value into the in-memory dict.

        Args:
            raw: Value read from ``payload.get('image_contrast', {})``.

        Returns:
            Mapping from integer channel index to :class:`ImageContrast`.
            Returns an empty dict (with a warning) when the payload is malformed
            so a broken sidecar entry never blocks loading other state.
        """
        if not isinstance(raw, dict):
            logger.warning(
                "Sidecar field 'image_contrast' must be an object for %s; ignoring",
                self.path,
            )
            return {}
        result: dict[int, ImageContrast] = {}
        for key, value in raw.items():
            try:
                channel = int(str(key), 10)
            except (TypeError, ValueError):
                logger.warning(
                    "Skipping image_contrast entry with non-int channel key %r in %s",
                    key,
                    self.path,
                )
                continue
            if not isinstance(value, dict):
                logger.warning(
                    "Skipping image_contrast entry for channel %s in %s: value is not an object",
                    channel,
                    self.path,
                )
                continue
            try:
                result[channel] = ImageContrast(
                    color_lut=str(value['color_lut']),
                    value_min=int(value['value_min']),
                    value_max=int(value['value_max']),
                    img_min=int(value['img_min']),
                    img_max=int(value['img_max']),
                )
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping malformed image_contrast entry for channel %s in %s: %s",
                    channel,
                    self.path,
                    exc,
                )
        return result

    def save_sidecar_json(self) -> None:
        """Persist sidecar JSON for this acquisition file."""
        sidecar_path = Path(self.get_sidecar_json_path())
        payload = self._build_sidecar_payload()
        sidecar_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding='utf-8',
        )

    def load_sidecar_json(self) -> None:
        """Load sidecar JSON into runtime state when present.

        Invalid sidecar content is ignored with a warning.
        """
        sidecar_path = Path(self.get_sidecar_json_path())
        if not sidecar_path.is_file():
            return
        try:
            self._load_sidecar_payload(
                json.loads(sidecar_path.read_text(encoding='utf-8')),
                source=str(sidecar_path),
            )
        except Exception as exc:  # pragma: no cover - validated in tests
            logger.warning('Failed to load sidecar JSON for %s: %s', self.path, exc)

    def load_native_zarr_sidecar_json(self) -> None:
        """Load embedded acqstore state from a native ``.cs.ome.zarr`` store.

        Native acqstore stores are written by this package, so malformed or
        missing embedded sidecar state is a format bug and must fail fast.
        """
        sidecar_path = join_store_path(self.path, 'acqstore', 'acq_image.json')
        if not path_exists(sidecar_path):
            raise FileNotFoundError(f'Native Zarr sidecar is missing: {sidecar_path}')
        self._load_sidecar_payload(read_json_file(sidecar_path), source=str(sidecar_path))

    def _load_sidecar_payload(self, raw: object, *, source: str) -> None:
        """Validate and apply one sidecar payload from an external or embedded source."""
        if not isinstance(raw, dict):
            raise ValueError('Sidecar JSON payload must be an object')

        missing = sorted(_ACQIMAGE_SIDECAR_REQUIRED_KEYS - set(raw.keys()))
        if missing:
            raise ValueError(f'Sidecar JSON missing required keys: {missing}')

        extra = sorted(
            set(raw.keys())
            - _ACQIMAGE_SIDECAR_REQUIRED_KEYS
            - _ACQIMAGE_SIDECAR_OPTIONAL_KEYS
        )
        if extra:
            logger.warning('Ignoring unknown AcqImage sidecar keys for %s: %s', source, extra)

        version = raw['version']
        if version != _ACQIMAGE_SIDECAR_VERSION:
            raise ValueError(
                f'Unsupported AcqImage sidecar version {version!r}; '
                f'expected {_ACQIMAGE_SIDECAR_VERSION!r}'
            )

        self._apply_loaded_sidecar_payload(raw)

    @property
    def pixels(self) -> AcqPixels:
        """Return loaded pixels plus OME/NGFF-style acquisition metadata.

        Accessing this property is an explicit lazy-load trigger for scripting
        compatibility. CloudScope runtime code should use
        :meth:`load_lazy_data` through its controller before publishing file
        selection state, then views should read already-loaded data through the
        file-loader APIs.

        Returns:
            Loaded :class:`AcqPixels` wrapper.
        """
        if getattr(self, '_pixels', None) is None:
            self.load_images()
        assert self._pixels is not None
        return self._pixels

    @property
    def images(self) -> BaseFileLoader:
        """Return the file-loader image access object.

        The loader owns source pixel access and image-header metadata. Scripts
        may use it for direct image access when they need full slices or loader
        details; analysis code should usually use :meth:`get_roi_image` through
        ``AnalysisDataProvider`` instead.
        """
        return self._images

    @property
    def images_loaded(self) -> bool:
        """Return whether primary image pixels and ``AcqPixels`` are loaded."""
        return self._pixels is not None

    @property
    def analysis_csv_loaded(self) -> bool:
        """Return whether analysis CSV result tables are currently loaded."""
        return self._acq_analysis_set.results_csv_loaded()

    @property
    def is_fully_loaded(self) -> bool:
        """Return whether all lazy primary image and analysis CSV data are loaded."""
        return self.images_loaded and self.analysis_csv_loaded

    def pixels_loaded(self) -> bool:
        """Return whether primary image pixels are loaded.

        Compatibility wrapper for older CloudScope code. New code should use
        :attr:`images_loaded`.
        """
        return self.images_loaded

    def load_images(self) -> None:
        """Load primary image pixels using the same path used by eager init.

        Returns:
            None.
        """
        if self._pixels is None:
            self._pixels = self._images.load_pixels()

    def unload_images(self) -> None:
        """Unload primary image pixels and clear the normalized pixel wrapper.

        Reference images, file headers, ROI state, experiment metadata, and
        analysis JSON summaries remain loaded.
        """
        self._images.unload_image_data()
        self._pixels = None

    def load_analysis_csv(self, *, only: list[AnalysisKey] | None = None) -> None:
        """Load lazy tabular analysis results from the configured persistence backend.

        The public method name is retained for compatibility even though NWB
        stores the same logical tables as ``DynamicTable`` objects rather than
        CSV files.

        Args:
            only: Hydrate only these inputs, preserving other in-memory results
                and dirty flags. Omit for the usual full reload.

        Returns:
            None.

        Raises:
            RuntimeError: If the acquisition has no file-backed persistence
                source.
        """
        self._require_file_backed('load analysis CSV state')
        if self._persistence_backend is None:
            raise RuntimeError(f'No persistence backend is configured for {self.file_id!r}')
        if only is None:
            self._persistence_backend.load_analysis_tables(self._acq_analysis_set)
            return
        # Persistence backends clear their destination. Stage reads separately
        # so a missing input cannot overwrite an unsaved analysis on another ROI.
        current = self._acq_analysis_set
        staged = current.empty_result_copy()
        self._persistence_backend.load_analysis_tables(staged)
        for key in only:
            table = staged.get_required(key).result.table
            if table is None:
                raise ValueError(f'Missing saved analysis table for {key}')
            target = current.get_required(key)
            if target.result.table is not None and target.is_dirty():
                continue
            get_events = getattr(target, "get_events", None)
            if target.is_dirty() and callable(get_events) and get_events():
                if target.result.table is None:
                    target.table_with_bookkeeping()
                continue
            target.result.table = table
            target.after_result_table_loaded()

    def unload_analysis_csv(self) -> None:
        """Unload all analysis CSV-backed result tables from child analyses."""
        self._acq_analysis_set.unload_results_dfs()

    def load_lazy_data(
        self,
        *,
        load_images: bool = True,
        load_analysis_csv: bool = True,
    ) -> None:
        """Load selected lazy data categories for this acquisition.

        Args:
            load_images: Load primary image pixels when true.
            load_analysis_csv: Load analysis CSV result tables when true.
        """
        if load_images:
            self.load_images()
        if load_analysis_csv:
            self.load_analysis_csv()

    def unload_lazy_data(
        self,
        *,
        unload_images: bool = True,
        unload_analysis_csv: bool = True,
    ) -> None:
        """Unload selected lazy data categories for this acquisition.

        Args:
            unload_images: Unload primary image pixels when true.
            unload_analysis_csv: Unload analysis CSV result tables when true.
        """
        if unload_analysis_csv:
            self.unload_analysis_csv()
        if unload_images:
            self.unload_images()

    def load_image_data(self) -> None:
        """Compatibility wrapper for :meth:`load_images`."""
        self.load_images()

    @property
    def rois(self) -> RoiSet:
        """Return the ROI set for this acquisition.

        ROIs are shared across channels for one ``AcqImage``. Rectangular ROI
        bounds use the same row/column coordinate system as ``(Y, X)`` image
        arrays. Mutating ROIs marks the file dirty and may invalidate analysis
        associated with the edited ROI.
        """
        return self._rois

    def get_image_contrast(self, channel: int) -> ImageContrast | None:
        """Return the current contrast state for one channel.

        Args:
            channel: Zero-based channel index.

        Returns:
            Stored :class:`ImageContrast` for ``channel``, or ``None`` when no
            entry exists (no plane has been provided yet).
        """
        return self._image_contrasts.get(int(channel))

    def set_image_contrast(self, channel: int, contrast: ImageContrast) -> None:
        """Set the contrast state for one channel and mark the file dirty.

        Args:
            channel: Zero-based channel index.
            contrast: New contrast snapshot. A copy is stored.
        """
        self._image_contrasts[int(channel)] = contrast.copy()
        self._image_contrast_dirty = True

    def ensure_image_contrast_from_plane(
        self,
        channel: int,
        plane: np.ndarray,
        *,
        default_color_lut: str,
        percentile_low: float,
        percentile_high: float,
    ) -> ImageContrast:
        """Return the channel's contrast, seeding from ``plane`` when missing.

        Seeding uses :func:`contrast_clip_min_max` for ``value_min``/``value_max``
        and the raw plane min/max for ``img_min``/``img_max``. The default
        seeding path does NOT mark the file dirty (only :meth:`set_image_contrast`
        does), so loading a file and viewing every channel never produces an
        unsolicited save prompt.

        Args:
            channel: Zero-based channel index.
            plane: 2D ndarray ``(Y, X)`` supplied by the caller. AcqImage never
                decodes its own slice for contrast.
            default_color_lut: LUT identifier used when no entry exists yet.
            percentile_low: Lower percentile for auto clipping.
            percentile_high: Upper percentile for auto clipping.

        Returns:
            Stored :class:`ImageContrast` for ``channel`` (existing or newly
            seeded).

        Raises:
            ValueError: If ``plane`` is empty.
        """
        key = int(channel)
        existing = self._image_contrasts.get(key)
        if existing is not None:
            return existing
        value_min, value_max = contrast_clip_min_max(
            plane,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
        )
        contrast = ImageContrast(
            color_lut=str(default_color_lut),
            value_min=value_min,
            value_max=value_max,
            img_min=int(plane.min()),
            img_max=int(plane.max()),
        )
        self._image_contrasts[key] = contrast
        return contrast

    def get_metadata_sections(
        self,
    ) -> tuple[ExperimentMetadata | ImageHeaderMetadata | ReferenceImageMetadata, ...]:
        """Return metadata section objects exposed for schema-driven UIs."""
        sections: list[ExperimentMetadata | ImageHeaderMetadata | ReferenceImageMetadata] = [
            self._experimental_metadata,
            self._image_header_metadata,
        ]
        if self._images.has_reference_image:
            sections.append(self._get_reference_image_metadata())
        return tuple(sections)

    def get_metadata_section(
        self,
        metadata_section_id: str,
    ) -> ExperimentMetadata | ImageHeaderMetadata | ReferenceImageMetadata:
        """Return one metadata section by identifier.

        Raises:
            ValueError: If section id is unknown.
        """
        for section in self.get_metadata_sections():
            sid = getattr(section, 'metadata_section_id', None)
            if sid == metadata_section_id:
                return section
        raise ValueError(f'Unknown metadata section_id: {metadata_section_id!r}')

    def _get_reference_image_metadata(self) -> ReferenceImageMetadata:
        """Return cached reference-image metadata, building it from the loader once.

        Returns:
            Reference-image metadata for files that expose a reference snapshot.

        Raises:
            ValueError: If the loader reports a reference image but none can be loaded.
        """
        if self._reference_image_metadata is not None:
            return self._reference_image_metadata
        reference_image = self._images.reference_image
        if reference_image is None:
            raise ValueError(f'Reference image metadata requested but none loaded for {self.path!r}')
        self._reference_image_metadata = ReferenceImageMetadata.from_reference_image(reference_image)
        return self._reference_image_metadata

    def apply_metadata_patch(self, metadata_section_id: str, patch: dict[str, object]) -> None:
        """Apply metadata patch to a known section.

        Args:
            metadata_section_id: Metadata section discriminator string.
            patch: Field patch for that section.

        Raises:
            ValueError: If ``metadata_section_id`` is unknown.
        """
        section = self.get_metadata_section(metadata_section_id)
        section.update_values(dict(patch))

    @property
    def analysis_set(self) -> AcqAnalysisSet:
        """Return the analysis set for this acquisition.

        The analysis set creates, stores, runs, removes, serializes, and saves
        analysis instances for this file. Analyses are keyed by analysis name,
        channel, and ROI identifier.
        """
        return self._acq_analysis_set

    def get_schema(self) -> SchemaDefinition:
        """Return the semantic schema for this acquisition file row."""
        return ACQ_FILE_LIST_SCHEMA

    def get_schema_row(self) -> dict[str, object]:
        """Return schema-keyed values for this acquisition file.

        Returns:
            Mapping from schema field names to backend values.

        Raises:
            KeyError: If required schema fields are missing.
            ValueError: If values include keys outside the schema.
        """
        loaded_from_stream = getattr(self._images, '_stream', None) is not None
        parent, grandparent = parent_grandparent_folder_names(
            self.path,
            loaded_from_stream=loaded_from_stream,
        )
        schema = self.get_schema()
        raw_values: dict[str, object] = {
            'name': self.name,
            'saved': not self.is_dirty,
            'path': self.path,
            'parent': parent,
            'grandparent': grandparent,
            'condition': self._experimental_metadata.condition,
            'treatment': self._experimental_metadata.treatment,
            'genotype': self._experimental_metadata.genotype,
            'loaded': '✅' if self.is_fully_loaded else '',
            'reference_image': '✅' if self._images.has_reference_image else '',
            'file_size': self._images.header.file_size,
            'num_channels': self._images.num_channels,
            'dims': self._images.header.format_dims_display(),
            'num_rois': self.rois.num_rois,
            'accept': self.accept,
        }
        values = {name: raw_values[name] for name in schema.field_names()}
        validate_values_for_schema(schema, values)
        return values

    def get_tree_rows(self) -> list[dict[str, object]]:
        """Return tree rows for this file and its analyses.

        Returns:
            Flat row list with the file row first, followed by one row per
            analysis in analysis insertion order.
        """
        rows: list[dict[str, object]] = [self._build_file_tree_row()]
        rows.extend(self._build_analysis_tree_rows())
        return rows

    def _build_file_tree_row(self) -> dict[str, object]:
        """Return the top-level tree row for this file.

        Returns:
            Row dictionary with tree contract fields plus schema-keyed file
            values.
        """
        return {
            ACQ_TREE_ROW_ID_FIELD: self.file_id,
            ACQ_TREE_PATH_FIELD: [self.file_id],
            ACQ_TREE_ROW_TYPE_FIELD: ACQ_TREE_ROW_TYPE_FILE,
            ACQ_TREE_ANALYSIS_NAME_FIELD: None,
            ACQ_TREE_ANALYSIS_CHANNEL_FIELD: None,
            ACQ_TREE_ANALYSIS_ROI_ID_FIELD: None,
            **self.get_schema_row(),
        }

    def _build_analysis_tree_rows(self) -> list[dict[str, object]]:
        """Return child tree rows for analyses owned by this file.

        Analysis-row display values:

        - ``name`` is set to the analysis identifier (e.g.
          ``"radon_velocity"``) so the tree disclosure column shows which
          analysis the child row represents.
        - ``num_channels`` and ``num_rois`` are overloaded for display in
          analysis rows: they carry the specific ``channel`` and
          ``roi_id`` used to compute the analysis, not counts. This makes
          the existing "Channels" / "ROIs" columns show the analysis
          identity components without adding new tree-only columns.

        Tree-row identity fields (``channel``, ``roi_id``,
        ``analysis_name``) remain the authoritative source of analysis
        identity for the controller and event system; the schema-field
        overloads are display-only.

        Returns:
            Row dictionaries with tree contract fields plus all file-list
            schema keys. Non-display schema keys are set to ``None``.
        """
        schema_keys = self.get_schema().field_names()
        rows: list[dict[str, object]] = []
        for analysis in self._acq_analysis_set.as_list():
            channel = int(analysis.key.channel)
            roi_id = int(analysis.key.roi_id)
            analysis_name = analysis.key.analysis_name
            row_id = build_analysis_tree_row_id(
                self.file_id,
                analysis_name,
                channel,
                roi_id,
            )
            row: dict[str, object] = {
                ACQ_TREE_ROW_ID_FIELD: row_id,
                ACQ_TREE_PATH_FIELD: [self.file_id, row_id],
                ACQ_TREE_ROW_TYPE_FIELD: ACQ_TREE_ROW_TYPE_ANALYSIS,
                ACQ_TREE_ANALYSIS_NAME_FIELD: analysis_name,
                ACQ_TREE_ANALYSIS_CHANNEL_FIELD: channel,
                ACQ_TREE_ANALYSIS_ROI_ID_FIELD: roi_id,
                'name': analysis_name,
                'num_channels': channel,
                'num_rois': roi_id,
            }
            for key in schema_keys:
                row.setdefault(key, None)
            rows.append(row)
        return rows

    def get_default_channel(self) -> int | None:
        """Return the default channel index for this file.

        Used by gui, generally not used in scripts.

        Returns:
            Zero-based channel index for the first channel, or ``None`` when the
            file exposes no channels.
        """
        return self._images.default_channel

    def get_default_roi(self) -> int | None:
        """Return the default ROI identifier for this file.

        Used by gui, generally not used in scripts.

        Returns:
            First ROI identifier in creation order, or ``None`` when no ROI
            exists.
        """
        roi_ids = self._rois.get_roi_ids()
        return roi_ids[0] if roi_ids else None

    def get_roi_image(self, channel: int, roi_id: int) -> np.ndarray:
        """Return full-resolution image data cropped to one rectangular ROI.

        This is the preferred scripting and analysis entry point for ROI-local
        image data. It uses source-resolution pixels, not the display pyramid
        used by the GUI for fast visualization. The current implementation reads
        slice ``z=0`` and ``t=0`` from the selected channel and clamps ROI bounds
        to the image bounds before cropping.

        Args:
            channel: Zero-based channel index.
            roi_id: Identifier of a :class:`~acqstore.acq_image.roi.RectROI`.

        Returns:
            Two-dimensional ``(Y, X)`` array cropped to the ROI. For kymographs,
            this is ``(time, space)`` in row/column order.

        Raises:
            ValueError: If ``roi_id`` is not present.
            TypeError: If the ROI is not a rectangular ROI.
        """
        # if not self.rois.has_roi(roi_id):
        #     raise ValueError(f'ROI {roi_id} not found')

        roi = self._rois.get(roi_id)
        if roi is None:
            raise ValueError(f'ROI {roi_id} not found')
        if isinstance(roi, LineROI):
            raise TypeError(
                f'get_roi_image requires a rectangular ROI; got LineROI (roi_id={roi_id})'
            )
        if not isinstance(roi, RectROI):
            raise TypeError(
                f'get_roi_image requires a rectangular ROI; got {type(roi).__name__} (roi_id={roi_id})'
            )
        bounds = roi.bounds.clamped_to(self._rois.image_bounds)
        return self._images.get_roi_rect_image(channel, bounds, z=0, t=0)

    def get_image_physical_units(self) -> tuple[float, float]:
        """Return physical pixel spacing for two-dimensional image data.

        The returned tuple is aligned with the array layout returned by
        :meth:`get_roi_image` and the file-loader slice APIs.

        Returns:
            ``(step_y, step_x)`` for ``(Y, X)`` arrays. For line-scan
            kymographs this is typically ``(seconds_per_line, microns_per_pixel)``.

        Raises:
            ValueError: If the file header does not define a ``Y``/``X`` plane.
        """
        return self._images.get_image_physical_units()

    def _infer_image_bounds(self) -> ImageBounds:
        """Infer image bounds from loaded header information.

        Returns:
            Image bounds built from known header dimensions.
        """
        sizes = self._images.header.sizes
        width = int(sizes.get('X', 1))
        height = int(sizes.get('Y', 1))
        num_slices = int(sizes.get('Z', 1))
        return ImageBounds(width=width, height=height, num_slices=num_slices)

    def _apply_image_header_metadata_from_sidecar(self, raw: object) -> None:
        """Hydrate editable image-header calibration from sidecar JSON.

        Structural header fields (shape, dims, dtype, etc.) always come from the
        file loader. Only schema-editable calibration keys are applied. Invalid
        calibration values are skipped with a warning so the rest of the sidecar
        still loads.

        Args:
            raw: ``image_header_metadata`` value from the sidecar payload.
        """
        if not isinstance(raw, dict):
            raise ValueError("Sidecar field 'image_header_metadata' must be an object")
        try:
            self._image_header_metadata.apply_sidecar_calibration(raw)
        except ValueError as exc:
            logger.warning(
                'Skipping image_header_metadata calibration for %s: %s',
                self.path,
                exc,
            )

    def _apply_image_header(self, header: ImageHeader) -> None:
        """Apply updated header to backing loader."""
        self._images.replace_header(header)

    def _apply_reference_image_metadata_from_sidecar(self, raw: object) -> None:
        """Accept sidecar ``reference_image_metadata`` without overriding file scales.

        v1 reference metadata is file-derived and read-only. Sidecar values are
        validated as an object for forward compatibility, but calibration is not
        applied (and reference pixels are not decoded here).

        Args:
            raw: ``reference_image_metadata`` value from the sidecar payload.
        """
        if not isinstance(raw, dict):
            raise ValueError("Sidecar field 'reference_image_metadata' must be an object")
        if self._images.has_reference_image and self._reference_image_metadata is not None:
            self._reference_image_metadata.apply_sidecar_calibration(raw)
