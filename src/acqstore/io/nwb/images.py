"""Standard static image mappings shared with AcqStore's existing exporter."""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np


def add_image(nwb: Any, *, name: str, data: np.ndarray, axes: Literal['YX', 'CYX']) -> None:
    """Add a static grayscale image or independent channel planes.

    Uses NWB Images and GrayscaleImage with NWB XY plane ordering, following
    AcqStore's existing exporter. A small description records the explicit input
    axes so a singleton CYX image remains distinct from a YX image.

    Args:
        nwb: Destination NWBFile.
        name: Unique image acquisition name.
        data: Numeric YX or CYX pixels, preserved without normalization.
        axes: Explicit input axes; volumes and time series are not supported.

    Raises:
        ValueError: The name, axes, shape, or dtype is unsupported.
    """
    from pynwb.image import GrayscaleImage, Images

    data = np.asarray(data)
    if not isinstance(name, str) or not name.strip() or name in nwb.acquisition:
        raise ValueError('Image name must be nonempty and unique')
    if axes not in {'YX', 'CYX'} or data.ndim != len(axes) or any(size == 0 for size in data.shape):
        raise ValueError('Static images require explicit nonempty YX or CYX arrays')
    if data.dtype.kind not in 'iuf':
        raise ValueError('Image pixels require a real numeric dtype')
    images = Images(name=name, description=json.dumps({'acqstore_axes': axes}))
    channels = data[np.newaxis] if axes == 'YX' else data
    for index, plane in enumerate(channels):
        images.add_image(GrayscaleImage(name=f'channel_{index:04d}', data=plane.T))
    nwb.add_acquisition(images)


def list_images(nwb: Any) -> list[str]:
    """List static image acquisitions without reading pixels.

    Args:
        nwb: Open source NWBFile.

    Returns:
        Sorted NWB Images acquisition names.
    """
    from pynwb.image import Images

    return sorted(name for name, value in nwb.acquisition.items() if isinstance(value, Images))


def read_image(nwb: Any, name: str) -> np.ndarray:
    """Materialize pixels written by the shared static-image mapping.

    Args:
        nwb: Open source NWBFile.
        name: Images acquisition name.

    Returns:
        YX or CYX pixels with their original dtype.

    Raises:
        KeyError: The acquisition is absent.
        ValueError: The image lacks an explicit supported axis declaration.
    """
    images = nwb.acquisition[name]
    try:
        axes = json.loads(images.description)['acqstore_axes']
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise ValueError('Image import requires an explicit shared-API axis declaration') from error
    if axes not in {'YX', 'CYX'}:
        raise ValueError('Unsupported image axes')
    planes = [np.asarray(images.images[key].data[:]).T for key in sorted(images.images)]
    return planes[0] if axes == 'YX' else np.stack(planes)
