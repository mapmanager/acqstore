# AcqStore

[![Tests](https://github.com/mapmanager/acqstore/actions/workflows/tests.yml/badge.svg)](https://github.com/mapmanager/acqstore/actions/workflows/tests.yml)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](LICENSE)

AcqStore is a Python package for **microscopy file**: loading and quantitative analysis.

AcqStore's modular design allows new file loaders, analysis, and export to be easily extended.

Current file loaders include TIFF, Olympus/Evident OIR, Zeiss CZI, Nikon ND2, NWB, and OME-Zarr.

Current analysis includes line-scan kymograph analysis for blood-flow velocity (Radon), vessel diameter, heart rate, flow events, and sum intensity.

One example GUI that uses AcqStore is
[CloudScope](https://mapmanager.github.io/cloudscope/).

## Requirements

- Python 3.14+ (see `.python-version`)
- [uv](https://docs.astral.sh/uv/)

## Install (development)

```bash
git clone https://github.com/mapmanager/acqstore.git
cd acqstore
uv sync --group dev
```

## Quick start

```python
from acqstore.acq_image.acq_image_list import AcqImageList

lst = AcqImageList('/path/to/folder', folder_depth=2)
single = AcqImageList('/path/to/file.tif')
```

## Documentation

Build and serve the MkDocs site locally:

```bash
uv sync --group docs
uv run mkdocs serve
```

Published docs: [https://mapmanager.github.io/acqstore/](https://mapmanager.github.io/acqstore/)

## Tests

```bash
uv sync --group dev
uv run pytest
```

Format-specific loader tests skip cleanly when optional local fixtures under
`tests/acqstore/data/` are unavailable.

## License

GPL-3.0-only. Copyright (c) Robert Cudmore.
