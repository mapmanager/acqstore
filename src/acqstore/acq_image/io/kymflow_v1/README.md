# kymflow_v1 import (description only — not source of truth)

**This README is not a source of truth.** Behavior and APIs are defined by the
Python modules in this package and by AcqStore runtime code. If this file
disagrees with the code, trust the code.

## Purpose

Import a **kymflow v1 saved folder** into a **new AcqStore runtime folder**
(save-as):

1. Read the v1 source folder (never modify it).
2. File-copy only `*.tif` and sibling Olympus `*.txt` into a pristine destination.
3. Map v1 ROIs / velocity / events into current AcqStore objects.
4. Persist with `AcqImage.save()` (sidecars + analysis CSVs).

Does **not** copy v1 `stem.json` or `flow-analysis/` into the destination.
Those are read from the source only.

## Strategy

- Discover all `*.tif` under the source (no manifest CSV subset).
- Default ROI mode: **first** = `min(roi_id)`; other ROIs skipped.
- Missing velocity/events for the selected ROI: **report and skip** that part.
- Destination must be new (refuse if path already exists).
- When `destination_dir` is omitted, auto-name:
  `{source.name}-acqstore-{HHMMSS}` beside the source folder.

## Main entry

```python
from acqstore.acq_image.io.kymflow_v1.import_folder import import_kymflow_v1_folder

report = import_kymflow_v1_folder(
    "/path/to/kymflow-v1-folder",
    destination_dir=None,   # or an explicit new empty path
    dry_run=True,           # True: report only; False: copy + convert + save
    roi_mode="first",       # or "all"
)
```

### Options (first cut)

| Option | Default | Meaning |
|---|---|---|
| `dry_run` | `False` | No destination writes when `True` |
| `roi_mode` | `"first"` | `"first"` = min roi_id; `"all"` = every ROI |
| `point_event_duration_sec` | `0.1` | Expand point-like v1 events |
| `channel_map` | `{1: 0}` | v1 channel label → AcqStore channel |
| `destination_dir` | auto | Sibling `*-acqstore-HHMMSS` when `None` |

## Destination layout (AcqStore)

Relative tree mirrors the source TIFF hierarchy. For each `foo.tif`:

- `foo.tif` (copied)
- `foo.txt` (copied when present)
- `foo.tif.json` (AcqStore sidecar: metadata, accept, ROIs, analysis summaries)
- `foo.tif.radon_velocity.csv` (when velocity imported)
- `foo.tif.event.csv` (when events imported)

v1 artifacts such as `foo.json` and `flow-analysis/` are **not** written here.

## Dev CLI

From the `acqstore` repo root:

```bash
uv run python src/acqstore/acq_image/io/kymflow_v1/import_folder.py
```

Hard-coded Declan source and `DRY_RUN` live in the module `__main__` block.
Set `DRY_RUN = False` for a real save-as run (auto timestamped destination).
