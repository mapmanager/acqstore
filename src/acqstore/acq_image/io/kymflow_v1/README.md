# kymflow_v1 import (description only — not source of truth)

**This README is not a source of truth.** Behavior and APIs are defined by the
Python modules in this package and by AcqStore runtime code. If this file
disagrees with the code, trust the code.

## Purpose

Import a **kymflow v1 saved folder** into a **new AcqStore runtime folder**
(save-as):

1. Read the v1 source folder (never modify it).
2. File-copy only `*.tif` and sibling Olympus `*.txt` into a pristine destination.
3. Map v1 ROIs / velocity / events into current AcqStore objects. Loose v1
   `experiment_metadata` values (null strings, blank or string numbers) are
   converted by `map_v1_experiment_metadata` and applied in one patch together
   with the flow-analysis `accepted` flag (missing flag: warn, default `True`).
4. Persist with `AcqImage.save()` (sidecars + analysis CSVs).

Does **not** copy v1 `stem.json` or `flow-analysis/` into the destination.
Those are read from the source only.

## Strategy

- Discover all `*.tif` under the source (no manifest CSV subset).
- Default ROI mode: **first** = `min(roi_id)`; other ROIs skipped.
- Missing velocity for the selected ROI: **report and skip** velocity
  (warning; does not fail dry-run by itself).
- Selected-ROI events are validated in dry-run and in the real import. Any
  event that cannot be mapped, or events present while velocity is missing,
  is a per-file **error** (`Failed event import ...`), which fails the run.
- Destination must be new (refuse if path already exists).
- When `destination_dir` is omitted, auto-name:
  `{source.name}-acqstore-YYYYMMDD-HHMMSS` beside the source folder.

## Main entry

```python
from acqstore.acq_image.io.kymflow_v1.import_folder import import_kymflow_v1_folder

report = import_kymflow_v1_folder(
    "/path/to/kymflow-v1-folder",
    destination_dir=None,   # or an explicit new empty path
    dry_run=True,           # True: report only; False: copy + convert + save
    roi_mode="first",       # or "all"
    on_progress=None,       # optional Callable[[ImportProgress], None]
)
if report.succeeded:
    ...
```

### Dry-run success (`report.succeeded`)

Fails when any of:

- zero `*.tif` discovered
- destination path already exists
- any per-file `errors` (e.g. missing stem JSON, no ROIs, invalid v1
  `experiment_metadata` or flow-analysis `accepted` flag, unmappable
  selected-ROI events, selected-ROI events without velocity)

v1 metadata and the `accepted` flag are mapped and validated against the strict
`ExperimentMetadata` model during planning, so dry-run catches them and a real
run fails that file before copying it.

Warnings alone (missing velocity, missing flow-analysis JSON, missing txt) do
**not** fail dry-run.

### Options (first cut)

| Option | Default | Meaning |
|---|---|---|
| `dry_run` | `False` | No destination writes when `True` |
| `roi_mode` | `"first"` | `"first"` = min roi_id; `"all"` = every ROI |
| `point_event_duration_sec` | `0.1` | Expand point-like v1 events |
| `channel_map` | `{1: 0}` | v1 channel label → AcqStore channel |
| `destination_dir` | auto | Sibling `*-acqstore-YYYYMMDD-HHMMSS` when `None` |
| `on_progress` | `None` | Optional progress hook for CLI/GUI |

## Destination layout (AcqStore)

Relative tree mirrors the source TIFF hierarchy. For each `foo.tif`:

- `foo.tif` (copied)
- `foo.txt` (copied when present)
- `foo.tif.json` (AcqStore sidecar: experiment metadata including `accepted`, ROIs, analysis summaries)
- `foo.tif.radon_velocity.csv` (when velocity imported)
- `foo.tif.event.csv` (when events imported)

v1 artifacts such as `foo.json` and `flow-analysis/` are **not** written here.

## Imported velocity provenance

Imported `radon_velocity` summaries include:

```json
"velocity_source": "kymflow_v1"
```

`analysis_version` remains the AcqStore algorithm version (currently `1`).
Missing `velocity_source` means native / unmarked velocity (not protected).

AcqStore refuses `run_analysis` / `remove` / `delete_roi` (and therefore
CloudScope ROI edit, which clears analyses via `delete_roi`) for that
imported velocity unless `force=True`. Event analysis is not gated by this
marker.

## Dev CLI

From the `acqstore` repo root:

```bash
uv run python src/acqstore/acq_image/io/kymflow_v1/import_folder.py
```

The source folder is hard-coded as `SRC` in the `__main__` block; edit it
before running. Always runs **dry-run first**. Only if `succeeded` is true does
it run the real save-as into the same auto destination. Progress lines print
via `on_progress`.
