# 20260921

this is always confusing.

Using this template i will save 2-3 sample ome zarr v1 folders:

```
uv run python scripts/ome_zarr/try_ome_zarr_collection_v1_export.py \
  /absolute/path/to/source \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/collection-name-v1.ome.zarr \
  --name "Collection display name"
```

then we verify the output using this template:

```
uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/collection-name-v1.ome.zarr
```

## diameter sample data

```
uv run python scripts/ome_zarr/try_ome_zarr_collection_v1_export.py \
  /Users/cudmore/Sites/cs_project/cloudscope-data/data-samples/diameter-sample-data \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/diameter-sample-data.ome.zarr \
  --name "Dimaeter Sample Data"
```

that outputs this "/Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/diameter-sample-data.ome.zarr"

then verify with


```
uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/diameter-sample-data.ome.zarr
```

that outputs: "VALID: AcqStore OME-Zarr Collection v1 additive resources
NOTE: validate each primary/reference image independently as OME-NGFF."

## velocity sample data

```
uv run python scripts/ome_zarr/try_ome_zarr_collection_v1_export.py \
  /Users/cudmore/Sites/cs_project/cloudscope-data/data-samples/velocity-sample-data \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/velocity-sample-data.ome.zarr \
  --name "Velocity Sample Data"
```

then verify with


```
uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  /Users/cudmore/Sites/cs_project/cloudscope-data/ome-zarr-output/v2/velocity-sample-data.ome.zarr
```


## Plot-config smoke test

### 20261110, abb, this is to take a acqstore runtime and export it to new zarr

    'new' zarr now has nicepool plot pre-configs written in zarr file.

    still need to update cloudscope-web to read this new zarr format


After Python changes, run this on a representative acquisition folder or CSV
manifest before starting the CloudScope-Web consumer changes:

```bash
cd /Users/cudmore/Sites/cs_project/acqstore

# source_path="/absolute/path/to/acquisition-folder-or-manifest.csv"
# output_path="/tmp/acqstore-plot-smoke.ome.zarr"

source_path = "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v2/declan-random-v1.csv"
output_path = "/Users/cudmore/data/declan-manuscript-2026/output-zarr/acqstore-plot-smoke.ome.zarr"

uv run python scripts/ome_zarr/try_ome_zarr_collection_v1_export.py \
  "$source_path" "$output_path" --name "Plot config smoke test"

uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  "$output_path"

rg -n '"plot_config"' \
  "$output_path/acqstore/collection.json" \
  "$output_path/metadata" -g '*.json'
```

Only analyses with a matching template and CSV declare configs. Summary-only
analyses remain valid without them. A matching CSV with missing plot columns
fails validation. CloudScope-Web consumption and browser verification are the
next phase after this real-export check.
