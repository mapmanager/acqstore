cd /Users/cudmore/Sites/cs_project/acqstore

# source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v2/declan-random-v1.csv"
# output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/acqstore-plot-smoke.ome.zarr"

source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v3"
output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/manning_et_al_2027_v1.ome.zarr"

uv run python scripts/ome_zarr/try_ome_zarr_collection_v1_export.py \
  "$source_path" "$output_path" --name "Plot config smoke test" --overwrite

uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  "$output_path"

# optional spot-check
find "$output_path" -name '*.columns.json' | head