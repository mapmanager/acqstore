cd /Users/cudmore/Sites/cs_project/acqstore

# source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v2/declan-random-v1.csv"
# output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/acqstore-plot-smoke.ome.zarr"

# source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v3"
# output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/manning_et_al_2027_v1.ome.zarr"

# source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-oir-v4"
# output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/manning_et_al_2027_oir_draft2.ome.zarr"

source_path="/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-oir-v4"
output_path="/Users/cudmore/data/declan-manuscript-2026/output-zarr/manning_et_al_2027_draft3.ome.zarr"

uv run python scripts/convert_kymflow/export_manning_to_zarr.py \
  "$source_path" "$output_path" --name "Manning et al 2027 v1" --overwrite

uv run python scripts/ome_zarr/validate_ome_zarr_collection_v1.py \
  "$output_path"

# optional spot-check
find "$output_path" -name '*.columns.json' | head
