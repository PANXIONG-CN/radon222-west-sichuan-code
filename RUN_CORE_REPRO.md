# Archived verification and model-rerun status

## Supported: verify the archived results

```bash
uv sync --frozen
curl -fL \
  "https://zenodo.org/api/records/18518985/files/radon222_processed_data_20260208.zip/content" \
  -o "radon222_processed_data_20260208.zip"
uv run python "scripts/validation/verify_archived_results.py" \
  --archive "radon222_processed_data_20260208.zip"
```

This command verifies the archive and recomputes:

```text
hindcast          +0.191599846
temporal split 1  -0.900378294
temporal split 2  -0.469574042
LOSO              -0.821932496
forward chaining  -0.565550277
```

## Not currently self-contained: rerun the models

The analysis entry points are:

1. `scripts/experiments/exp1_no_time_features.py`
2. `scripts/experiments/exp1_temporal_cv.py`
3. `scripts/experiments/exp2_spatial_cv.py`
4. `scripts/experiments/exp7_forward_chaining.py`

All four read the six Zenodo feature tables **and** `output/earthquake_catalog.csv`. The latter is
not in Zenodo, and the exact catalog/environment that generated the archived CSVs has not been
recovered. Do not publish fresh outputs from these commands as bit-for-bit reproductions of the
archived values.

When the missing provenance is recovered, the rerun sequence will be:

```bash
uv run python "scripts/experiments/exp1_no_time_features.py"
uv run python "scripts/experiments/exp1_temporal_cv.py"
uv run python "scripts/experiments/exp2_spatial_cv.py"
uv run python "scripts/experiments/exp7_forward_chaining.py"
```

Before enabling that claim, record the catalog checksum, Python version, locked dependency set,
commands, and newly generated station-level values. See `REPRODUCIBILITY_LIMITATIONS.md`.
