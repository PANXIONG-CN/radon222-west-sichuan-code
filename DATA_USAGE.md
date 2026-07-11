# Data usage

## Immutable Zenodo record

- DOI: `10.5281/zenodo.18518985`
- Archive: `radon222_processed_data_20260208.zip`
- Archive MD5: `2136cb84f9770383829c44e6e9cf974b`

Download:

```bash
curl -fL \
  "https://zenodo.org/api/records/18518985/files/radon222_processed_data_20260208.zip/content" \
  -o "radon222_processed_data_20260208.zip"
```

Verify without extracting:

```bash
uv run python "scripts/validation/verify_archived_results.py" \
  --archive "radon222_processed_data_20260208.zip"
```

## Archive inventory

The archive contains exactly six processed station feature tables:

```text
output/features_Ganzi.csv
output/features_GuzanHaizi.csv
output/features_Panzhihua05.csv
output/features_Xichang32.csv
output/features_Yanyuan.csv
output/features_Zhaojue.csv
```

It also contains these archived result tables:

```text
output/supplementary/chance_baseline_time_shift_summary.csv
output/supplementary/forward_chaining_results.csv
output/supplementary/minimal_baselines_summary.csv
output/supplementary/no_time_features_results.csv
output/supplementary/spatial_cv_results.csv
output/supplementary/temporal_cv_results.csv
output/supplementary/trailing_residual_comparison.csv
```

The remaining files are `README_DATA.md`, `DATA_DICTIONARY.md`, and `SHA256SUMS`.

## Extraction

To inspect the tables directly, extract at the repository root:

```bash
unzip "radon222_processed_data_20260208.zip" -d "."
uv run python "scripts/validation/verify_archived_results.py" --root "."
```

The archive and generated `output/` tree are ignored by Git.

## Important boundary

The archive does not include:

- raw radon station files;
- `output/earthquake_catalog.csv`;
- the capped-association sensitivity outputs;
- manuscript or submission files.

Consequently, it supports integrity checking and archived-result aggregation, but it is not by
itself a complete input bundle for retraining the models. Raw observations remain subject to the
source institutions' data policies.
