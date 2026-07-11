# radon222-west-sichuan-code

Public code and archived-result verification for the western Sichuan groundwater-radon
analysis.

## Reproducibility scope

This repository supports two distinct activities:

1. **Archived-result verification (supported):** verify the immutable Zenodo archive and
   recompute the five aggregate values below directly from its CSV result tables.
2. **Model reruns (not yet bit-for-bit reproducible):** inspect and run the analysis code after
   supplying all required inputs. The Zenodo record does not contain the fixed earthquake-catalog
   snapshot used by the archived runs, so a fresh model run must not be represented as an exact
   regeneration of the archived numbers.

See [REPRODUCIBILITY_LIMITATIONS.md](REPRODUCIBILITY_LIMITATIONS.md) before interpreting a rerun.

## Verified archived values

The verification command recomputes these station-level means from Zenodo record
[`10.5281/zenodo.18518985`](https://doi.org/10.5281/zenodo.18518985):

| Evaluation | Archived mean R-score |
|---|---:|
| Station-calibrated hindcast | +0.191599846 |
| Temporal split 1 | -0.900378294 |
| Temporal split 2 | -0.469574042 |
| Leave-one-station-out | -0.821932496 |
| Strict forward chaining | -0.565550277 |

For forward chaining, the verifier first averages folds within each station and then averages the
six station means. A direct mean over all folds is a different estimand.

## Quick verification

Install the locked environment, download the immutable archive, and verify both file integrity and
the archived aggregates:

```bash
uv sync --frozen

curl -fL \
  "https://zenodo.org/api/records/18518985/files/radon222_processed_data_20260208.zip/content" \
  -o "radon222_processed_data_20260208.zip"

uv run python "scripts/validation/verify_archived_results.py" \
  --archive "radon222_processed_data_20260208.zip"
```

Expected final line:

```text
Status: VERIFIED (archived results; no model rerun claim)
```

The verifier checks the archive MD5, every file listed in its `SHA256SUMS`, the required result
tables, their schemas, and all five values above.

## Data contents

The Zenodo archive provides:

- six station-level processed feature tables under `output/features_*.csv`;
- archived core result tables under `output/supplementary/`;
- a data dictionary and SHA-256 manifest.

It does **not** provide raw radon observations or `output/earthquake_catalog.csv`. See
[DATA_USAGE.md](DATA_USAGE.md) for the exact inventory and extraction instructions.

## Model code

The public model entry points are retained for methodological inspection and future reconciled
reruns:

```text
scripts/experiments/exp1_no_time_features.py
scripts/experiments/exp1_temporal_cv.py
scripts/experiments/exp2_spatial_cv.py
scripts/experiments/exp7_forward_chaining.py
```

They require `output/earthquake_catalog.csv` in addition to the Zenodo feature tables. Until the
catalog and generating environment for the archived runs are recovered and pinned, use the
archived verifier for numerical checks and label any fresh execution as a **model rerun**, not an
exact reproduction.

## Tests

```bash
uv sync --frozen --extra dev
uv run pytest -q
```

Use the immutable commit SHA (`git rev-parse HEAD`) rather than the moving `main` branch when citing
a specific code version.
