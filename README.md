# radon222-west-sichuan-code

Reproducibility scripts for groundwater radon anomaly detection analysis in western Sichuan.

## Scope
This repository provides code for core experiment reproduction scripts and required source modules.
It does not include manuscript/source text files.

## Data (Zenodo)
- DOI: `10.5281/zenodo.18518985`
- Landing page: `https://doi.org/10.5281/zenodo.18518985`

The Zenodo record provides processed data used for reproducibility (no raw observations).

## Data usage
1. Download the Zenodo archive from the DOI page.
2. Unzip it at the repository root so that `output/` is created under this repo.
3. Confirm key files exist:
   - `output/features_Ganzi.csv`
   - `output/features_GuzanHaizi.csv`
   - `output/supplementary/no_time_features_results.csv`
4. Run core scripts.

Detailed instructions: see `DATA_USAGE.md`.

## Environment
```bash
uv sync --frozen
```

## Core runs
```bash
uv run python "scripts/experiments/exp1_no_time_features.py"
uv run python "scripts/experiments/exp1_temporal_cv.py"
uv run python "scripts/experiments/exp2_spatial_cv.py"
uv run python "scripts/experiments/exp7_forward_chaining.py"
uv run python "scripts/experiments/exp6_chance_baseline_molchan.py"
uv run python "scripts/experiments/exp10_minimal_baselines_ci.py"
uv run python "scripts/experiments/exp_trailing_residual_comparison.py"
```
