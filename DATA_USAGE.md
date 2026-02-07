# Data Usage

## Zenodo dataset
- DOI: `10.5281/zenodo.18518985`
- URL: `https://doi.org/10.5281/zenodo.18518985`

## What the dataset contains
Processed data for reproducibility, including:
- Station-level feature tables (`output/features_*.csv`)
- Core result tables (`output/supplementary/*.csv`)

Raw radon observations are not redistributed in this package.

## How to use

### 1) Download
Download `radon222_processed_data_20260208.zip` from Zenodo.

### 2) Extract
Extract at repository root:

```bash
unzip "radon222_processed_data_20260208.zip" -d "."
```

After extraction, the repository should contain:
- `output/features_Ganzi.csv`
- `output/features_GuzanHaizi.csv`
- `output/features_Zhaojue.csv`
- `output/features_Yanyuan.csv`
- `output/features_Panzhihua05.csv`
- `output/features_Xichang32.csv`
- `output/supplementary/*.csv`

### 3) Run scripts
Install dependencies and run core scripts:

```bash
uv sync --frozen
uv run python "scripts/experiments/exp1_no_time_features.py"
uv run python "scripts/experiments/exp1_temporal_cv.py"
uv run python "scripts/experiments/exp2_spatial_cv.py"
uv run python "scripts/experiments/exp7_forward_chaining.py"
```

## Optional checksum verification
If `SHA256SUMS` is included in the archive:

```bash
sha256sum -c "SHA256SUMS"
```
