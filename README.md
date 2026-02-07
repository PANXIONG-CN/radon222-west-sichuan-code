# radon222-west-sichuan-code

Reproducibility scripts for groundwater radon anomaly detection analysis in western Sichuan.

## Scope
This repository provides code for core experiment reproduction scripts and required source modules.
It does not include manuscript/source text files.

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
