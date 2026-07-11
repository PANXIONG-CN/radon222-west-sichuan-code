# Reproducibility limitations

## What this repository can verify

The immutable Zenodo archive for DOI `10.5281/zenodo.18518985` contains processed feature tables and
archived result tables. `scripts/validation/verify_archived_results.py` verifies the archive's MD5
and SHA-256 manifest, then recomputes five aggregate R-scores from those archived tables.

This is an **archived-result verification** workflow. It is deterministic and does not retrain a
model.

## Why a fresh model run is a separate result

All four principal experiment scripts require `output/earthquake_catalog.csv`. That file is absent
from the Zenodo record. The exact fixed catalog snapshot and complete execution environment that
generated the archived CSVs have not been recovered. Later reruns with available local inputs have
shown numerical drift despite preserving the qualitative conclusion.

Accordingly:

- do not describe a fresh run as bit-for-bit reproduction of the Zenodo tables;
- do not silently replace archived values with rerun values;
- report the catalog checksum, Python version, package lock, command, and result timestamp for every
  future rerun;
- keep archived-result verification and model rerun outputs in separate tables and directories.

## Archived values and manuscript aggregates

Direct aggregation of the Zenodo CSVs gives temporal means of `-0.900378294` and `-0.469574042`,
and a leave-one-station-out mean of `-0.821932496`. Any manuscript or derivative document quoting
different temporal or LOSO aggregates should be reconciled against the immutable archive before it
claims numerical reproducibility.

The archived hindcast (`+0.191599846`) and forward-chaining (`-0.565550277`) means are verified by
this public package.

## Capped-association values

The often-cited capped-association means (`+0.263845553` for the station-calibrated hindcast and
`-0.713718635` for strict forward chaining) came from local, non-Zenodo result files. Those source
tables are not included in the public archive, so this repository intentionally does not mark the
capped values as independently verified.

They may be added to a future verification contract only after their non-sensitive source tables,
generating code path, input catalog, and checksums are made public together.

## Data boundary

No raw radon observations, private submission files, review correspondence, or credentials belong
in this repository. Raw observations remain governed by the source institutions' data policies.
