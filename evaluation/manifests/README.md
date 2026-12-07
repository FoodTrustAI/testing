# Evaluation manifests

This directory holds CSV manifests that describe evaluation samples. A manifest contains
metadata and file references only. It does not contain model predictions and it does not
contain computed metrics.

## Files

| File | Purpose |
|---|---|
| `evaluation_manifest.template.csv` | Header-only template with every documented column. Copy it to create a real manifest. |
| `evaluation_manifest.schema.json` | Machine-readable logical schema for one manifest row. |
| `*.csv` | Local manifests for collected samples. These are not committed by default. |

## Canonical columns

```text
dataset_type,sample_id,physical_sample_id,image_path,temperature,humidity,gas,light,
ground_truth_label,food_type,adulteration_level,source,collection_date,verification_method,split
```

The authoritative specification, validation rules and acceptance criteria are in
[`../PHASE_2_DATA_PREPARATION.md`](../PHASE_2_DATA_PREPARATION.md).

## Keep dataset families identifiable

Every row declares its family in `dataset_type`:

- `image` — image-only sample. `image_path` required; sensor fields blank.
- `sensor` — sensor-only sample. All four sensor fields required; `image_path` blank.
- `combined` — paired sample. `image_path` and all four sensor fields required.
  Only red-chilli labels are allowed because the sensor artifact has no turmeric head.

Rows may be kept in one file or split across several files. The validator merges all rows
from every supplied manifest before checking duplicates and cross-split leakage.

## Minimal workflow

1. Copy the template:

   ```powershell
   Copy-Item evaluation\manifests\evaluation_manifest.template.csv evaluation\manifests\evaluation_manifest.csv
   ```

2. Add one row per sample record, using an independently verified label. Never use a
   model prediction as ground truth, and never fabricate rows.

3. Place images under `evaluation/data/` and reference them with paths relative to that
   directory.

4. Validate:

   ```powershell
   python evaluation/validate_datasets.py `
     --manifest evaluation/manifests/evaluation_manifest.csv `
     --data-root evaluation/data `
     --report evaluation/reports/validation_report.json
   ```

5. Fix every error before the data is used. A passing validator proves manifest
   consistency only; it does not prove label correctness or model performance.
