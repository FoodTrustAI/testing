# Phase 2 — Evaluation Dataset Preparation

**Project:** AI-FoodTrust  
**Repository:** `C:\Users\arnab\OneDrive\Desktop\testing`  
**Phase:** 2 — evaluation data preparation and validation  
**Status:** Infrastructure and validation only. No model training, no model modification, no performance metrics, no fabricated samples or labels.

This phase implements the data-preparation layer identified in
[`PHASE_1_AUDIT.md`](PHASE_1_AUDIT.md). It does **not** evaluate model performance. It
creates a controlled place for independently collected, labelled samples and a validator
that rejects incomplete, duplicated, leaking or malformed manifests before any future
evaluation run.

---

## 1. Directory layout

```text
evaluation/
├── PHASE_1_AUDIT.md
├── PHASE_2_DATA_PREPARATION.md       # this document
├── __init__.py
├── manifest.py                       # schema constants + validation logic
├── validate_datasets.py              # command-line validator
├── data/
│   ├── .gitignore                    # collected data is local-only
│   ├── images/                       # image-only samples
│   ├── sensor/                       # sensor-only samples
│   └── combined/                     # paired image + sensor samples
├── manifests/
│   ├── .gitignore
│   ├── README.md
│   ├── evaluation_manifest.template.csv
│   └── evaluation_manifest.schema.json
└── reports/                          # generated validation reports (.gitignore'd)
```

The three dataset families are kept separate:

| `dataset_type` | Data directory | Required inputs | Allowed labels |
|---|---|---|---|
| `image` | `evaluation/data/images/` | `image_path` | Four image classes |
| `sensor` | `evaluation/data/sensor/` | `temperature`, `humidity`, `gas`, `light` | Two red-chilli classes |
| `combined` | `evaluation/data/combined/` | `image_path` + all four sensor fields | Two red-chilli classes |

`combined` is limited to red chilli because the current sensor artifact has no turmeric
head. Turmeric samples belong in the image-only dataset.

---

## 2. Manifest schema

The canonical manifest is a CSV file. One row represents one sample record. Rows can be
kept in one file or split across multiple files; the validator merges all supplied files
before checking duplicates and leakage.

Full machine-readable schema:
[`manifests/evaluation_manifest.schema.json`](manifests/evaluation_manifest.schema.json).

Header template:
[`manifests/evaluation_manifest.template.csv`](manifests/evaluation_manifest.template.csv).

### 2.1 Columns

| Column | Required | Type / allowed values | Notes |
|---|---|---|---|
| `dataset_type` | Yes | `image`, `sensor`, `combined` | Identifies the dataset family. Added so image/sensor/combined rows remain distinguishable even when stored together. |
| `sample_id` | Yes | Non-empty string | Unique row identifier across **all** manifests. |
| `physical_sample_id` | Yes | Non-empty string | Stable identifier for the physical sample/batch. The same physical sample must not appear in more than one split. |
| `image_path` | Conditional | Relative path or blank | Required for `image` and `combined`; must be blank for `sensor`. Relative to `evaluation/data/`. |
| `temperature` | Conditional | Finite number or blank | Required for `sensor` and `combined`; blank for `image`. Unit: Celsius. |
| `humidity` | Conditional | Number 0–100 or blank | Required for `sensor` and `combined`; blank for `image`. Unit: % relative humidity. |
| `gas` | Conditional | Number ≥ 0 or blank | Required for `sensor` and `combined`; blank for `image`. Unit: raw MQ-135 ADC. |
| `light` | Conditional | Number ≥ 0 or blank | Required for `sensor` and `combined`; blank for `image`. Unit: lux (BH1750). |
| `ground_truth_label` | Yes | Canonical label (see below) | Must match the dataset type. |
| `food_type` | Yes | Non-empty string | Recommended canonical values: `Red Chilli`, `Turmeric`. Must be consistent with the label prefix. |
| `adulteration_level` | No | Number 0–100 or blank | Use only when verified. Blank means not verified. |
| `source` | Yes | Non-empty string | Collection source, lab, institution or acquisition session. |
| `collection_date` | Yes | ISO date or datetime | e.g. `2026-12-07` or `2026-12-07T14:30:00+05:30`. |
| `verification_method` | Yes | Non-empty string | e.g. known adulteration percentage, lab analysis, expert review. |
| `split` | Yes | `train`, `validation`, `test` | A physical sample may appear in only one split. |

### 2.2 Allowed labels

Image rows (`dataset_type=image`):

- `Red_Chilli_Adulterated`
- `Red_Chilli_Authentic`
- `Turmeric_Adulterated`
- `Turmeric_Authentic`

Sensor rows (`dataset_type=sensor`) and combined rows (`dataset_type=combined`):

- `Red_Chilli_Adulterated`
- `Red_Chilli_Authentic`

Legacy display labels such as `Authentic Red Chilli`, `Adulterated Red Chilli`,
`Not Red Chilli` and `Undefined Object (Not Red Chilli)` are **not** accepted in the
evaluation manifest. Use the canonical image/sensor labels above. Label harmonisation for
legacy evaluation belongs in the future evaluation script, not in the source manifest.

### 2.3 Dataset-type rules

| Rule | Enforcement |
|---|---|
| `image` rows must have `image_path` | Error if blank |
| `image` rows must not contain sensor values | Error if any sensor field is non-blank |
| `sensor` rows must have all four sensor values | Error for each missing field |
| `sensor` rows must not contain `image_path` | Error if non-blank |
| `combined` rows must have `image_path` and all four sensor values | Errors for each missing field |
| Combined rows must use a red-chilli label | Error for turmeric labels |
| Image paths must exist and be non-empty files | Error |
| Image paths must be relative to `evaluation/data/` | Error for absolute paths or `..` traversal |
| Image extensions should be JPEG, PNG or WEBP | Warning for other extensions |

The validator checks file existence, non-zero size and extension. It **does not decode or
visually inspect images**; that is a future evaluation concern.

---

## 3. Splits and leakage prevention

The validator enforces the following:

1. **Unique `sample_id`** across every supplied manifest.
2. **No physical sample across splits.** If any `physical_sample_id` appears in more than
   one of `train`, `validation`, `test`, validation fails.
3. **Consistent labels for the same physical sample.** If one physical sample has
   conflicting `ground_truth_label` values, validation fails.
4. **Consistent food type for the same physical sample.** If one physical sample has
   conflicting `food_type` values, validation fails.
5. **No empty manifests.** A header-only file is not an evaluation dataset.

Use the same `physical_sample_id` for all records from the same physical sample, including
its image-only, sensor-only and combined records. That is what allows the validator to
detect leakage and label conflicts across dataset families.

Recommended split discipline:

- Decide the split when the physical sample is first registered.
- Never move a physical sample between splits after model selection or evaluation starts.
- Do not split repeated sensor readings or multiple photos of the same physical sample
  randomly across train/test.
- Keep all augmentation/derived images of one physical sample in the same split.

---

## 4. How to add independently collected, labelled samples

### Step 1 — Collect the physical sample

Record a stable `physical_sample_id` before capturing data. Do not derive it from the
model prediction or from the split name.

### Step 2 — Decide the split

Assign `train`, `validation` or `test` at collection/registration time. Test data must
remain untouched until the final evaluation.

### Step 3 — Capture the data

- Image-only sample: save the image under `evaluation/data/images/` and record its path
  relative to `evaluation/data/`.
- Sensor-only sample: record the four ESP32 values in the documented units and leave
  `image_path` blank.
- Paired sample: save the image under `evaluation/data/combined/`, provide all four
  sensor values, and use `dataset_type=combined`.

Do not copy training images into the test set. Do not generate synthetic images or
sensor rows for evaluation.

### Step 4 — Establish the ground truth

Use an independent verification method, for example:

- a known, measured adulteration percentage,
- laboratory analysis,
- expert sensory/visual review with a documented protocol.

Record the method in `verification_method` and the provenance in `source`. If the
adulteration percentage is not verified, leave `adulteration_level` blank.

Do **not** use a model's own prediction as ground truth. Do not infer labels from file
names or folder names without an independent verification record.

### Step 5 — Add the manifest row

Copy the template and add one row per sample record:

```powershell
Copy-Item evaluation\manifests\evaluation_manifest.template.csv evaluation\manifests\evaluation_manifest.csv
```

Or keep separate manifests:

```text
evaluation/manifests/image_manifest.csv
evaluation/manifests/sensor_manifest.csv
evaluation/manifests/combined_manifest.csv
```

All supplied manifests are merged by the validator, so duplicate and cross-split checks
apply across all three families.

### Step 6 — Validate before using the data

Run the validator and fix every error before any future evaluation script reads the data.

```powershell
python evaluation/validate_datasets.py `
  --manifest evaluation/manifests/evaluation_manifest.csv `
  --data-root evaluation/data `
  --report evaluation/reports/validation_report.json
```

Multiple manifests:

```powershell
python evaluation/validate_datasets.py `
  --manifest evaluation/manifests/image_manifest.csv `
  --manifest evaluation/manifests/sensor_manifest.csv `
  --manifest evaluation/manifests/combined_manifest.csv `
  --data-root evaluation/data `
  --report evaluation/reports/validation_report.json
```

Print the full JSON report to stdout:

```powershell
python evaluation/validate_datasets.py --manifest evaluation/manifests/evaluation_manifest.csv --json
```

### Step 7 — Freeze the test set

After validation, record the manifest and file hashes and do not edit the test rows.
Future evaluation scripts must not tune thresholds, select models or update learned
patterns using the test split.

---

## 5. Validation checks performed

`evaluation/validate_datasets.py` rejects or reports:

| Check | Result |
|---|---|
| Missing required columns | Error |
| Missing required values | Error, with field name |
| Invalid `dataset_type` | Error |
| Invalid `split` | Error |
| Missing/invalid `ground_truth_label` | Error |
| Label not allowed for dataset type | Error |
| `food_type` inconsistent with label prefix | Error |
| Invalid `collection_date` | Error |
| `adulteration_level` outside 0–100 | Error |
| `adulteration_level` inconsistent with Authentic/Adulterated label | Error |
| Duplicate `sample_id` | Error |
| Same `physical_sample_id` across splits | Error |
| Conflicting labels for one physical sample | Error |
| Conflicting food types for one physical sample | Error |
| Image path absolute or containing `..` | Error |
| Image path outside `evaluation/data/` | Error |
| Image file missing / not a file / empty | Error |
| Unexpected image extension | Warning |
| Image row containing sensor values | Error |
| Sensor row containing `image_path` | Error |
| Sensor field missing | Error |
| Sensor field non-numeric or non-finite | Error |
| Humidity outside 0–100 | Error |
| Negative gas or light | Error |
| Empty manifest | Error |
| Unexpected extra columns | Warning |

The report also contains:

- row count,
- error and warning counts,
- rows with errors/warnings,
- dataset-type distribution,
- split distribution,
- class distribution per dataset type,
- missing-field counts,
- duplicate `sample_id` list,
- physical samples appearing in multiple splits,
- every issue with row number, sample ID, field and manifest path.

---

## 6. Exit codes

| Exit code | Meaning |
|---|---|
| `0` | Validation completed with no errors |
| `1` | Validation completed but found errors |
| `2` | A supplied manifest could not be found/read, or CLI usage failed |

Warnings do not fail validation. Do not treat a warning as approval; review it.

---

## 7. Acceptance criteria

A dataset is ready for a future evaluation phase only when all of the following hold:

1. `python evaluation/validate_datasets.py ...` exits with code `0`.
2. The JSON report has `summary.is_valid == true` and `summary.error_count == 0`.
3. No duplicate `sample_id` values exist.
4. No `physical_sample_id` appears in more than one split.
5. Every `image` and `combined` row has an existing, non-empty image file with an
   allowed extension.
6. Every `sensor` and `combined` row has numeric, finite `temperature`, `humidity`, `gas`
   and `light` values; humidity is 0–100 and gas/light are non-negative.
7. Every `image` and `combined` row has a valid image label; every `sensor` and
   `combined` row has a valid red-chilli label.
8. Every row has a non-empty `source`, `collection_date`, `verification_method` and
   `split`.
9. `food_type` is consistent with the label prefix.
10. `adulteration_level`, when present, is 0–100 and consistent with the
    Authentic/Adulterated label.
11. Class distribution and support counts are present in the report.
12. The data was independently collected and labelled; no samples or labels were
    fabricated or copied from a model prediction.
13. Test data was not used for training, threshold tuning, pattern learning or model
    selection.
14. Collected data remains local; `evaluation/data/` contents are not committed.

A passing validator proves **manifest consistency**, not real-world accuracy, label
correctness or model performance. Those require a future evaluation phase with genuine
held-out data.

---

## 8. Non-goals and limitations

- No model training or retraining.
- No model weight modification.
- No frontend changes.
- No performance metrics, confusion matrices, ROC curves or ablation results in this
  phase.
- No fabricated samples, labels or reports.
- The validator cannot prove that a label is scientifically correct; it can only reject
  missing, malformed, duplicated or structurally inconsistent metadata.
- The validator checks image existence/extension, not image content, blur, lighting or
  duplicate pixels. Perceptual duplicate detection is a future enhancement.
- The validator does not verify that the data was truly held out from the original
  training run. Provenance must be documented by the data collector.
- The sensor model is red-chilli-only; turmeric sensor or combined rows are rejected by
  design.

---

## 9. Troubleshooting

| Error code | Fix |
|---|---|
| `manifest_missing_columns` | Copy the template header exactly. |
| `empty_manifest` | Add real data rows; a header-only file is not an evaluation set. |
| `missing_field` | Fill the named field. |
| `invalid_label` | Use one of the canonical labels listed in §2.2. |
| `invalid_dataset_type` | Use `image`, `sensor` or `combined`. |
| `invalid_split` | Use `train`, `validation` or `test`. |
| `invalid_collection_date` | Use `YYYY-MM-DD` or an ISO datetime. |
| `invalid_adulteration_level` | Use a number from 0 to 100, or leave blank. |
| `adulteration_label_mismatch` | A 0% level must be Authentic; a >0% level must be Adulterated. |
| `duplicate_sample_id` | Give every row a unique `sample_id`. |
| `physical_sample_cross_split` | Keep every record of one physical sample in one split. |
| `physical_sample_label_conflict` | Use one verified label for one physical sample. |
| `image_not_found` | Check the path is relative to `evaluation/data/` and the file exists. |
| `image_path_absolute` | Use a path relative to `evaluation/data/`. |
| `image_path_traversal` | Remove `..` segments. |
| `image_empty` | Replace the empty file with a real collected image. |
| `image_contains_sensor_fields` | Use `dataset_type=combined` for paired data. |
| `sensor_contains_image_path` | Use `dataset_type=combined` for paired data. |
| `invalid_sensor_value` | Provide a finite numeric value. |
| `sensor_out_of_range` | Humidity 0–100; gas and light non-negative. |

---

## 10. Phase 2 verification

Commands run from the repository root on 2026-12-07 with Python 3.11.9 on Windows:

```powershell
# Focused evaluation-validation tests
python -m unittest tests.test_evaluation_validation -v

# Full repository test suite
python -m unittest discover -s tests -t .
```

Observed results:

| Command | Result |
|---|---|
| Focused validator tests | 21 tests, 0 failures, 0 errors |
| Full repository suite | 105 tests, 0 failures, 0 errors, 14 skipped (legacy/model integration tests gated by environment variables) |

The skipped tests are the existing opt-in `FOODTRUST_RUN_APP_TESTS` and
`FOODTRUST_RUN_MODEL_TESTS` suites. Phase 2 did not change their gating.

Additional checks:

- The checked-in template header matches the validator's `COLUMNS` order exactly.
- The JSON schema's required fields and per-dataset label enums match the validator
  constants (enforced by tests, to prevent drift).
- Running the validator on the header-only template correctly fails with
  `empty_manifest` and exit code `1`.

The tests use only disposable temporary directories. No evaluation sample, label or
report under `evaluation/data/` was created or modified.

---

**End of Phase 2 data-preparation documentation.**
