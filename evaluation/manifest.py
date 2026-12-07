"""Manifest validation for the AI-FoodTrust Phase 2 evaluation datasets.

This module contains no model inference and no metric computation. It only validates
metadata and file references so that evaluation data can be prepared without fabricating
samples or labels.

The canonical manifest is a CSV with one row per sample. Image, sensor and combined
rows live in the same schema and are distinguished by ``dataset_type``. Rows may also be
kept in separate CSV files; the validator merges all supplied files before checking
duplicates and cross-split leakage.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

DATASET_TYPES = ("image", "sensor", "combined")
SPLITS = ("train", "validation", "test")

IMAGE_LABELS = (
    "Red_Chilli_Adulterated",
    "Red_Chilli_Authentic",
    "Turmeric_Adulterated",
    "Turmeric_Authentic",
)
SENSOR_LABELS = (
    "Red_Chilli_Adulterated",
    "Red_Chilli_Authentic",
)
COMBINED_LABELS = SENSOR_LABELS

LABELS_BY_DATASET = {
    "image": IMAGE_LABELS,
    "sensor": SENSOR_LABELS,
    "combined": COMBINED_LABELS,
}

SENSOR_FIELDS = ("temperature", "humidity", "gas", "light")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Fields that every row must provide, regardless of dataset_type.
GLOBAL_REQUIRED_FIELDS = (
    "dataset_type",
    "sample_id",
    "physical_sample_id",
    "ground_truth_label",
    "food_type",
    "source",
    "collection_date",
    "verification_method",
    "split",
)

# Full documented column order. Keep this in sync with the template and schema.
COLUMNS = (
    "dataset_type",
    "sample_id",
    "physical_sample_id",
    "image_path",
    "temperature",
    "humidity",
    "gas",
    "light",
    "ground_truth_label",
    "food_type",
    "adulteration_level",
    "source",
    "collection_date",
    "verification_method",
    "split",
)

@dataclass(frozen=True)
class Issue:
    """One validation finding."""

    severity: str
    code: str
    message: str
    row: int | None = None
    sample_id: str | None = None
    column: str | None = None
    manifest: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "row": self.row,
            "sample_id": self.sample_id,
            "field": self.column,
            "manifest": self.manifest,
        }


@dataclass
class ValidationResult:
    """Aggregate result of validating one or more manifest files."""

    manifests: list[Path] = field(default_factory=list)
    data_root: Path | None = None
    rows: list[dict[str, str]] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)


class ManifestError(Exception):
    """Raised when a manifest file cannot be read as a CSV manifest."""


def _value(row: dict[str, str], column: str) -> str:
    return str(row.get(column, "") or "").strip()


def _row_number(row: dict[str, str]) -> int | None:
    raw = row.get("_row_number")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _manifest_name(row: dict[str, str]) -> str | None:
    raw = row.get("_manifest")
    return str(raw) if raw else None


def _add_issue(
    result: ValidationResult,
    severity: str,
    code: str,
    message: str,
    *,
    row: dict[str, str] | None = None,
    column: str | None = None,
) -> None:
    result.issues.append(
        Issue(
            severity=severity,
            code=code,
            message=message,
            row=_row_number(row) if row is not None else None,
            sample_id=_value(row, "sample_id") if row is not None else None,
            column=column,
            manifest=_manifest_name(row) if row is not None else None,
        )
    )


def _normalise_food_type(value: str) -> str:
    normalised = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    normalised = normalised.replace("chili", "chilli")
    if "haldi" in normalised.split():
        normalised = (normalised + " turmeric").strip()
    return normalised


def _label_food_type(label: str) -> str | None:
    if label.startswith("Red_Chilli"):
        return "red chilli"
    if label.startswith("Turmeric"):
        return "turmeric"
    return None


def _is_valid_collection_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        pass
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _parse_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def load_manifest(path: Path | str) -> tuple[list[str], list[dict[str, str]]]:
    """Load one CSV manifest and attach private row-number/manifest metadata."""

    manifest_path = Path(path)
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = [str(name or "").strip() for name in (reader.fieldnames or [])]
            if not fieldnames:
                raise ManifestError(f"{manifest_path}: missing CSV header")
            if len(fieldnames) != len(set(fieldnames)):
                raise ManifestError(f"{manifest_path}: duplicate column names in header")

            rows: list[dict[str, str]] = []
            for line_number, raw_row in enumerate(reader, start=2):
                row: dict[str, str] = {}
                for key, value in raw_row.items():
                    if key is None:
                        continue
                    row[str(key).strip()] = str(value or "").strip()
                row["_row_number"] = str(line_number)
                row["_manifest"] = str(manifest_path)
                rows.append(row)
            return fieldnames, rows
    except OSError as exc:
        raise ManifestError(f"{manifest_path}: cannot read file: {exc}") from exc
    except csv.Error as exc:
        raise ManifestError(f"{manifest_path}: CSV parsing error: {exc}") from exc


def _validate_image_reference(
    row: dict[str, str],
    data_root: Path,
    result: ValidationResult,
) -> None:
    raw_path = _value(row, "image_path")
    if not raw_path:
        return

    path = Path(raw_path)
    if path.is_absolute():
        _add_issue(
            result,
            "error",
            "image_path_absolute",
            "image_path must be relative to the evaluation data root, not absolute.",
            row=row,
            column="image_path",
        )
        return
    if ".." in path.parts:
        _add_issue(
            result,
            "error",
            "image_path_traversal",
            "image_path must not contain '..' path segments.",
            row=row,
            column="image_path",
        )
        return

    resolved = (data_root / path).resolve()
    try:
        resolved.relative_to(data_root.resolve())
    except ValueError:
        _add_issue(
            result,
            "error",
            "image_path_outside_data_root",
            "image_path resolves outside the configured evaluation data root.",
            row=row,
            column="image_path",
        )
        return

    if not resolved.exists():
        _add_issue(
            result,
            "error",
            "image_not_found",
            f"Image file does not exist: {raw_path}",
            row=row,
            column="image_path",
        )
        return
    if not resolved.is_file():
        _add_issue(
            result,
            "error",
            "image_not_file",
            f"Image path is not a regular file: {raw_path}",
            row=row,
            column="image_path",
        )
        return
    if resolved.stat().st_size == 0:
        _add_issue(
            result,
            "error",
            "image_empty",
            f"Image file is empty: {raw_path}",
            row=row,
            column="image_path",
        )
    if resolved.suffix.lower() not in IMAGE_EXTENSIONS:
        _add_issue(
            result,
            "warning",
            "image_extension_unexpected",
            f"Image file has an unexpected extension: {raw_path}",
            row=row,
            column="image_path",
        )


def _validate_sensor_fields(
    row: dict[str, str],
    result: ValidationResult,
) -> None:
    parsed: dict[str, float] = {}
    for sensor_field in SENSOR_FIELDS:
        raw = _value(row, sensor_field)
        if not raw:
            _add_issue(
                result,
                "error",
                "missing_field",
                f"Missing required sensor field: {sensor_field}",
                row=row,
                column=sensor_field,
            )
            continue

        value = _parse_float(raw)
        if value is None:
            _add_issue(
                result,
                "error",
                "invalid_sensor_value",
                f"Sensor field {sensor_field} must be a finite number; got {raw!r}.",
                row=row,
                column=sensor_field,
            )
            continue

        parsed[sensor_field] = value
        if sensor_field == "humidity" and not (0.0 <= value <= 100.0):
            _add_issue(
                result,
                "error",
                "sensor_out_of_range",
                f"humidity must be between 0 and 100 %RH; got {value}.",
                row=row,
                column=sensor_field,
            )
        elif sensor_field in ("gas", "light") and value < 0:
            _add_issue(
                result,
                "error",
                "sensor_out_of_range",
                f"{sensor_field} must be non-negative; got {value}.",
                row=row,
                column=sensor_field,
            )


def _validate_row(
    row: dict[str, str],
    data_root: Path,
    result: ValidationResult,
) -> None:
    for required_field in GLOBAL_REQUIRED_FIELDS:
        if not _value(row, required_field):
            _add_issue(
                result,
                "error",
                "missing_field",
                f"Missing required field: {required_field}",
                row=row,
                column=required_field,
            )

    dataset_type = _value(row, "dataset_type")
    split = _value(row, "split")
    label = _value(row, "ground_truth_label")
    food_type = _value(row, "food_type")
    collection_date = _value(row, "collection_date")
    adulteration_level = _value(row, "adulteration_level")

    if split and split not in SPLITS:
        _add_issue(
            result,
            "error",
            "invalid_split",
            f"split must be one of {list(SPLITS)}; got {split!r}.",
            row=row,
            column="split",
        )

    if collection_date and not _is_valid_collection_date(collection_date):
        _add_issue(
            result,
            "error",
            "invalid_collection_date",
            "collection_date must be an ISO date (YYYY-MM-DD) or ISO datetime.",
            row=row,
            column="collection_date",
        )

    if adulteration_level:
        level = _parse_float(adulteration_level)
        if level is None or not (0.0 <= level <= 100.0):
            _add_issue(
                result,
                "error",
                "invalid_adulteration_level",
                "adulteration_level must be a number between 0 and 100 when provided.",
                row=row,
                column="adulteration_level",
            )
        elif label.lower().endswith("_authentic") and level > 0:
            _add_issue(
                result,
                "error",
                "adulteration_label_mismatch",
                "An Authentic label cannot have a verified adulteration_level greater than 0.",
                row=row,
                column="adulteration_level",
            )
        elif label.lower().endswith("_adulterated") and level == 0:
            _add_issue(
                result,
                "error",
                "adulteration_label_mismatch",
                "An Adulterated label cannot have a verified adulteration_level of 0.",
                row=row,
                column="adulteration_level",
            )

    allowed_labels = LABELS_BY_DATASET.get(dataset_type)
    if dataset_type not in DATASET_TYPES:
        if dataset_type:
            _add_issue(
                result,
                "error",
                "invalid_dataset_type",
                f"dataset_type must be one of {list(DATASET_TYPES)}; got {dataset_type!r}.",
                row=row,
                column="dataset_type",
            )
    elif label and label not in allowed_labels:
        _add_issue(
            result,
            "error",
            "invalid_label",
            f"ground_truth_label {label!r} is not valid for dataset_type={dataset_type!r}. "
            f"Allowed: {list(allowed_labels)}.",
            row=row,
            column="ground_truth_label",
        )

    expected_food_type = _label_food_type(label)
    if expected_food_type and food_type:
        if expected_food_type not in _normalise_food_type(food_type):
            _add_issue(
                result,
                "error",
                "label_food_type_mismatch",
                f"food_type {food_type!r} is inconsistent with label {label!r}.",
                row=row,
                column="food_type",
            )

    image_path = _value(row, "image_path")
    sensor_values = {sensor_field: _value(row, sensor_field) for sensor_field in SENSOR_FIELDS}
    has_any_sensor_value = any(sensor_values.values())

    if dataset_type == "image":
        if not image_path:
            _add_issue(
                result,
                "error",
                "missing_field",
                "Image rows must provide image_path.",
                row=row,
                column="image_path",
            )
        if has_any_sensor_value:
            _add_issue(
                result,
                "error",
                "image_contains_sensor_fields",
                "Image rows must not contain sensor values; use dataset_type=combined for paired data.",
                row=row,
                column="temperature",
            )
        _validate_image_reference(row, data_root, result)

    elif dataset_type == "sensor":
        if image_path:
            _add_issue(
                result,
                "error",
                "sensor_contains_image_path",
                "Sensor rows must not contain image_path; use dataset_type=combined for paired data.",
                row=row,
                column="image_path",
            )
        _validate_sensor_fields(row, result)

    elif dataset_type == "combined":
        if not image_path:
            _add_issue(
                result,
                "error",
                "missing_field",
                "Combined rows must provide image_path.",
                row=row,
                column="image_path",
            )
        _validate_image_reference(row, data_root, result)
        _validate_sensor_fields(row, result)


def _validate_cross_row(
    rows: Sequence[dict[str, str]],
    result: ValidationResult,
) -> None:
    sample_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    physical_groups: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        sample_id = _value(row, "sample_id")
        if sample_id:
            sample_groups[sample_id].append(row)
        physical_sample_id = _value(row, "physical_sample_id")
        if physical_sample_id:
            physical_groups[physical_sample_id].append(row)

    for sample_id, group in sample_groups.items():
        if len(group) > 1:
            row_numbers = sorted(
                number for number in (_row_number(item) for item in group) if number is not None
            )
            _add_issue(
                result,
                "error",
                "duplicate_sample_id",
                f"sample_id {sample_id!r} appears {len(group)} times (rows {row_numbers}).",
                row=group[1],
                column="sample_id",
            )

    for physical_sample_id, group in physical_groups.items():
        splits = sorted({_value(item, "split") for item in group if _value(item, "split")})
        if len(splits) > 1:
            _add_issue(
                result,
                "error",
                "physical_sample_cross_split",
                f"physical_sample_id {physical_sample_id!r} appears in multiple splits: {splits}. "
                "The same physical sample must not appear in more than one split.",
                row=group[1],
                column="physical_sample_id",
            )

        labels = sorted(
            {_value(item, "ground_truth_label") for item in group if _value(item, "ground_truth_label")}
        )
        if len(labels) > 1:
            _add_issue(
                result,
                "error",
                "physical_sample_label_conflict",
                f"physical_sample_id {physical_sample_id!r} has conflicting labels: {labels}.",
                row=group[1],
                column="ground_truth_label",
            )

        food_types = sorted(
            {_normalise_food_type(_value(item, "food_type")) for item in group if _value(item, "food_type")}
        )
        if len(food_types) > 1:
            _add_issue(
                result,
                "error",
                "physical_sample_food_type_conflict",
                f"physical_sample_id {physical_sample_id!r} has conflicting food types: {food_types}.",
                row=group[1],
                column="food_type",
            )


def validate_manifest_files(
    manifests: Sequence[Path | str],
    *,
    data_root: Path | str,
) -> ValidationResult:
    """Validate one or more CSV manifests and return all findings.

    The validator merges all rows before checking duplicate sample IDs and physical
    sample leakage, so splitting a dataset across several manifests is safe.
    """

    result = ValidationResult(
        manifests=[Path(path) for path in manifests],
        data_root=Path(data_root),
    )

    for manifest in result.manifests:
        try:
            fieldnames, rows = load_manifest(manifest)
        except ManifestError as exc:
            _add_issue(result, "error", "manifest_unreadable", str(exc))
            continue

        missing_columns = [
            column for column in GLOBAL_REQUIRED_FIELDS if column not in fieldnames
        ]
        if missing_columns:
            _add_issue(
                result,
                "error",
                "manifest_missing_columns",
                f"{manifest}: missing required columns: {missing_columns}.",
            )

        unexpected_columns = [column for column in fieldnames if column not in COLUMNS]
        if unexpected_columns:
            _add_issue(
                result,
                "warning",
                "manifest_unexpected_columns",
                f"{manifest}: unexpected columns will be ignored: {unexpected_columns}.",
            )

        result.rows.extend(rows)

    if not result.rows:
        _add_issue(
            result,
            "error",
            "empty_manifest",
            "No data rows were found in any supplied manifest.",
        )

    for row in result.rows:
        _validate_row(row, result.data_root, result)

    _validate_cross_row(result.rows, result)

    return result


def build_report(result: ValidationResult) -> dict[str, object]:
    """Turn a ValidationResult into a JSON-serialisable report."""

    class_distribution: dict[str, Counter[str]] = defaultdict(Counter)
    split_distribution: Counter[str] = Counter()
    dataset_type_distribution: Counter[str] = Counter()
    missing_fields: Counter[str] = Counter()
    physical_sample_splits: dict[str, set[str]] = defaultdict(set)

    for row in result.rows:
        dataset_type = _value(row, "dataset_type") or "<missing>"
        label = _value(row, "ground_truth_label") or "<missing>"
        split = _value(row, "split") or "<missing>"
        dataset_type_distribution[dataset_type] += 1
        class_distribution[dataset_type][label] += 1
        split_distribution[split] += 1

        physical_sample_id = _value(row, "physical_sample_id")
        if physical_sample_id and split != "<missing>":
            physical_sample_splits[physical_sample_id].add(split)

    for issue in result.issues:
        if issue.code == "missing_field" and issue.column:
            missing_fields[issue.column] += 1

    error_rows = sorted({issue.row for issue in result.errors if issue.row is not None})
    warning_rows = sorted({issue.row for issue in result.warnings if issue.row is not None})
    cross_split = [
        {"physical_sample_id": sample_id, "splits": sorted(splits)}
        for sample_id, splits in sorted(physical_sample_splits.items())
        if len(splits) > 1
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifests": [str(path) for path in result.manifests],
        "data_root": str(result.data_root) if result.data_root is not None else None,
        "summary": {
            "row_count": len(result.rows),
            "error_count": len(result.errors),
            "warning_count": len(result.warnings),
            "error_row_count": len(error_rows),
            "warning_row_count": len(warning_rows),
            "is_valid": not result.has_errors,
        },
        "dataset_type_distribution": dict(sorted(dataset_type_distribution.items())),
        "split_distribution": dict(sorted(split_distribution.items())),
        "class_distribution": {
            dataset_type: dict(sorted(counts.items()))
            for dataset_type, counts in sorted(class_distribution.items())
        },
        "missing_fields": dict(sorted(missing_fields.items())),
        "physical_samples": {
            "total": len(physical_sample_splits),
            "cross_split": cross_split,
        },
        "duplicate_sample_ids": sorted(
            sample_id
            for sample_id, count in Counter(
                _value(row, "sample_id") for row in result.rows if _value(row, "sample_id")
            ).items()
            if count > 1
        ),
        "issues": [issue.to_dict() for issue in result.issues],
    }


def format_report(report: dict[str, object]) -> str:
    """Render a compact human-readable report for CLI output."""

    summary = report["summary"]
    assert isinstance(summary, dict)
    lines = [
        "Evaluation manifest validation",
        f"Manifests: {', '.join(report['manifests'])}",
        f"Data root: {report['data_root']}",
        f"Rows: {summary['row_count']}",
        f"Errors: {summary['error_count']} (rows with errors: {summary['error_row_count']})",
        f"Warnings: {summary['warning_count']} (rows with warnings: {summary['warning_row_count']})",
        f"Valid: {summary['is_valid']}",
        f"Dataset types: {report['dataset_type_distribution']}",
        f"Splits: {report['split_distribution']}",
        f"Missing fields: {report['missing_fields']}",
        "Class distribution:",
    ]
    class_distribution = report["class_distribution"]
    assert isinstance(class_distribution, dict)
    if not class_distribution:
        lines.append("  (none)")
    for dataset_type, counts in class_distribution.items():
        lines.append(f"  {dataset_type}: {counts}")

    issues = report["issues"]
    assert isinstance(issues, list)
    if issues:
        lines.append("Issues:")
        for issue in issues:
            lines.append(
                f"  [{issue['severity'].upper()}] {issue['code']}: {issue['message']}"
                + (f" (row {issue['row']})" if issue["row"] is not None else "")
                + (f" [sample {issue['sample_id']}]" if issue["sample_id"] else "")
            )
    else:
        lines.append("Issues: none")

    return "\n".join(lines)
