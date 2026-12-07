"""Unit tests for the Phase 2 evaluation manifest validator.

These tests use disposable temporary files only. They do not create or modify any
evaluation sample, label or report under evaluation/data.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.manifest import (
    COLUMNS,
    build_report,
    validate_manifest_files,
)
from evaluation.validate_datasets import main as validate_main


class ManifestValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_root = self.root / "data"
        (self.data_root / "images").mkdir(parents=True)
        (self.data_root / "sensor").mkdir(parents=True)
        (self.data_root / "combined").mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def image_row(self, **overrides: str) -> dict[str, str]:
        row = {
            "dataset_type": "image",
            "sample_id": "IMG-0001",
            "physical_sample_id": "PHY-0001",
            "image_path": "images/IMG-0001.jpg",
            "temperature": "",
            "humidity": "",
            "gas": "",
            "light": "",
            "ground_truth_label": "Red_Chilli_Authentic",
            "food_type": "Red Chilli",
            "adulteration_level": "0",
            "source": "test-fixture",
            "collection_date": "2026-12-07",
            "verification_method": "known adulteration percentage",
            "split": "train",
        }
        row.update(overrides)
        return row

    def sensor_row(self, **overrides: str) -> dict[str, str]:
        row = {
            "dataset_type": "sensor",
            "sample_id": "SEN-0001",
            "physical_sample_id": "PHY-0001",
            "image_path": "",
            "temperature": "28.4",
            "humidity": "59.2",
            "gas": "412",
            "light": "315.0",
            "ground_truth_label": "Red_Chilli_Authentic",
            "food_type": "Red Chilli",
            "adulteration_level": "0",
            "source": "test-fixture",
            "collection_date": "2026-12-07",
            "verification_method": "known adulteration percentage",
            "split": "train",
        }
        row.update(overrides)
        return row

    def combined_row(self, **overrides: str) -> dict[str, str]:
        row = self.image_row(**overrides)
        row.update(
            {
                "dataset_type": "combined",
                "sample_id": "COM-0001",
                "image_path": "combined/COM-0001.jpg",
                "temperature": "28.4",
                "humidity": "59.2",
                "gas": "412",
                "light": "315.0",
            }
        )
        row.update(overrides)
        return row

    def create_image(self, relative_path: str) -> Path:
        path = self.data_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"validator-test-image-placeholder")
        return path

    def write_manifest(self, rows: list[dict[str, str]], name: str = "manifest.csv") -> Path:
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return path

    def validate(self, rows: list[dict[str, str]]):
        return validate_manifest_files([self.write_manifest(rows)], data_root=self.data_root)

    @staticmethod
    def codes(result) -> set[str]:
        return {issue.code for issue in result.issues}

    # ------------------------------------------------------------------ tests
    def test_valid_image_manifest(self):
        row = self.image_row()
        self.create_image(row["image_path"])
        result = self.validate([row])
        self.assertFalse(result.has_errors, result.issues)
        report = build_report(result)
        self.assertEqual(report["summary"]["row_count"], 1)
        self.assertEqual(report["class_distribution"]["image"]["Red_Chilli_Authentic"], 1)
        self.assertEqual(report["dataset_type_distribution"]["image"], 1)

    def test_valid_sensor_manifest(self):
        result = self.validate([self.sensor_row()])
        self.assertFalse(result.has_errors, result.issues)
        self.assertEqual(build_report(result)["dataset_type_distribution"]["sensor"], 1)

    def test_valid_combined_manifest(self):
        row = self.combined_row()
        self.create_image(row["image_path"])
        result = self.validate([row])
        self.assertFalse(result.has_errors, result.issues)
        self.assertEqual(build_report(result)["dataset_type_distribution"]["combined"], 1)

    def test_missing_label_is_rejected(self):
        row = self.image_row(ground_truth_label="")
        self.create_image(row["image_path"])
        result = self.validate([row])
        self.assertIn("missing_field", self.codes(result))
        self.assertTrue(any(issue.column == "ground_truth_label" for issue in result.errors))

    def test_invalid_label_is_rejected(self):
        row = self.image_row(ground_truth_label="Authentic Red Chilli")
        self.create_image(row["image_path"])
        result = self.validate([row])
        self.assertIn("invalid_label", self.codes(result))

    def test_duplicate_sample_id_is_rejected(self):
        first = self.image_row()
        second = self.image_row(
            sample_id=first["sample_id"],
            physical_sample_id="PHY-0002",
            image_path="images/IMG-0002.jpg",
        )
        self.create_image(first["image_path"])
        self.create_image(second["image_path"])
        result = self.validate([first, second])
        self.assertIn("duplicate_sample_id", self.codes(result))

    def test_physical_sample_cross_split_is_rejected(self):
        first = self.image_row(split="train")
        second = self.image_row(
            sample_id="IMG-0002",
            physical_sample_id=first["physical_sample_id"],
            image_path="images/IMG-0002.jpg",
            split="test",
        )
        self.create_image(first["image_path"])
        self.create_image(second["image_path"])
        result = self.validate([first, second])
        self.assertIn("physical_sample_cross_split", self.codes(result))
        report = build_report(result)
        self.assertEqual(
            report["physical_samples"]["cross_split"],
            [{"physical_sample_id": first["physical_sample_id"], "splits": ["test", "train"]}],
        )

    def test_physical_sample_cross_split_is_rejected_across_dataset_families(self):
        image = self.image_row(split="train")
        sensor = self.sensor_row(
            sample_id="SEN-0002",
            physical_sample_id=image["physical_sample_id"],
            split="test",
        )
        self.create_image(image["image_path"])
        result = self.validate([image, sensor])
        self.assertIn("physical_sample_cross_split", self.codes(result))

    def test_physical_sample_label_conflict_is_rejected(self):
        first = self.image_row()
        second = self.image_row(
            sample_id="IMG-0002",
            physical_sample_id=first["physical_sample_id"],
            image_path="images/IMG-0002.jpg",
            ground_truth_label="Red_Chilli_Adulterated",
            adulteration_level="10",
        )
        self.create_image(first["image_path"])
        self.create_image(second["image_path"])
        result = self.validate([first, second])
        self.assertIn("physical_sample_label_conflict", self.codes(result))

    def test_combined_missing_sensor_fields_are_rejected(self):
        row = self.combined_row(temperature="", humidity="", gas="", light="")
        self.create_image(row["image_path"])
        result = self.validate([row])
        missing = {issue.column for issue in result.errors if issue.code == "missing_field"}
        self.assertTrue({"temperature", "humidity", "gas", "light"}.issubset(missing))

    def test_sensor_feature_validity_is_checked(self):
        row = self.sensor_row(temperature="hot", humidity="150", gas="-5")
        result = self.validate([row])
        self.assertIn("invalid_sensor_value", self.codes(result))
        self.assertIn("sensor_out_of_range", self.codes(result))

    def test_missing_image_file_is_rejected(self):
        row = self.image_row(image_path="images/does-not-exist.jpg")
        result = self.validate([row])
        self.assertIn("image_not_found", self.codes(result))

    def test_image_rows_must_not_contain_sensor_values(self):
        row = self.image_row(temperature="28.4")
        self.create_image(row["image_path"])
        result = self.validate([row])
        self.assertIn("image_contains_sensor_fields", self.codes(result))

    def test_sensor_rows_must_not_contain_image_path(self):
        row = self.sensor_row(image_path="images/IMG-0001.jpg")
        result = self.validate([row])
        self.assertIn("sensor_contains_image_path", self.codes(result))

    def test_empty_manifest_is_rejected(self):
        result = self.validate([])
        self.assertIn("empty_manifest", self.codes(result))

    def test_report_lists_missing_fields_and_class_distribution(self):
        valid = self.image_row()
        missing = self.image_row(
            sample_id="IMG-0002",
            physical_sample_id="PHY-0002",
            image_path="images/IMG-0002.jpg",
            ground_truth_label="",
        )
        self.create_image(valid["image_path"])
        self.create_image(missing["image_path"])
        report = build_report(self.validate([valid, missing]))
        self.assertEqual(report["missing_fields"]["ground_truth_label"], 1)
        self.assertEqual(report["class_distribution"]["image"]["Red_Chilli_Authentic"], 1)
        self.assertEqual(report["class_distribution"]["image"]["<missing>"], 1)

    def test_cli_exit_codes_and_report_file(self):
        row = self.image_row()
        self.create_image(row["image_path"])
        manifest = self.write_manifest([row], name="cli-valid.csv")
        report_path = self.root / "reports" / "validation.json"

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = validate_main(
                [
                    "--manifest",
                    str(manifest),
                    "--data-root",
                    str(self.data_root),
                    "--report",
                    str(report_path),
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertTrue(report_path.is_file())
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(payload["summary"]["is_valid"])

        invalid_manifest = self.write_manifest(
            [self.image_row(ground_truth_label="")],
            name="cli-invalid.csv",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            exit_code = validate_main(
                ["--manifest", str(invalid_manifest), "--data-root", str(self.data_root)]
            )
        self.assertEqual(exit_code, 1)

    def test_cli_returns_2_for_missing_manifest(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = validate_main(
                ["--manifest", str(self.root / "missing.csv"), "--data-root", str(self.data_root)]
            )
        self.assertEqual(exit_code, 2)
        self.assertIn("manifest not found", stderr.getvalue())


class ManifestArtifactConsistencyTests(unittest.TestCase):
    """Guard against drift between the validator, template and JSON schema."""

    @staticmethod
    def evaluation_root() -> Path:
        return Path(__file__).resolve().parent.parent / "evaluation"

    def test_template_header_matches_columns(self) -> None:
        template = self.evaluation_root() / "manifests" / "evaluation_manifest.template.csv"
        with template.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
        self.assertEqual(tuple(header), COLUMNS)

    def test_schema_labels_match_validator(self) -> None:
        from evaluation.manifest import LABELS_BY_DATASET

        schema_path = self.evaluation_root() / "manifests" / "evaluation_manifest.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))

        observed: dict[str, set[str]] = {}
        for branch in schema.get("allOf", []):
            dataset_type = branch["if"]["properties"]["dataset_type"]["const"]
            observed[dataset_type] = set(
                branch["then"]["properties"]["ground_truth_label"]["enum"]
            )

        self.assertEqual(set(observed), set(LABELS_BY_DATASET))
        for dataset_type, labels in LABELS_BY_DATASET.items():
            self.assertEqual(observed[dataset_type], set(labels))

    def test_schema_required_fields_match_validator(self) -> None:
        from evaluation.manifest import GLOBAL_REQUIRED_FIELDS

        schema_path = self.evaluation_root() / "manifests" / "evaluation_manifest.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(set(schema["required"]), set(GLOBAL_REQUIRED_FIELDS))


if __name__ == "__main__":
    unittest.main()
