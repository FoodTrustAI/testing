#!/usr/bin/env python
"""Run Red Chilli image-only, sensor-only, and decision-level fusion evaluation.

Reads paired physical samples from:
- Images: evaluation/data/images/
- Sensor CSV: evaluation/data/sensor/sensor_data.csv

Writes one row per physical sample to:
- evaluation/data/combined/fusion_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foodtrust.errors import ServiceError  # noqa: E402
from foodtrust.fusion_service import (  # noqa: E402
    DEFAULT_IMAGE_WEIGHT,
    DEFAULT_SENSOR_WEIGHT,
    RED_CHILLI_ADULTERATED,
    RED_CHILLI_AUTHENTIC,
    RedChilliFusionService,
)
from foodtrust.registry import ModelRegistry  # noqa: E402

DEFAULT_IMAGES_DIR = Path(__file__).resolve().parent / "data" / "images"
DEFAULT_SENSOR_CSV = Path(__file__).resolve().parent / "data" / "sensor" / "sensor_data.csv"
DEFAULT_OUTPUT_CSV = (
    Path(__file__).resolve().parent / "data" / "combined" / "fusion_predictions.csv"
)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_PCT_PREFIX_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%")

OUTPUT_COLUMNS = [
    "sample_id",
    "adulteration_percent",
    "ground_truth",
    "image_prediction",
    "sensor_prediction",
    "fused_prediction",
    "image_authentic_probability",
    "image_adulterated_probability",
    "sensor_authentic_probability",
    "sensor_adulterated_probability",
    "fused_authentic_probability",
    "fused_adulterated_probability",
    "processing_status",
    "warning",
]


class DatasetPairingError(ValueError):
    """Raised when dataset files, ground truth, or image-sensor pairing fail validation."""


@dataclass(frozen=True)
class PairedPhysicalSample:
    sample_id: str
    adulteration_percent: float
    ground_truth: str
    image_path: Path
    sensor_readings: tuple[dict[str, float], ...]


def parse_adulteration_percent(sample_id: str, raw_csv_percent: str = "") -> float:
    """Extract and validate adulteration percentage from CSV column and/or sample_id.

    Never treats the '_Adulterated' filename/sample_id suffix as ground truth:
    0% always maps to authentic, and >0%-100% maps to adulterated.
    """
    sample_id_clean = str(sample_id or "").strip()
    if not sample_id_clean:
        raise DatasetPairingError("Encountered empty sample_id in sensor CSV.")

    match = _PCT_PREFIX_RE.match(sample_id_clean)
    parsed_from_id: float | None = float(match.group(1)) if match else None

    raw_pct_str = str(raw_csv_percent or "").strip()
    parsed_from_col: float | None = None
    if raw_pct_str != "":
        cleaned = raw_pct_str.rstrip("%").strip()
        try:
            parsed_from_col = float(cleaned)
        except ValueError as exc:
            raise DatasetPairingError(
                f"Sample {sample_id_clean!r} has non-numeric adulteration_percent {raw_pct_str!r}."
            ) from exc

    if parsed_from_id is not None and parsed_from_col is not None:
        if not math.isclose(parsed_from_id, parsed_from_col, abs_tol=1e-6):
            raise DatasetPairingError(
                f"Sample {sample_id_clean!r} has conflicting adulteration percentages: "
                f"sample_id={parsed_from_id} vs column={parsed_from_col}."
            )
        pct = parsed_from_col
    elif parsed_from_col is not None:
        pct = parsed_from_col
    elif parsed_from_id is not None:
        pct = parsed_from_id
    else:
        raise DatasetPairingError(
            f"Cannot determine numeric adulteration percentage for sample {sample_id_clean!r}."
        )

    if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
        raise DatasetPairingError(
            f"Adulteration percentage for sample {sample_id_clean!r} out of [0, 100]: {pct}."
        )
    return pct


def map_adulteration_to_ground_truth(adulteration_percent: float) -> str:
    """Map numeric adulteration percentage to binary Red Chilli ground truth."""
    if not math.isfinite(adulteration_percent) or adulteration_percent < 0.0 or adulteration_percent > 100.0:
        raise DatasetPairingError(f"Invalid adulteration percentage: {adulteration_percent}")
    if adulteration_percent == 0.0:
        return RED_CHILLI_AUTHENTIC
    return RED_CHILLI_ADULTERATED


def _extract_sensor_reading(row: dict[str, str], row_number: int, sample_id: str) -> dict[str, float]:
    field_aliases = {
        "temperature": ("temperature", "temp_avg", "temperature_c", "temp"),
        "humidity": ("humidity", "humidity_avg", "humidity_pct", "hum"),
        "gas": ("gas", "gas_adc_avg", "gas_adc_mq135", "gas_adc"),
        "light": ("light", "light_lux_avg", "light_lux_bh1750", "light_lux", "lux"),
    }
    reading: dict[str, float] = {}
    for canonical, candidates in field_aliases.items():
        raw_val = None
        for col in candidates:
            if col in row and str(row[col] or "").strip() != "":
                raw_val = str(row[col]).strip()
                break
        if raw_val is None:
            raise DatasetPairingError(
                f"Row {row_number} (sample {sample_id!r}) is missing sensor field {canonical!r}."
            )
        try:
            val = float(raw_val)
        except ValueError as exc:
            raise DatasetPairingError(
                f"Row {row_number} (sample {sample_id!r}) has non-numeric {canonical!r}: {raw_val!r}."
            ) from exc
        if not math.isfinite(val):
            raise DatasetPairingError(
                f"Row {row_number} (sample {sample_id!r}) has non-finite {canonical!r}: {raw_val!r}."
            )
        reading[canonical] = val
    return reading


def load_and_pair_dataset(
    images_dir: Path | str = DEFAULT_IMAGES_DIR,
    sensor_csv: Path | str = DEFAULT_SENSOR_CSV,
    *,
    expected_samples: int | None = 11,
    expected_readings_per_sample: int = 5,
) -> tuple[list[PairedPhysicalSample], dict[str, Any]]:
    """Load sensor CSV and images, validate 1:1 physical sample pairing and ground truth."""
    images_path = Path(images_dir)
    csv_path = Path(sensor_csv)

    if not images_path.is_dir():
        raise DatasetPairingError(f"Images directory not found: {images_path}")
    if not csv_path.is_file():
        raise DatasetPairingError(f"Sensor CSV not found: {csv_path}")

    image_files = sorted(
        path
        for path in images_path.iterdir()
        if path.is_file() and path.name != ".gitkeep" and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )
    if not image_files:
        raise DatasetPairingError(f"No image files found in {images_path}")

    images_by_stem: dict[str, list[Path]] = defaultdict(list)
    for img_path in image_files:
        images_by_stem[img_path.stem].append(img_path)

    duplicate_images = {stem: paths for stem, paths in images_by_stem.items() if len(paths) > 1}
    if duplicate_images:
        raise DatasetPairingError(
            f"Duplicate image stems found in {images_path}: {sorted(duplicate_images.keys())}"
        )

    grouped_rows: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    total_sensor_rows = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise DatasetPairingError(f"Sensor CSV {csv_path} is missing required 'sample_id' column.")
        for row_num, raw_row in enumerate(reader, start=2):
            if not any(str(v or "").strip() for k, v in raw_row.items() if k is not None):
                continue
            cleaned_row = {
                str(k).strip(): str(v or "").strip()
                for k, v in raw_row.items()
                if k is not None and str(k).strip() != ""
            }
            sample_id = cleaned_row.get("sample_id", "")
            if not sample_id:
                raise DatasetPairingError(f"Row {row_num} in {csv_path} has an empty sample_id.")
            grouped_rows[sample_id].append((row_num, cleaned_row))
            total_sensor_rows += 1

    if not grouped_rows:
        raise DatasetPairingError(f"Sensor CSV {csv_path} contains 0 data rows.")

    sensor_ids = set(grouped_rows.keys())
    image_ids = set(images_by_stem.keys())
    missing_images = sorted(sensor_ids - image_ids)
    extra_images = sorted(image_ids - sensor_ids)
    if missing_images:
        raise DatasetPairingError(
            f"Sensor sample IDs without a matching image in {images_path}: {missing_images}"
        )
    if extra_images:
        raise DatasetPairingError(
            f"Image files in {images_path} without matching sensor rows: {extra_images}"
        )

    if expected_samples is not None and len(grouped_rows) != expected_samples:
        raise DatasetPairingError(
            f"Expected {expected_samples} physical samples, found {len(grouped_rows)}."
        )

    paired_samples: list[PairedPhysicalSample] = []
    for sample_id, indexed_rows in grouped_rows.items():
        if len(indexed_rows) != expected_readings_per_sample:
            raise DatasetPairingError(
                f"Sample {sample_id!r} has {len(indexed_rows)} sensor readings; "
                f"expected exactly {expected_readings_per_sample}."
            )

        pcts = {
            parse_adulteration_percent(sample_id, row.get("adulteration_percent", ""))
            for _, row in indexed_rows
        }
        if len(pcts) != 1:
            raise DatasetPairingError(
                f"Sample {sample_id!r} has inconsistent adulteration percentages across rows: {sorted(pcts)}"
            )
        pct = next(iter(pcts))
        ground_truth = map_adulteration_to_ground_truth(pct)

        img_path = images_by_stem[sample_id][0]
        img_pct = parse_adulteration_percent(img_path.stem)
        if not math.isclose(img_pct, pct, abs_tol=1e-6):
            raise DatasetPairingError(
                f"Image {img_path.name} percentage ({img_pct}) does not match sensor percentage ({pct})."
            )

        readings = tuple(
            _extract_sensor_reading(row, row_num, sample_id)
            for row_num, row in indexed_rows
        )
        paired_samples.append(
            PairedPhysicalSample(
                sample_id=sample_id,
                adulteration_percent=pct,
                ground_truth=ground_truth,
                image_path=img_path,
                sensor_readings=readings,
            )
        )

    paired_samples.sort(key=lambda item: (item.adulteration_percent, item.sample_id))

    authentic_count = sum(1 for item in paired_samples if item.ground_truth == RED_CHILLI_AUTHENTIC)
    adulterated_count = sum(1 for item in paired_samples if item.ground_truth == RED_CHILLI_ADULTERATED)
    summary = {
        "physical_samples": len(paired_samples),
        "total_sensor_readings": total_sensor_rows,
        "authentic_samples": authentic_count,
        "adulterated_samples": adulterated_count,
        "paired_samples": len(paired_samples),
        "images_dir": str(images_path),
        "sensor_csv": str(csv_path),
    }
    return paired_samples, summary


def evaluate_paired_samples(
    samples: Sequence[PairedPhysicalSample],
    fusion_service: RedChilliFusionService,
    *,
    expected_readings_per_sample: int = 5,
    extra_warnings: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Evaluate paired physical samples and build output CSV records without fabricating values."""
    rows: list[dict[str, Any]] = []
    for sample in samples:
        warnings_list = list(extra_warnings)
        image_res: dict[str, Any] | None = None
        sensor_res: dict[str, Any] | None = None
        fused_res: dict[str, Any] | None = None
        failed_reasons: list[str] = []

        try:
            image_bytes = sample.image_path.read_bytes()
            image_res = fusion_service.predict_image_red_chilli(image_bytes)
        except (OSError, ServiceError, Exception) as exc:  # noqa: BLE001
            failed_reasons.append(f"image_error: {exc}")

        try:
            sensor_res = fusion_service.predict_sensor_red_chilli(
                sample.sensor_readings,
                expected_readings=expected_readings_per_sample,
            )
        except (ServiceError, Exception) as exc:  # noqa: BLE001
            failed_reasons.append(f"sensor_error: {exc}")

        if image_res is not None and sensor_res is not None and not failed_reasons:
            try:
                from foodtrust.fusion_service import fuse_binary_probabilities

                fused_res = fuse_binary_probabilities(
                    image_res["probabilities"],
                    sensor_res["probabilities"],
                    image_weight=fusion_service.image_weight,
                    sensor_weight=fusion_service.sensor_weight,
                )
            except (ServiceError, Exception) as exc:  # noqa: BLE001
                failed_reasons.append(f"fusion_error: {exc}")

        if failed_reasons:
            status = "failed"
            warnings_list.extend(failed_reasons)
        else:
            status = "ok"

        pct_display = (
            int(sample.adulteration_percent)
            if float(sample.adulteration_percent).is_integer()
            else sample.adulteration_percent
        )
        rows.append(
            {
                "sample_id": sample.sample_id,
                "adulteration_percent": pct_display,
                "ground_truth": sample.ground_truth,
                "image_prediction": image_res["predicted_class"] if image_res else "",
                "sensor_prediction": sensor_res["predicted_class"] if sensor_res else "",
                "fused_prediction": fused_res["predicted_class"] if fused_res else "",
                "image_authentic_probability": (
                    f"{image_res['probabilities'][RED_CHILLI_AUTHENTIC]:.6f}" if image_res else ""
                ),
                "image_adulterated_probability": (
                    f"{image_res['probabilities'][RED_CHILLI_ADULTERATED]:.6f}" if image_res else ""
                ),
                "sensor_authentic_probability": (
                    f"{sensor_res['probabilities'][RED_CHILLI_AUTHENTIC]:.6f}" if sensor_res else ""
                ),
                "sensor_adulterated_probability": (
                    f"{sensor_res['probabilities'][RED_CHILLI_ADULTERATED]:.6f}" if sensor_res else ""
                ),
                "fused_authentic_probability": (
                    f"{fused_res['probabilities'][RED_CHILLI_AUTHENTIC]:.6f}" if fused_res else ""
                ),
                "fused_adulterated_probability": (
                    f"{fused_res['probabilities'][RED_CHILLI_ADULTERATED]:.6f}" if fused_res else ""
                ),
                "processing_status": status,
                "warning": "; ".join(warnings_list),
            }
        )
    return rows


def write_predictions_csv(rows: Sequence[dict[str, Any]], output_csv: Path | str) -> Path:
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in OUTPUT_COLUMNS})
    return out_path


def run_pipeline(
    *,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    sensor_csv: Path = DEFAULT_SENSOR_CSV,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    image_weight: float = DEFAULT_IMAGE_WEIGHT,
    sensor_weight: float = DEFAULT_SENSOR_WEIGHT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    samples, summary = load_and_pair_dataset(images_dir=images_dir, sensor_csv=sensor_csv)

    registry = ModelRegistry(str(REPO_ROOT), device="cpu")
    registry.load_all_or_raise()

    extra_warnings: list[str] = [
        "Image binary probabilities are conditional on the 2 Red Chilli classes.",
        f"Fusion weights={image_weight}:{sensor_weight} (experimental baseline).",
    ]
    if registry.sensor_service.version_warning:
        extra_warnings.append(f"Sensor artifact warning: {registry.sensor_service.version_warning}")

    fusion_service = RedChilliFusionService(
        registry.image_service,
        registry.sensor_service,
        image_weight=image_weight,
        sensor_weight=sensor_weight,
    )
    rows = evaluate_paired_samples(samples, fusion_service, extra_warnings=extra_warnings)
    write_predictions_csv(rows, output_csv)

    print("=" * 72)
    print("AI-FoodTrust Red Chilli Image-Sensor Fusion Evaluation")
    print("=" * 72)
    print(f"Physical samples paired   : {summary['physical_samples']}")
    print(f"Total sensor readings     : {summary['total_sensor_readings']}")
    print(f"Authentic physical count  : {summary['authentic_samples']}")
    print(f"Adulterated physical count: {summary['adulterated_samples']}")
    print(f"Output CSV                : {output_csv}")
    print("-" * 72)
    for row in rows:
        print(
            f"{row['sample_id']:<18} | GT={row['ground_truth']:<22} | "
            f"Img={row['image_prediction']} ({row['image_adulterated_probability']}) | "
            f"Sen={row['sensor_prediction']} ({row['sensor_adulterated_probability']}) | "
            f"Fused={row['fused_prediction']} ({row['fused_adulterated_probability']}) | "
            f"Status={row['processing_status']}"
        )
    print("=" * 72)
    return rows, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Red Chilli image-sensor decision-level fusion evaluation."
    )
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--sensor-csv", type=Path, default=DEFAULT_SENSOR_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--image-weight", type=float, default=DEFAULT_IMAGE_WEIGHT)
    parser.add_argument("--sensor-weight", type=float, default=DEFAULT_SENSOR_WEIGHT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pipeline(
        images_dir=args.images_dir,
        sensor_csv=args.sensor_csv,
        output_csv=args.output_csv,
        image_weight=args.image_weight,
        sensor_weight=args.sensor_weight,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
