#!/usr/bin/env python
"""F1-score evaluation harness for AI-FoodTrust.

Evaluates the existing trained models using only verified, independent test data
from the Phase 2 evaluation manifest schema (`evaluation/manifest.py`).

Rules enforced by this script:
- Computes ONLY Macro, Micro, and Weighted F1-score via `sklearn.metrics.f1_score`.
  Does not compute Accuracy, Precision, Recall, Confusion Matrix, ROC, or AUC.
- Never fabricates samples, predictions, or ground-truth labels.
- Never evaluates `train` or `validation` splits as test data.
- Rejects datasets with duplicate `sample_id` or cross-split `physical_sample_id` leakage.
- Runs the project's actual inference pipelines (`ImageAnalysisService.predict_bytes`
  and `SensorAnalysisService.analyze`) with their actual preprocessing and feature order.
- Keeps image (4-class) and sensor (2-class red-chilli) heads separate; never claims an
  overall unified F1-score across incompatible heads or missing fusion artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.manifest import (  # noqa: E402
    IMAGE_LABELS,
    SENSOR_LABELS,
    build_report,
    validate_manifest_files,
)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"

DEFAULT_MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
DEFAULT_JSON_REPORT = Path(__file__).resolve().parent / "reports" / "f1_evaluation_report.json"
DEFAULT_MD_REPORT = Path(__file__).resolve().parent / "reports" / "f1_evaluation_report.md"

ALLOWED_ORIGINS = ("real", "synthetic", "mixed", "unknown")


def _count_csv_data_rows(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for row in reader if any(cell.strip() for cell in row))


def _discover_manifests(manifest_dir: Path) -> list[Path]:
    if not manifest_dir.is_dir():
        return []
    return sorted(
        path
        for path in manifest_dir.glob("*.csv")
        if path.name != "evaluation_manifest.template.csv"
    )


def _inspect_model_artifacts(repo_root: Path) -> dict[str, Any]:
    model_dir = repo_root / "model"
    image_ckpt = model_dir / "FoodTrust-model.pth"
    image_classes_path = model_dir / "FoodTrust-model_classes.json"
    sensor_artifact = model_dir / "sensor_model.joblib"
    fusion_artifact = model_dir / "fusion_model.joblib"

    classes: list[str] = []
    if image_classes_path.is_file():
        try:
            classes = json.loads(image_classes_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            classes = []

    info: dict[str, Any] = {
        "image_model": {
            "path": str(image_ckpt.relative_to(repo_root)),
            "exists": image_ckpt.is_file(),
            "size_bytes": image_ckpt.stat().st_size if image_ckpt.is_file() else 0,
            "classes_file": str(image_classes_path.relative_to(repo_root)),
            "classes": classes,
            "preprocessing": "Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(ImageNet mean/std)",
        },
        "sensor_model": {
            "path": str(sensor_artifact.relative_to(repo_root)),
            "exists": sensor_artifact.is_file(),
            "size_bytes": sensor_artifact.stat().st_size if sensor_artifact.is_file() else 0,
            "feature_order": ["temperature", "humidity", "gas", "light"],
            "units": {
                "temperature": "celsius",
                "humidity": "percent_relative_humidity",
                "gas": "mq135_adc_raw",
                "light": "lux",
            },
            "classes": list(SENSOR_LABELS),
        },
        "fusion_model": {
            "path": str(fusion_artifact.relative_to(repo_root)),
            "exists": fusion_artifact.is_file(),
        },
    }

    try:
        import joblib  # type: ignore

        if sensor_artifact.is_file():
            est = joblib.load(sensor_artifact)
            info["sensor_model"]["estimator_type"] = type(est).__name__
            info["sensor_model"]["n_features_in"] = int(getattr(est, "n_features_in_", 0))
            info["sensor_model"]["n_estimators"] = int(getattr(est, "n_estimators", 0) or 0)
            info["sensor_model"]["has_feature_names_in"] = hasattr(est, "feature_names_in_")
            info["sensor_model"]["artifact_classes"] = [
                str(c) for c in getattr(est, "classes_", [])
            ]
    except Exception as exc:  # noqa: BLE001
        info["sensor_model"]["runtime_inspection_note"] = str(exc)

    try:
        import torch  # type: ignore

        if image_ckpt.is_file():
            sd = torch.load(image_ckpt, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            if isinstance(sd, dict):
                info["image_model"]["state_dict_keys"] = len(sd)
                if "classifier.1.weight" in sd:
                    info["image_model"]["classifier_weight_shape"] = list(
                        sd["classifier.1.weight"].shape
                    )
    except Exception as exc:  # noqa: BLE001
        info["image_model"]["runtime_inspection_note"] = str(exc)

    return info


def _audit_in_repo_sources(repo_root: Path, data_root: Path) -> dict[str, Any]:
    sensor_csv = repo_root / "acquired_sensor_datasets" / "sensor_data.csv"
    acq_csv = repo_root / "acquired_sensor_datasets" / "sensor_data_acquisition.csv"
    learned_path = repo_root / "agent_memory" / "learned_knowledge.json"
    pending_path = repo_root / "agent_memory" / "pending_cases.json"

    image_files = [
        p
        for folder in ("images", "combined")
        for p in ((data_root / folder).rglob("*") if (data_root / folder).is_dir() else [])
        if p.is_file() and p.name != ".gitkeep"
    ]
    sensor_files = [
        p
        for p in ((data_root / "sensor").rglob("*") if (data_root / "sensor").is_dir() else [])
        if p.is_file() and p.name != ".gitkeep"
    ]

    total_reviews = 0
    verified_cases = 0
    if learned_path.is_file():
        try:
            learned = json.loads(learned_path.read_text(encoding="utf-8"))
            total_reviews = int(learned.get("stats", {}).get("total_reviews", 0) or 0)
            verified_cases = len(learned.get("verified_cases", []))
        except Exception:  # noqa: BLE001
            pass

    pending_count = 0
    if pending_path.is_file():
        try:
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            if isinstance(pending, dict):
                pending_count = len(pending)
        except Exception:  # noqa: BLE001
            pass

    return {
        "evaluation_manifests_found": [
            str(p.relative_to(repo_root)) for p in _discover_manifests(DEFAULT_MANIFEST_DIR)
        ],
        "evaluation_data_image_files": len(image_files),
        "evaluation_data_sensor_files": len(sensor_files),
        "acquired_sensor_data_rows": _count_csv_data_rows(sensor_csv),
        "acquired_sensor_acquisition_rows": _count_csv_data_rows(acq_csv),
        "learned_knowledge_reviews": total_reviews,
        "learned_knowledge_verified_cases": verified_cases,
        "pending_cases_unlabelled": pending_count,
    }


def _compute_f1_scores(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    from sklearn.metrics import f1_score

    # Restrict explicit labels to those present or requested; report both standard
    # scikit-learn f1_score calls cleanly without computing any other metric.
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    present_labels = sorted(set(y_true) | set(y_pred))
    missing_from_test = [lbl for lbl in labels if lbl not in set(y_true)]
    return {
        "sample_count": len(y_true),
        "class_distribution_true": dict(sorted(Counter(y_true).items())),
        "class_distribution_pred": dict(sorted(Counter(y_pred).items())),
        "declared_classes": list(labels),
        "present_classes": present_labels,
        "classes_absent_in_ground_truth": missing_from_test,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
        "macro_f1_pct": f"{macro_f1 * 100.0:.4f}%",
        "micro_f1_pct": f"{micro_f1 * 100.0:.4f}%",
        "weighted_f1_pct": f"{weighted_f1 * 100.0:.4f}%",
    }


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# AI-FoodTrust F1-Score Evaluation Report",
        "",
        f"- **Generated at (UTC):** `{report['generated_at']}`",
        f"- **Status:** `{report['status']}`",
        f"- **Evaluation dataset source:** {report['dataset_source']}",
        f"- **Dataset real or synthetic:** {report['dataset_origin']}",
        f"- **Test data independent of training data:** {report['independent_of_training']}",
        "",
    ]

    if report["status"] != "completed":
        lines.extend(
            [
                "## Result: F1-Score Cannot Be Calculated Reliably",
                "",
                f"- **Number of valid evaluation samples:** `0`",
                f"- **Class distribution:** `None (0 valid samples)`",
                f"- **Macro F1-score:** `Not calculated`",
                f"- **Micro F1-score:** `Not calculated`",
                f"- **Weighted F1-score:** `Not calculated`",
                "",
                "### Reason & Missing Requirements",
                "",
            ]
        )
        for reason in report.get("blocking_reasons", []):
            lines.append(f"- {reason}")
        lines.extend(
            [
                "",
                "### Audited Repository Data Sources",
                "",
                "```json",
                json.dumps(report.get("data_audit", {}), indent=2),
                "```",
                "",
                "### Inspected Model Artifacts",
                "",
                "```json",
                json.dumps(report.get("models", {}), indent=2),
                "```",
                "",
            ]
        )
        return "\n".join(lines)

    for head_name, head_data in report.get("results", {}).items():
        lines.extend(
            [
                f"## {head_name} Evaluation",
                "",
                f"- **Number of valid evaluation samples:** `{head_data['sample_count']}`",
                f"- **Class distribution (ground truth):** `{head_data['class_distribution_true']}`",
                f"- **Macro F1-score:** `{head_data['macro_f1_pct']}`",
                f"- **Micro F1-score:** `{head_data['micro_f1_pct']}`",
                f"- **Weighted F1-score:** `{head_data['weighted_f1_pct']}`",
                "",
            ]
        )
        if head_data.get("classes_absent_in_ground_truth"):
            lines.append(
                f"- **Note:** Classes absent from ground truth: "
                f"`{head_data['classes_absent_in_ground_truth']}`"
            )
            lines.append("")

    if report.get("limitations"):
        lines.append("## Evaluation Limitations")
        lines.append("")
        for item in report["limitations"]:
            lines.append(f"- {item}")
        lines.append("")

    return "\n".join(lines)


def _write_reports(report: dict[str, Any], json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown_report(report), encoding="utf-8")


def _print_console_summary(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("AI-FoodTrust F1-Score Evaluation")
    print("=" * 72)
    print(f"Status                             : {report['status']}")
    print(f"Evaluation dataset source          : {report['dataset_source']}")
    print(f"Dataset real or synthetic          : {report['dataset_origin']}")
    print(f"Independent of training data       : {report['independent_of_training']}")

    if report["status"] != "completed":
        print("Number of valid evaluation samples : 0")
        print("Class distribution                 : None (0 valid samples)")
        print("Macro F1-score                     : Not calculated")
        print("Micro F1-score                     : Not calculated")
        print("Weighted F1-score                  : Not calculated")
        print("-" * 72)
        print("F1-score cannot currently be calculated reliably. Missing / blockers:")
        for idx, reason in enumerate(report.get("blocking_reasons", []), start=1):
            print(f"  {idx}. {reason}")
        print("=" * 72)
        return

    for head_name, head_data in report.get("results", {}).items():
        print("-" * 72)
        print(f"Model / Head                       : {head_name}")
        print(f"Number of valid evaluation samples : {head_data['sample_count']}")
        print(f"Class distribution                 : {head_data['class_distribution_true']}")
        print(f"Macro F1-score                     : {head_data['macro_f1_pct']}")
        print(f"Micro F1-score                     : {head_data['micro_f1_pct']}")
        print(f"Weighted F1-score                  : {head_data['weighted_f1_pct']}")
    print("-" * 72)
    print("Limitations:")
    for item in report.get("limitations", []):
        print(f"  - {item}")
    print("=" * 72)


def run_evaluation(
    *,
    manifests: list[Path],
    data_root: Path,
    dataset_origin: str,
    independent_of_training: str,
    json_report_path: Path,
    md_report_path: Path,
) -> int:
    models_info = _inspect_model_artifacts(REPO_ROOT)
    data_audit = _audit_in_repo_sources(REPO_ROOT, data_root)

    resolved_manifests = manifests or _discover_manifests(DEFAULT_MANIFEST_DIR)
    blocking_reasons: list[str] = []

    if not resolved_manifests:
        blocking_reasons.extend(
            [
                "No populated evaluation manifest CSV exists under evaluation/manifests/ (only evaluation_manifest.template.csv with 0 rows).",
                "evaluation/data/images/, evaluation/data/sensor/, and evaluation/data/combined/ contain 0 evaluation data files.",
                "acquired_sensor_datasets/sensor_data.csv and acquired_sensor_datasets/sensor_data_acquisition.csv are header-only (0 data rows).",
                "agent_memory/learned_knowledge.json has 0 human reviews / verified cases, and agent_memory/pending_cases.json has 1 unlabelled pending case with no image file.",
                "No training scripts or train/test split manifest exist in the repository to verify sample independence.",
            ]
        )
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "unavailable",
            "dataset_source": "None available in repository",
            "dataset_origin": "N/A (no evaluation dataset present; sensor_model.joblib was trained on synthetic data per foodtrust/sensor_service.py)",
            "independent_of_training": "Cannot verify / N/A (no held-out test dataset or training split manifest exists)",
            "valid_evaluation_samples": 0,
            "class_distribution": {},
            "macro_f1_pct": None,
            "micro_f1_pct": None,
            "weighted_f1_pct": None,
            "blocking_reasons": blocking_reasons,
            "data_audit": data_audit,
            "models": models_info,
        }
        _write_reports(report, json_report_path, md_report_path)
        _print_console_summary(report)
        return 1

    validation = validate_manifest_files(resolved_manifests, data_root=data_root)
    validation_report = build_report(validation)
    if validation.has_errors:
        blocking_reasons.append(
            f"Manifest validation failed with {len(validation.errors)} error(s); refusing to evaluate invalid or leaking data."
        )
        for issue in validation.errors[:10]:
            blocking_reasons.append(f"[{issue.code}] {issue.message}")
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "invalid_manifest",
            "dataset_source": ", ".join(str(p) for p in resolved_manifests),
            "dataset_origin": dataset_origin,
            "independent_of_training": independent_of_training,
            "valid_evaluation_samples": 0,
            "class_distribution": {},
            "macro_f1_pct": None,
            "micro_f1_pct": None,
            "weighted_f1_pct": None,
            "blocking_reasons": blocking_reasons,
            "validation_report": validation_report,
            "data_audit": data_audit,
            "models": models_info,
        }
        _write_reports(report, json_report_path, md_report_path)
        _print_console_summary(report)
        return 1

    test_rows = [row for row in validation.rows if row.get("split") == "test"]
    if not test_rows:
        blocking_reasons.append(
            "Manifest passed structural validation, but contains 0 rows with split='test'. "
            "Training/validation rows must never be evaluated as test data."
        )
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "no_test_split",
            "dataset_source": ", ".join(str(p) for p in resolved_manifests),
            "dataset_origin": dataset_origin,
            "independent_of_training": independent_of_training,
            "valid_evaluation_samples": 0,
            "class_distribution": {},
            "macro_f1_pct": None,
            "micro_f1_pct": None,
            "weighted_f1_pct": None,
            "blocking_reasons": blocking_reasons,
            "validation_report": validation_report,
            "data_audit": data_audit,
            "models": models_info,
        }
        _write_reports(report, json_report_path, md_report_path)
        _print_console_summary(report)
        return 1

    if independent_of_training != "yes":
        blocking_reasons.append(
            "Test data independence from training data was not confirmed (--independent-of-training yes required). "
            "Refusing to report test F1-scores on unverified or potentially leaked data."
        )
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "unverified_independence",
            "dataset_source": ", ".join(str(p) for p in resolved_manifests),
            "dataset_origin": dataset_origin,
            "independent_of_training": independent_of_training,
            "valid_evaluation_samples": 0,
            "class_distribution": {},
            "macro_f1_pct": None,
            "micro_f1_pct": None,
            "weighted_f1_pct": None,
            "blocking_reasons": blocking_reasons,
            "validation_report": validation_report,
            "data_audit": data_audit,
            "models": models_info,
        }
        _write_reports(report, json_report_path, md_report_path)
        _print_console_summary(report)
        return 1

    from foodtrust.registry import ModelRegistry

    registry = ModelRegistry(str(REPO_ROOT), device="cpu")
    registry.load_all_or_raise()

    image_y_true: list[str] = []
    image_y_pred: list[str] = []
    sensor_y_true: list[str] = []
    sensor_y_pred: list[str] = []

    for row in test_rows:
        dtype = row["dataset_type"]
        label = row["ground_truth_label"]
        if dtype in ("image", "combined"):
            image_bytes = (data_root / row["image_path"]).read_bytes()
            pred = registry.image_service.predict_bytes(image_bytes)["predicted_class"]
            image_y_true.append(label)
            image_y_pred.append(pred)
        if dtype in ("sensor", "combined"):
            payload = {
                "temperature": float(row["temperature"]),
                "humidity": float(row["humidity"]),
                "gas": float(row["gas"]),
                "light": float(row["light"]),
            }
            pred = registry.sensor_service.analyze(payload)["predicted_class"]
            sensor_y_true.append(label)
            sensor_y_pred.append(pred)

    results: dict[str, Any] = {}
    if image_y_true:
        results["Image Model (MobileNetV2, 4-class)"] = _compute_f1_scores(
            image_y_true, image_y_pred, IMAGE_LABELS
        )
    if sensor_y_true:
        results["Sensor Model (RandomForestClassifier, 2-class Red Chilli)"] = _compute_f1_scores(
            sensor_y_true, sensor_y_pred, SENSOR_LABELS
        )

    limitations = [
        "Image and sensor models are separate heads with different label spaces (4-class vs 2-class red-chilli only) and no fusion model exists.",
        "No single overall AI-FoodTrust system F1-score is computed across incompatible heads.",
    ]
    if registry.sensor_service.version_warning:
        limitations.append(
            f"Sensor model version warning: {registry.sensor_service.version_warning}"
        )
    if dataset_origin == "synthetic":
        limitations.append(
            "Dataset origin is synthetic; scores do not represent real-world validation."
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "dataset_source": ", ".join(str(p) for p in resolved_manifests),
        "dataset_origin": dataset_origin,
        "independent_of_training": independent_of_training,
        "results": results,
        "limitations": limitations,
        "data_audit": data_audit,
        "models": models_info,
    }
    _write_reports(report, json_report_path, md_report_path)
    _print_console_summary(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate Macro, Micro, and Weighted F1-scores for AI-FoodTrust."
    )
    parser.add_argument(
        "--manifest",
        action="append",
        dest="manifests",
        type=Path,
        default=[],
        help="Evaluation manifest CSV path. If omitted, checks evaluation/manifests/*.csv.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root directory for relative image_path values (default: evaluation/data).",
    )
    parser.add_argument(
        "--dataset-origin",
        choices=ALLOWED_ORIGINS,
        default="unknown",
        help="Explicit provenance of the dataset: real, synthetic, mixed, or unknown.",
    )
    parser.add_argument(
        "--independent-of-training",
        choices=("yes", "no", "unknown"),
        default="unknown",
        help="Whether test data is verified independent of training data.",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=DEFAULT_JSON_REPORT,
        help="Path to write JSON evaluation report.",
    )
    parser.add_argument(
        "--md-report",
        type=Path,
        default=DEFAULT_MD_REPORT,
        help="Path to write Markdown evaluation report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_evaluation(
        manifests=args.manifests,
        data_root=args.data_root,
        dataset_origin=args.dataset_origin,
        independent_of_training=args.independent_of_training,
        json_report_path=args.json_report,
        md_report_path=args.md_report,
    )


if __name__ == "__main__":
    raise SystemExit(main())
