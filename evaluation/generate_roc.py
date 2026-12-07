#!/usr/bin/env python
"""Generate exploratory Red Chilli ROC curves from physical sample-level predictions.

Reads:
- evaluation/data/combined/fusion_predictions.csv

Outputs:
- evaluation/data/combined/red_chilli_roc_curve.png
- evaluation/data/combined/red_chilli_roc_data.csv

Methodological constraints:
- Positive class: Red_Chilli_Adulterated
- Negative class: Red_Chilli_Authentic
- Uses one observation per physical sample (never repeated sensor readings).
- Uses ground-truth labels, never model predictions, as ROC targets.
- Excludes Turmeric completely.
- Refuses to generate a ROC curve if either ground-truth class is absent.
- Does NOT calculate or report AUC.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from sklearn.metrics import roc_curve

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foodtrust.fusion_service import (  # noqa: E402
    RED_CHILLI_ADULTERATED,
    RED_CHILLI_AUTHENTIC,
)

DEFAULT_PREDICTIONS_CSV = (
    Path(__file__).resolve().parent / "data" / "combined" / "fusion_predictions.csv"
)
DEFAULT_ROC_PNG = (
    Path(__file__).resolve().parent / "data" / "combined" / "red_chilli_roc_curve.png"
)
DEFAULT_ROC_CSV = (
    Path(__file__).resolve().parent / "data" / "combined" / "red_chilli_roc_data.csv"
)

EXPLORATORY_WARNING_LABEL = (
    "Exploratory ROC — 11 physical samples; only 1 authentic sample. "
    "Not sufficient for generalization claims."
)

MODEL_SCORE_COLUMNS = (
    ("image", "Image-only (MobileNetV2 binary)", "image_adulterated_probability"),
    ("sensor", "Sensor-only (RandomForest avg)", "sensor_adulterated_probability"),
    ("fused", "Fused (50:50 decision fusion)", "fused_adulterated_probability"),
)


class RocGenerationError(ValueError):
    """Raised when ROC generation cannot proceed reliably from available inputs."""


def load_sample_level_predictions(predictions_csv: Path | str) -> list[dict[str, Any]]:
    """Load and validate one-row-per-physical-sample predictions for Red Chilli ROC."""
    csv_path = Path(predictions_csv)
    if not csv_path.is_file():
        raise RocGenerationError(f"Predictions CSV not found: {csv_path}")

    rows: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise RocGenerationError(f"Predictions CSV {csv_path} has no header.")
        required_cols = {
            "sample_id",
            "ground_truth",
            "processing_status",
            "image_adulterated_probability",
            "sensor_adulterated_probability",
            "fused_adulterated_probability",
        }
        missing_cols = sorted(required_cols - set(reader.fieldnames))
        if missing_cols:
            raise RocGenerationError(
                f"Predictions CSV {csv_path} is missing required columns: {missing_cols}"
            )

        for row_num, raw in enumerate(reader, start=2):
            sample_id = str(raw.get("sample_id", "") or "").strip()
            if not sample_id:
                raise RocGenerationError(f"Row {row_num} has an empty sample_id.")
            if sample_id in seen_sample_ids:
                raise RocGenerationError(
                    f"Duplicate physical sample_id {sample_id!r} in {csv_path}; "
                    "ROC requires exactly one observation per physical sample."
                )
            seen_sample_ids.add(sample_id)

            gt = str(raw.get("ground_truth", "") or "").strip()
            if gt not in (RED_CHILLI_AUTHENTIC, RED_CHILLI_ADULTERATED):
                raise RocGenerationError(
                    f"Row {row_num} ({sample_id!r}) has unsupported ground_truth {gt!r}. "
                    "Only Red Chilli classes are allowed."
                )

            status = str(raw.get("processing_status", "") or "").strip().lower()
            if status != "ok":
                continue

            parsed_scores: dict[str, float] = {}
            for key, _label, col in MODEL_SCORE_COLUMNS:
                raw_score = str(raw.get(col, "") or "").strip()
                try:
                    val = float(raw_score)
                except ValueError as exc:
                    raise RocGenerationError(
                        f"Row {row_num} ({sample_id!r}) has non-numeric {col}={raw_score!r}."
                    ) from exc
                if not math.isfinite(val) or val < 0.0 or val > 1.0:
                    raise RocGenerationError(
                        f"Row {row_num} ({sample_id!r}) has out-of-range {col}={val}."
                    )
                parsed_scores[key] = val

            rows.append(
                {
                    "sample_id": sample_id,
                    "ground_truth": gt,
                    "y_true": 1 if gt == RED_CHILLI_ADULTERATED else 0,
                    **parsed_scores,
                }
            )

    if not rows:
        raise RocGenerationError("No valid processed rows found for ROC generation.")

    authentic_count = sum(1 for r in rows if r["y_true"] == 0)
    adulterated_count = sum(1 for r in rows if r["y_true"] == 1)
    if authentic_count == 0 or adulterated_count == 0:
        raise RocGenerationError(
            "ROC curve requires both ground-truth classes "
            f"({RED_CHILLI_AUTHENTIC} and {RED_CHILLI_ADULTERATED}); "
            f"found authentic={authentic_count}, adulterated={adulterated_count}."
        )

    return rows


def compute_roc_curves(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute ROC curves using sklearn.metrics.roc_curve without computing AUC."""
    if not rows:
        raise RocGenerationError("Cannot compute ROC curves from empty rows.")

    y_true = [int(row["y_true"]) for row in rows]
    authentic_count = sum(1 for y in y_true if y == 0)
    adulterated_count = sum(1 for y in y_true if y == 1)
    if authentic_count == 0 or adulterated_count == 0:
        raise RocGenerationError(
            "Cannot compute ROC curve when only one ground-truth class is present "
            f"(authentic={authentic_count}, adulterated={adulterated_count})."
        )

    curves: dict[str, dict[str, Any]] = {}
    for key, display_label, _col in MODEL_SCORE_COLUMNS:
        y_score = [float(row[key]) for row in rows]
        fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
        curves[key] = {
            "label": display_label,
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "thresholds": [float(v) for v in thresholds],
        }

    total_samples = len(rows)
    if total_samples == 11 and authentic_count == 1:
        note = EXPLORATORY_WARNING_LABEL
    else:
        note = (
            f"Exploratory ROC — {total_samples} physical samples; "
            f"{authentic_count} authentic sample(s), {adulterated_count} adulterated sample(s). "
            "Not sufficient for generalization claims."
        )

    return {
        "total_samples": total_samples,
        "authentic_samples": authentic_count,
        "adulterated_samples": adulterated_count,
        "positive_class": RED_CHILLI_ADULTERATED,
        "negative_class": RED_CHILLI_AUTHENTIC,
        "exploratory_note": note,
        "curves": curves,
    }


def save_roc_data_csv(roc_result: dict[str, Any], output_csv: Path | str) -> Path:
    """Write ROC curve coordinates (FPR, TPR, thresholds) to CSV without AUC."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "model_label",
        "fpr",
        "tpr",
        "threshold",
        "authentic_samples",
        "adulterated_samples",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, curve in roc_result["curves"].items():
            for fpr_v, tpr_v, thr_v in zip(curve["fpr"], curve["tpr"], curve["thresholds"]):
                writer.writerow(
                    {
                        "model": key,
                        "model_label": curve["label"],
                        "fpr": f"{fpr_v:.6f}",
                        "tpr": f"{tpr_v:.6f}",
                        "threshold": "inf" if math.isinf(thr_v) else f"{thr_v:.6f}",
                        "authentic_samples": roc_result["authentic_samples"],
                        "adulterated_samples": roc_result["adulterated_samples"],
                    }
                )
    return out_path


def save_roc_plot(roc_result: dict[str, Any], output_png: Path | str) -> Path:
    """Render and save the three Red Chilli ROC curves using matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = {
        "image": {"color": "#d95f02", "linestyle": "--", "marker": "o", "linewidth": 2.0},
        "sensor": {"color": "#1b9e77", "linestyle": "-.", "marker": "s", "linewidth": 2.0},
        "fused": {"color": "#386cb0", "linestyle": "-", "marker": "^", "linewidth": 2.4},
    }

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=150)
    for key, curve in roc_result["curves"].items():
        style = styles.get(key, {"linewidth": 2.0})
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            label=curve["label"],
            markersize=5,
            **style,
        )

    ax.plot([0.0, 1.0], [0.0, 1.0], color="#888888", linestyle=":", linewidth=1.2, label="Random baseline")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(
        "Red Chilli Adulteration ROC Curves (Positive: Red_Chilli_Adulterated)\n"
        f"{roc_result['exploratory_note']}",
        fontsize=10.5,
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.text(
        0.5,
        0.01,
        f"Physical samples: n={roc_result['total_samples']} "
        f"(Authentic={roc_result['authentic_samples']}, "
        f"Adulterated={roc_result['adulterated_samples']}) | "
        "AUC intentionally omitted",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_roc_outputs(
    *,
    predictions_csv: Path = DEFAULT_PREDICTIONS_CSV,
    output_png: Path = DEFAULT_ROC_PNG,
    output_csv: Path = DEFAULT_ROC_CSV,
) -> dict[str, Any]:
    rows = load_sample_level_predictions(predictions_csv)
    roc_result = compute_roc_curves(rows)
    save_roc_data_csv(roc_result, output_csv)
    save_roc_plot(roc_result, output_png)

    print("=" * 72)
    print("AI-FoodTrust Red Chilli Exploratory ROC Generation")
    print("=" * 72)
    print(f"Input predictions CSV  : {predictions_csv}")
    print(f"Physical samples used  : {roc_result['total_samples']}")
    print(f"Authentic samples      : {roc_result['authentic_samples']}")
    print(f"Adulterated samples    : {roc_result['adulterated_samples']}")
    print(f"Methodological label   : {roc_result['exploratory_note']}")
    print(f"ROC plot saved         : {output_png}")
    print(f"ROC coordinates saved  : {output_csv}")
    print("=" * 72)
    return roc_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate exploratory Red Chilli ROC curves from fusion_predictions.csv."
    )
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_ROC_PNG)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_ROC_CSV)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    generate_roc_outputs(
        predictions_csv=args.predictions_csv,
        output_png=args.output_png,
        output_csv=args.output_csv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
