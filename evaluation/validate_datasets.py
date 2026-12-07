#!/usr/bin/env python
"""Validate Phase 2 evaluation manifests without running model inference.

Examples (run from the repository root):

    python evaluation/validate_datasets.py \
        --manifest evaluation/manifests/evaluation_manifest.csv

    python evaluation/validate_datasets.py \
        --manifest evaluation/manifests/image_manifest.csv \
        --manifest evaluation/manifests/sensor_manifest.csv \
        --manifest evaluation/manifests/combined_manifest.csv \
        --report evaluation/reports/validation_report.json

Exit codes:
    0 = validation passed with no errors
    1 = validation found errors
    2 = the command could not read the supplied manifest(s)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow both `python evaluation/validate_datasets.py` and
# `python -m evaluation.validate_datasets` from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.manifest import (  # noqa: E402
    build_report,
    format_report,
    validate_manifest_files,
)

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifests" / "evaluation_manifest.csv"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate AI-FoodTrust evaluation manifests. This script does not run models "
            "and does not compute performance metrics."
        )
    )
    parser.add_argument(
        "--manifest",
        action="append",
        dest="manifests",
        type=Path,
        help=(
            "CSV manifest to validate. Repeat for multiple files. Defaults to "
            "evaluation/manifests/evaluation_manifest.csv."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root directory used to resolve relative image_path values (default: evaluation/data).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path for a JSON validation report, e.g. evaluation/reports/validation_report.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON report instead of the compact text summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifests = args.manifests or [DEFAULT_MANIFEST]

    missing = [path for path in manifests if not path.is_file()]
    if missing:
        for path in missing:
            print(f"ERROR: manifest not found: {path}", file=sys.stderr)
        print(
            "Create a manifest from evaluation/manifests/evaluation_manifest.template.csv "
            "or pass --manifest explicitly.",
            file=sys.stderr,
        )
        return 2

    result = validate_manifest_files(manifests, data_root=args.data_root)
    report = build_report(result)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_report(report))

    return 0 if not result.has_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
