#!/usr/bin/env python3
"""Train model klasifikasi vektor serangan CVE berbasis TF-IDF + Linear SVM."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import Counter
from typing import List, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


REQUIRED_COLUMNS = {"description", "label"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + LinearSVC untuk klasifikasi attack vector CVE"
    )
    parser.add_argument(
        "--dataset",
        default="data/labeled_cve_sample.csv",
        help="Path dataset berlabel (CSV/JSONL) dengan kolom description,label",
    )
    parser.add_argument(
        "--dataset-format",
        choices=["csv", "jsonl", "auto"],
        default="auto",
        help="Format dataset",
    )
    parser.add_argument(
        "--model-out",
        default="models/cve_attack_vector.joblib",
        help="Path output model .joblib",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporsi data test (0-1). Gunakan 0 untuk tanpa split.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=40000)
    return parser.parse_args()


def detect_format(path: pathlib.Path, explicit: str) -> str:
    if explicit != "auto":
        return explicit
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    return "csv"


def load_csv(path: pathlib.Path) -> Tuple[List[str], List[str]]:
    descriptions: List[str] = []
    labels: List[str] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV kosong atau header tidak ditemukan")

        missing = REQUIRED_COLUMNS.difference({c.strip() for c in reader.fieldnames})
        if missing:
            raise ValueError(f"Kolom wajib hilang: {', '.join(sorted(missing))}")

        for row in reader:
            desc = (row.get("description") or "").strip()
            label = (row.get("label") or "").strip()
            if not desc or not label:
                continue
            descriptions.append(desc)
            labels.append(label)

    return descriptions, labels


def load_jsonl(path: pathlib.Path) -> Tuple[List[str], List[str]]:
    descriptions: List[str] = []
    labels: List[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL invalid di baris {line_no}: {exc}") from exc

            desc = str(obj.get("description", "")).strip()
            label = str(obj.get("label", "")).strip()
            if not desc or not label:
                continue
            descriptions.append(desc)
            labels.append(label)

    return descriptions, labels


def can_stratify(labels: List[str], test_size: float) -> bool:
    if test_size <= 0 or len(labels) < 4:
        return False
    counts = Counter(labels)
    if len(counts) < 2:
        return False
    return min(counts.values()) >= 2


def build_pipeline(max_features: int) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=1,
                ),
            ),
            ("clf", LinearSVC()),
        ]
    )


def main() -> int:
    args = parse_args()
    dataset_path = pathlib.Path(args.dataset)
    if not dataset_path.exists():
        print(f"error: dataset tidak ditemukan: {dataset_path}", file=sys.stderr)
        return 1

    dataset_format = detect_format(dataset_path, args.dataset_format)

    try:
        if dataset_format == "jsonl":
            X, y = load_jsonl(dataset_path)
        else:
            X, y = load_csv(dataset_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if len(X) < 10:
        print("error: dataset terlalu kecil, minimal 10 sample", file=sys.stderr)
        return 1

    print(f"Loaded {len(X)} samples dari {dataset_path}")
    print(f"Distribusi label: {dict(Counter(y))}")

    model = build_pipeline(args.max_features)

    do_split = args.test_size > 0
    if do_split:
        stratify = y if can_stratify(y, args.test_size) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=stratify,
        )
    else:
        X_train, y_train = X, y
        X_test, y_test = [], []

    model.fit(X_train, y_train)

    if X_test:
        y_pred = model.predict(X_test)
        print("\n=== Evaluation (holdout test) ===")
        print(classification_report(y_test, y_pred, digits=3, zero_division=0))
    else:
        y_pred = model.predict(X_train)
        print("\n=== Evaluation (train set) ===")
        print(classification_report(y_train, y_pred, digits=3, zero_division=0))

    out_path = pathlib.Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"Model disimpan ke: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
