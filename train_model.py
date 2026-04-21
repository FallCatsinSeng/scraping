#!/usr/bin/env python3
"""Train model klasifikasi vektor serangan CVE berbasis TF-IDF + Linear SVM."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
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
    parser.add_argument(
        "--report-dir",
        default="reports/training_latest",
        help="Folder output artefak evaluasi (JSON/CSV/chart)",
    )
    parser.add_argument(
        "--skip-charts",
        action="store_true",
        help="Skip pembuatan PNG chart evaluasi",
    )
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


def write_per_label_metrics_csv(
    report_dict: Dict[str, object], labels: List[str], out_path: pathlib.Path
) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label", "precision", "recall", "f1_score", "support"],
        )
        writer.writeheader()
        for label in labels:
            row = report_dict.get(label, {})
            if not isinstance(row, dict):
                row = {}
            writer.writerow(
                {
                    "label": label,
                    "precision": float(row.get("precision", 0.0)),
                    "recall": float(row.get("recall", 0.0)),
                    "f1_score": float(row.get("f1-score", 0.0)),
                    "support": int(row.get("support", 0)),
                }
            )


def write_confusion_matrix_csv(
    matrix: List[List[int]], labels: List[str], out_path: pathlib.Path
) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def save_charts(
    report_dict: Dict[str, object],
    labels: List[str],
    matrix: List[List[int]],
    report_dir: pathlib.Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"warning: chart gagal dibuat ({exc})", file=sys.stderr)
        return

    cm = np.array(matrix)

    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
    fig_cm.colorbar(im, ax=ax_cm)
    ax_cm.set_title("Confusion Matrix")
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_xticks(np.arange(len(labels)))
    ax_cm.set_yticks(np.arange(len(labels)))
    ax_cm.set_xticklabels(labels, rotation=30, ha="right")
    ax_cm.set_yticklabels(labels)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig_cm.tight_layout()
    fig_cm.savefig(report_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig_cm)

    precisions = []
    recalls = []
    f1_scores = []
    for label in labels:
        row = report_dict.get(label, {})
        if not isinstance(row, dict):
            row = {}
        precisions.append(float(row.get("precision", 0.0)))
        recalls.append(float(row.get("recall", 0.0)))
        f1_scores.append(float(row.get("f1-score", 0.0)))

    x = np.arange(len(labels))
    width = 0.25

    fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
    ax_bar.bar(x - width, precisions, width=width, label="Precision")
    ax_bar.bar(x, recalls, width=width, label="Recall")
    ax_bar.bar(x + width, f1_scores, width=width, label="F1")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_title("Per-Label Metrics")
    ax_bar.set_ylabel("Score")
    ax_bar.set_xlabel("Label")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=30, ha="right")
    ax_bar.legend()
    fig_bar.tight_layout()
    fig_bar.savefig(report_dir / "per_label_metrics.png", dpi=180)
    plt.close(fig_bar)


def write_summary_json(
    *,
    out_path: pathlib.Path,
    dataset_path: pathlib.Path,
    model_out_path: pathlib.Path,
    total_samples: int,
    train_samples: int,
    eval_samples: int,
    eval_split_name: str,
    labels: List[str],
    report_dict: Dict[str, object],
) -> None:
    macro_avg = report_dict.get("macro avg", {})
    weighted_avg = report_dict.get("weighted avg", {})

    def metric(d: object, key: str) -> float:
        if isinstance(d, dict):
            return float(d.get(key, 0.0))
        return 0.0

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "model_path": str(model_out_path),
        "total_samples": total_samples,
        "train_samples": train_samples,
        "eval_samples": eval_samples,
        "eval_split": eval_split_name,
        "labels": labels,
        "accuracy": float(report_dict.get("accuracy", 0.0)),
        "macro_avg": {
            "precision": metric(macro_avg, "precision"),
            "recall": metric(macro_avg, "recall"),
            "f1_score": metric(macro_avg, "f1-score"),
        },
        "weighted_avg": {
            "precision": metric(weighted_avg, "precision"),
            "recall": metric(weighted_avg, "recall"),
            "f1_score": metric(weighted_avg, "f1-score"),
        },
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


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
        X_train, X_eval, y_train, y_eval = train_test_split(
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            stratify=stratify,
        )
        eval_name = "holdout_test"
    else:
        X_train, y_train = X, y
        X_eval, y_eval = X_train, y_train
        eval_name = "train"

    model.fit(X_train, y_train)

    y_pred = model.predict(X_eval)
    text_report = classification_report(y_eval, y_pred, digits=3, zero_division=0)
    report_dict: Dict[str, object] = classification_report(
        y_eval,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    print(f"\n=== Evaluation ({eval_name}) ===")
    print(text_report)

    out_path = pathlib.Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"Model disimpan ke: {out_path}")

    labels = [str(x) for x in model.named_steps["clf"].classes_.tolist()]
    cm = confusion_matrix(y_eval, y_pred, labels=labels)

    report_dir = pathlib.Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    per_label_csv = report_dir / "per_label_metrics.csv"
    confusion_csv = report_dir / "confusion_matrix.csv"
    summary_json = report_dir / "summary.json"

    write_per_label_metrics_csv(report_dict, labels, per_label_csv)
    write_confusion_matrix_csv(cm.tolist(), labels, confusion_csv)
    write_summary_json(
        out_path=summary_json,
        dataset_path=dataset_path,
        model_out_path=out_path,
        total_samples=len(X),
        train_samples=len(X_train),
        eval_samples=len(X_eval),
        eval_split_name=eval_name,
        labels=labels,
        report_dict=report_dict,
    )

    if not args.skip_charts:
        save_charts(report_dict, labels, cm.tolist(), report_dir)

    print(f"Training report tersimpan di: {report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
