#!/usr/bin/env python3
"""Inferensi attack vector CVE dari stdin (JSONL/text) menggunakan model tersimpan."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Tuple

import joblib

try:
    from rich.console import Console
    from rich.table import Table
except Exception:  # pragma: no cover
    Console = None
    Table = None


LABEL_COLOR = {
    "RCE": "bold red",
    "SQLi": "bold yellow",
    "XSS": "bold magenta",
    "PrivEsc": "bold cyan",
    "DDoS": "bold white on red",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Klasifikasi deskripsi CVE via stdin memakai model TF-IDF + SVM"
    )
    parser.add_argument(
        "--model",
        default="models/cve_attack_vector.joblib",
        help="Path model .joblib hasil training",
    )
    parser.add_argument(
        "--format",
        choices=["table", "jsonl"],
        default="table",
        help="Format output",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "jsonl", "text"],
        default="auto",
        help="Format input stdin",
    )
    parser.add_argument(
        "--max-description-len",
        type=int,
        default=120,
        help="Panjang ringkasan deskripsi untuk mode table",
    )
    return parser.parse_args()


def short_text(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def parse_line(line: str, input_format: str) -> Tuple[Dict[str, Any], str]:
    raw = line.strip()
    if not raw:
        raise ValueError("empty")

    if input_format in {"jsonl", "auto"}:
        if input_format == "jsonl" or raw.startswith("{"):
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("json object expected")
            desc = str(obj.get("description", "")).strip()
            if not desc:
                raise ValueError("description kosong")
            return obj, desc

    obj = {"description": raw}
    return obj, raw


def compute_margin(model: Any, descriptions: List[str]) -> List[float]:
    try:
        decision = model.decision_function(descriptions)
    except Exception:
        return [0.0 for _ in descriptions]

    if hasattr(decision, "ndim") and decision.ndim == 1:
        return [float(abs(v)) for v in decision.tolist()]

    margins: List[float] = []
    for row in decision.tolist():
        ordered = sorted((float(v) for v in row), reverse=True)
        if len(ordered) >= 2:
            margins.append(ordered[0] - ordered[1])
        elif ordered:
            margins.append(abs(ordered[0]))
        else:
            margins.append(0.0)
    return margins


def render_table(rows: List[Dict[str, Any]], max_len: int) -> None:
    if Console is None or Table is None:
        for i, row in enumerate(rows, start=1):
            print(
                f"{i:03d} | {row.get('cve_id','-')} | {row['predicted_label']:<7} | "
                f"{row['margin_score']:.3f} | {short_text(row['description'], max_len)}"
            )
        return

    table = Table(title="AI Cyber Threat Intelligence", show_lines=False)
    table.add_column("#", style="dim", justify="right")
    table.add_column("CVE ID", style="cyan")
    table.add_column("CVSS", justify="right")
    table.add_column("Prediksi", justify="center")
    table.add_column("Margin", justify="right")
    table.add_column("Deskripsi")

    for i, row in enumerate(rows, start=1):
        label = row["predicted_label"]
        style = LABEL_COLOR.get(label, "bold green")
        cvss = row.get("cvss_score")
        cvss_display = "-" if cvss is None else f"{float(cvss):.1f}"
        table.add_row(
            str(i),
            str(row.get("cve_id", "-")),
            cvss_display,
            f"[{style}] {label} [/]",
            f"{row['margin_score']:.3f}",
            short_text(row["description"], max_len),
        )

    Console().print(table)


def main() -> int:
    args = parse_args()

    try:
        model = joblib.load(args.model)
    except FileNotFoundError:
        print(
            f"error: model tidak ditemukan di '{args.model}'. Jalankan train_model.py dulu.",
            file=sys.stderr,
        )
        return 1

    records: List[Dict[str, Any]] = []
    descriptions: List[str] = []

    for line_no, line in enumerate(sys.stdin, start=1):
        if not line.strip():
            continue
        try:
            record, description = parse_line(line, args.input_format)
        except json.JSONDecodeError as exc:
            print(f"warning: baris {line_no} JSON invalid: {exc}", file=sys.stderr)
            continue
        except ValueError:
            continue

        records.append(record)
        descriptions.append(description)

    if not descriptions:
        print("error: tidak ada input valid dari stdin", file=sys.stderr)
        return 1

    predictions = model.predict(descriptions).tolist()
    margins = compute_margin(model, descriptions)

    results: List[Dict[str, Any]] = []
    for rec, label, margin in zip(records, predictions, margins):
        enriched = dict(rec)
        enriched["predicted_label"] = str(label)
        enriched["margin_score"] = float(margin)
        results.append(enriched)

    if args.format == "jsonl":
        for row in results:
            print(json.dumps(row, ensure_ascii=False))
    else:
        render_table(results, max_len=args.max_description_len)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
