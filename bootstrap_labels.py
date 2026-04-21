#!/usr/bin/env python3
"""Auto-label CVE descriptions from NVD JSONL using keyword-based weak supervision."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

LABEL_PRIORITY = ["RCE", "SQLi", "XSS", "PrivEsc", "DDoS"]

LABEL_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    "RCE": [
        re.compile(r"\bremote code execution\b", re.I),
        re.compile(r"\barbitrary code execution\b", re.I),
        re.compile(r"\bexecute arbitrary code\b", re.I),
        re.compile(r"\bos command injection\b", re.I),
        re.compile(r"\bcommand injection\b", re.I),
        re.compile(r"\brce\b", re.I),
        re.compile(r"\bdeserialization of untrusted data\b", re.I),
        re.compile(r"\bexecute code\b", re.I),
        re.compile(r"\bbuffer overflow\b", re.I),
    ],
    "SQLi": [
        re.compile(r"\bsql injection\b", re.I),
        re.compile(r"\bsqli\b", re.I),
        re.compile(r"\bblind sql\b", re.I),
        re.compile(r"\bunion select\b", re.I),
        re.compile(r"\bunsanitized sql\b", re.I),
    ],
    "XSS": [
        re.compile(r"\bcross[- ]site scripting\b", re.I),
        re.compile(r"\bxss\b", re.I),
        re.compile(r"\breflected xss\b", re.I),
        re.compile(r"\bstored xss\b", re.I),
        re.compile(r"\bdom[- ]based xss\b", re.I),
        re.compile(r"\bscript injection\b", re.I),
    ],
    "PrivEsc": [
        re.compile(r"\bprivilege escalation\b", re.I),
        re.compile(r"\bprivilege bypass\b", re.I),
        re.compile(r"\belevat(e|ion) privileges\b", re.I),
        re.compile(r"\bgain root\b", re.I),
        re.compile(r"\blocal privilege escalation\b", re.I),
        re.compile(r"\bsetuid\b", re.I),
        re.compile(r"\bsudo\b", re.I),
        re.compile(r"\bescalate privileges\b", re.I),
    ],
    "DDoS": [
        re.compile(r"\bdenial of service\b", re.I),
        re.compile(r"\bdistributed denial of service\b", re.I),
        re.compile(r"\bddos\b", re.I),
        re.compile(r"\bdos\b", re.I),
        re.compile(r"\bresource exhaustion\b", re.I),
        re.compile(r"\bcpu exhaustion\b", re.I),
        re.compile(r"\bmemory exhaustion\b", re.I),
        re.compile(r"\bservice unavailable\b", re.I),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Label otomatis data CVE hasil scraping NVD menjadi RCE/SQLi/XSS/PrivEsc/DDoS"
        )
    )
    parser.add_argument("--input", default="data/nvd_raw.jsonl", help="Path input JSONL")
    parser.add_argument(
        "--output", default="data/nvd_weak_labeled.csv", help="Path output CSV"
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=1,
        help="Minimum keyword match score agar sample dipakai",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Batas jumlah sample keluaran (0 = tanpa batas)",
    )
    parser.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Simpan sample tanpa label sebagai OTHER",
    )
    parser.add_argument(
        "--min-classes",
        type=int,
        default=2,
        help="Minimal jumlah kelas unik agar proses dianggap valid",
    )
    return parser.parse_args()


def clean_text(value: str) -> str:
    return " ".join(value.split())


def score_label(description: str) -> Tuple[Optional[str], int]:
    scores: Dict[str, int] = {label: 0 for label in LABEL_PRIORITY}

    for label, patterns in LABEL_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(description):
                scores[label] += 1

    best_label: Optional[str] = None
    best_score = 0

    for label in LABEL_PRIORITY:
        score = scores[label]
        if score > best_score:
            best_score = score
            best_label = label

    return best_label, best_score


def iter_jsonl(path: pathlib.Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"warning: JSON invalid line {line_no}: {exc}", file=sys.stderr)
                continue
            if isinstance(obj, dict):
                yield obj


def main() -> int:
    args = parse_args()

    input_path = pathlib.Path(args.input)
    if not input_path.exists():
        print(f"error: input tidak ditemukan: {input_path}", file=sys.stderr)
        return 1

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    kept = 0
    unmatched = 0
    label_counter: Counter[str] = Counter()

    with output_path.open("w", encoding="utf-8", newline="") as out_file:
        writer = csv.DictWriter(
            out_file,
            fieldnames=[
                "cve_id",
                "description",
                "label",
                "match_score",
                "cvss_score",
                "published",
            ],
        )
        writer.writeheader()

        for obj in iter_jsonl(input_path):
            total += 1
            description = clean_text(str(obj.get("description", "")))
            if not description:
                continue

            label, score = score_label(description)
            if label is None or score < args.min_score:
                unmatched += 1
                if not args.allow_unmatched:
                    continue
                label = "OTHER"
                score = 0

            writer.writerow(
                {
                    "cve_id": str(obj.get("cve_id", "")),
                    "description": description,
                    "label": label,
                    "match_score": score,
                    "cvss_score": obj.get("cvss_score"),
                    "published": str(obj.get("published", "")),
                }
            )
            kept += 1
            label_counter[label] += 1

            if args.max_samples > 0 and kept >= args.max_samples:
                break

    class_count = len([name for name, count in label_counter.items() if count > 0])

    print(f"Input records: {total}")
    print(f"Labeled output: {kept}")
    print(f"Dropped unmatched: {unmatched}")
    print(f"Label distribution: {dict(label_counter)}")
    print(f"Output file: {output_path}")

    if kept < 10:
        print("error: sample berlabel terlalu sedikit (<10)", file=sys.stderr)
        return 1
    if class_count < args.min_classes:
        print(
            f"error: kelas unik hanya {class_count}, minimal {args.min_classes}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
