#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

SCRAPE_LIMIT=1200
DEMO_LIMIT=30
RAW_DATA_PATH="data/nvd_raw.jsonl"
LABELED_DATA_PATH="data/nvd_weak_labeled.csv"
MODEL_PATH="models/cve_attack_vector.joblib"
SCRAPE_PAGE_SIZE=200
SCRAPE_TIMEOUT="90s"
SCRAPE_RETRIES=5
SCRAPE_BACKOFF="2s"
SCRAPE_DELAY="900ms"
SCRAPE_ATTEMPTS=3
SKIP_INSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scrape-limit)
      SCRAPE_LIMIT="$2"
      shift 2
      ;;
    --demo-limit)
      DEMO_LIMIT="$2"
      shift 2
      ;;
    --raw-path)
      RAW_DATA_PATH="$2"
      shift 2
      ;;
    --labeled-path)
      LABELED_DATA_PATH="$2"
      shift 2
      ;;
    --model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --page-size)
      SCRAPE_PAGE_SIZE="$2"
      shift 2
      ;;
    --scrape-timeout)
      SCRAPE_TIMEOUT="$2"
      shift 2
      ;;
    --scrape-retries)
      SCRAPE_RETRIES="$2"
      shift 2
      ;;
    --scrape-attempts)
      SCRAPE_ATTEMPTS="$2"
      shift 2
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    -h|--help)
      cat <<USAGE
Usage: ./run_pipeline.sh [options]

Options:
  --scrape-limit N    Jumlah CVE untuk bootstrap training (default: 1200)
  --demo-limit N      Jumlah CVE saat demo inferensi (default: 30)
  --raw-path PATH     Output raw JSONL scraper (default: data/nvd_raw.jsonl)
  --labeled-path PATH Output weak-labeled CSV (default: data/nvd_weak_labeled.csv)
  --model-path PATH   Output model joblib (default: models/cve_attack_vector.joblib)
  --page-size N       CVE per request ke NVD (default: 200)
  --scrape-timeout D  Timeout request NVD, contoh 90s (default: 90s)
  --scrape-retries N  Retry per request NVD (default: 5)
  --scrape-attempts N Retry step scraping di script (default: 3)
  --skip-install      Lewati pip install requirements
USAGE
      exit 0
      ;;
    *)
      echo "error: argumen tidak dikenal: $1" >&2
      exit 1
      ;;
  esac
done

echo "[1/6] Persiapan direktori"
mkdir -p data models bin

if [[ ! -d .venv ]]; then
  echo "[2/6] Membuat virtual environment"
  python3 -m venv .venv
else
  echo "[2/6] Virtual environment sudah ada"
fi

if [[ "$SKIP_INSTALL" -eq 0 ]]; then
  echo "[3/6] Install dependencies Python"
  .venv/bin/pip install -r requirements.txt
else
  echo "[3/6] Skip install dependencies"
fi

echo "[4/6] Build scraper Go"
go build -o bin/go-cve-scraper ./cmd/go-cve-scraper

scrape_nvd_with_retry() {
  local attempt=1
  local tmp_path="${RAW_DATA_PATH}.tmp"

  while [[ "$attempt" -le "$SCRAPE_ATTEMPTS" ]]; do
    echo "    - scraping attempt ${attempt}/${SCRAPE_ATTEMPTS}"
    if ./go-cve-scraper \
      --limit "$SCRAPE_LIMIT" \
      --page-size "$SCRAPE_PAGE_SIZE" \
      --request-timeout "$SCRAPE_TIMEOUT" \
      --max-retries "$SCRAPE_RETRIES" \
      --retry-backoff "$SCRAPE_BACKOFF" \
      --delay "$SCRAPE_DELAY" > "$tmp_path"; then
      mv "$tmp_path" "$RAW_DATA_PATH"
      return 0
    fi

    rm -f "$tmp_path"
    if [[ "$attempt" -lt "$SCRAPE_ATTEMPTS" ]]; then
      sleep $((attempt * 2))
    fi
    attempt=$((attempt + 1))
  done

  echo "error: scraping NVD gagal setelah ${SCRAPE_ATTEMPTS} percobaan" >&2
  return 1
}

echo "[5/6] Scrape NVD + weak labeling + training"
scrape_nvd_with_retry
.venv/bin/python bootstrap_labels.py --input "$RAW_DATA_PATH" --output "$LABELED_DATA_PATH"
.venv/bin/python train_model.py --dataset "$LABELED_DATA_PATH" --model-out "$MODEL_PATH"

echo "[6/6] Demo pipeline inferensi"
./go-cve-scraper --limit "$DEMO_LIMIT" | .venv/bin/python classifier.py --model "$MODEL_PATH" --format table
