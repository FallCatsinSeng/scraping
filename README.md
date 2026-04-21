# AI Cyber Threat Intelligence (Go -> Pipe -> Python)

Pipeline terminal untuk mengambil data CVE terbaru dari NVD, lalu mengklasifikasikan deskripsi kerentanan menjadi vektor serangan menggunakan TF-IDF + SVM.

## Arsitektur
- `Go` (`cmd/go-cve-scraper/main.go`): ambil CVE dari NVD API dan output JSONL ke stdout.
- `Python` (`bootstrap_labels.py`): auto-label hasil scraping NVD pakai keyword rules (weak supervision).
- `Python` (`train_model.py`): latih model klasifikasi teks.
- `Python` (`classifier.py`): baca JSONL dari stdin, prediksi label, tampilkan tabel berwarna.

## Label Klasifikasi
- `RCE`
- `SQLi`
- `XSS`
- `PrivEsc`
- `DDoS`

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## One Command (Semua Otomatis)
```bash
./run_pipeline.sh
```

Contoh custom jumlah data:
```bash
./run_pipeline.sh --scrape-limit 2500 --demo-limit 50
```

Jika koneksi ke NVD lambat/timeout:
```bash
./run_pipeline.sh --scrape-limit 1200 --page-size 100 --scrape-timeout 120s --scrape-retries 6 --scrape-attempts 4
```

Script di atas melakukan:
- setup `.venv` + install dependency
- build scraper Go
- scrape NVD langsung
- auto-label dataset hasil scraping
- train model + simpan artefak evaluasi (confusion matrix, per-label metrics)
- jalankan demo inferensi di terminal
- simpan hasil inferensi demo ke CSV/JSONL

## Output Report Otomatis
Setiap eksekusi `run_pipeline.sh` membuat folder report baru:
- `reports/<RUN_ID>/training/summary.json`
- `reports/<RUN_ID>/training/per_label_metrics.csv`
- `reports/<RUN_ID>/training/confusion_matrix.csv`
- `reports/<RUN_ID>/training/confusion_matrix.png`
- `reports/<RUN_ID>/training/per_label_metrics.png`
- `reports/<RUN_ID>/demo/predictions.csv`
- `reports/<RUN_ID>/demo/predictions.jsonl`

## Train Model
```bash
python3 train_model.py \
  --dataset data/labeled_cve_sample.csv \
  --model-out models/cve_attack_vector.joblib
```

## Build Scraper Go
```bash
go build -o bin/go-cve-scraper ./cmd/go-cve-scraper
# atau gunakan wrapper:
chmod +x go-cve-scraper
```

## Demo Pipeline (Unix Pipe)
```bash
./go-cve-scraper --limit 100 \
  | .venv/bin/python classifier.py \
      --model models/cve_attack_vector.joblib \
      --format table \
      --min-margin 0.20 \
      --review-label REVIEW \
      --save-csv reports/manual_predictions.csv \
      --save-jsonl reports/manual_predictions.jsonl
```

## Output JSONL (untuk integrasi lain)
```bash
./go-cve-scraper --limit 5 \
  | .venv/bin/python classifier.py --model models/cve_attack_vector.joblib --format jsonl
```

## Flags Penting
### Scraper Go
- `--limit`: jumlah CVE yang diambil.
- `--start-index`: offset paging NVD (default auto).
- `--latest`: jika `true` (default), scraper memulai dari CVE terbaru.
- `--api-key`: API key NVD (opsional, bisa pakai env `NVD_API_KEY`).
- `--delay`: jeda antar request (default `700ms`).
- `--page-size`: jumlah item per request (default `200`).
- `--request-timeout`: timeout HTTP per request (default `60s`).
- `--max-retries`: retry per request saat timeout/429/5xx.

### Classifier Python
- `--model`: path model `.joblib`.
- `--format`: `table` atau `jsonl`.
- `--input-format`: `auto`, `jsonl`, `text`.
- `--min-margin`: threshold confidence, di bawah nilai ini jadi `REVIEW`.
- `--review-label`: custom label low-confidence (default `REVIEW`).
- `--save-csv`: simpan hasil inferensi ke CSV.
- `--save-jsonl`: simpan hasil inferensi ke JSONL.

## Catatan
- Dataset contoh di `data/labeled_cve_sample.csv` adalah data bootstrap untuk demo kelas.
- Kaggle tidak wajib. Kamu bisa full dari scraping NVD langsung memakai `bootstrap_labels.py`.
- Kaggle/label manual hanya opsional jika ingin kualitas label lebih akurat daripada weak labeling rule-based.
