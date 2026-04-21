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
- train model
- jalankan demo inferensi di terminal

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
  | .venv/bin/python classifier.py --model models/cve_attack_vector.joblib --format table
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

### Classifier Python
- `--model`: path model `.joblib`.
- `--format`: `table` atau `jsonl`.
- `--input-format`: `auto`, `jsonl`, `text`.

## Catatan
- Dataset contoh di `data/labeled_cve_sample.csv` adalah data bootstrap untuk demo kelas.
- Kaggle tidak wajib. Kamu bisa full dari scraping NVD langsung memakai `bootstrap_labels.py`.
- Kaggle/label manual hanya opsional jika ingin kualitas label lebih akurat daripada weak labeling rule-based.
