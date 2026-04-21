.PHONY: build-scraper train weak-label demo one-command

build-scraper:
	go build -o bin/go-cve-scraper ./cmd/go-cve-scraper

train:
	.venv/bin/python train_model.py --dataset data/labeled_cve_sample.csv --model-out models/cve_attack_vector.joblib

weak-label: build-scraper
	./go-cve-scraper --limit 1200 > data/nvd_raw.jsonl
	.venv/bin/python bootstrap_labels.py --input data/nvd_raw.jsonl --output data/nvd_weak_labeled.csv

demo: build-scraper
	./go-cve-scraper --limit 20 | .venv/bin/python classifier.py --model models/cve_attack_vector.joblib --format table

one-command:
	./run_pipeline.sh
