.PHONY: setup data check unans baseline loop test-eval report app search tests smoke all

setup:
	pip install -r requirements.txt

data:                       ## download benchmarks/cuad.json + corpus/cuad/ into ./data
	python scripts/download_data.py --out data

check:                      ## verify offsets + split sizes
	python scripts/check_data.py --root data

unans:                      ## sanity-grep the frozen unanswerable set (review BEFORE committing it)
	python scripts/check_unanswerable.py --root data

baseline:                   ## baseline on train (also fits + stores its abstention threshold)
	python -m clausefinder.evaluate --config configs/baseline.yaml --split train

loop:                       ## the self-improvement loop (train only) -> configs/final.yaml, experiments/, results/
	python -m clausefinder.improve --baseline configs/baseline.yaml

test-eval:                  ## the ONLY place the test split is evaluated: baseline + final, once each
	python -m clausefinder.evaluate --config configs/baseline.yaml --split test
	python -m clausefinder.evaluate --config configs/final.yaml --split test

report:                     ## regenerate REPORT.md from results/ and experiments/
	python -m clausefinder.report

app:
	streamlit run app/streamlit_app.py

search:                     ## make search Q="Can the licensee sublicense?"
	python -m clausefinder search "$(Q)" --config configs/final.yaml

tests:
	python -m pytest -q

smoke:                      ## offline end-to-end check on SYNTHETIC data (numbers are meaningless)
	python -m clausefinder.synth --out data_synth --docs 60
	python scripts/smoke.py

all: data check baseline loop test-eval report tests
