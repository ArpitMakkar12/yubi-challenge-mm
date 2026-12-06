PYTHON ?= python3.11
VENV := .venv
PY := $(VENV)/bin/python
STAMP := $(VENV)/.installed
IMAGE := yubi-mm

.PHONY: run test bench ablation tune docker clean

run: test bench

$(STAMP): requirements.lock
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --quiet -r requirements.lock
	touch $(STAMP)

test: $(STAMP)
	$(PY) -m pytest -q

bench: $(STAMP)
	$(PY) -m src.runner

ablation: $(STAMP)
	$(PY) -m src.runner --ablation

tune: $(STAMP)
	$(PY) -m src.runner --tune

docker:
	docker build -t $(IMAGE) .
	docker run --rm --network none $(IMAGE)

clean:
	rm -rf $(VENV) results
