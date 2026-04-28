# Convenience targets for spectrogram-of-anything. All assume the venv
# at .venv/, which the install target will create on demand.

VENV       := .venv
PYTHON     := $(VENV)/bin/python
PIP        := $(VENV)/bin/pip
PYTEST     := $(VENV)/bin/pytest
SXA        := $(VENV)/bin/sxa

INPUTS_DIR := examples/sample_inputs
OUTPUT_DIR := examples/outputs

.PHONY: help install test test-all lint examples calibrate clean distclean

help:
	@echo "make install   create .venv (if missing) and install [dev]"
	@echo "make test      fast tests (pytest -m 'not slow')"
	@echo "make test-all  full suite, including slow calibration"
	@echo "make lint      compile-check every .py under src and tests"
	@echo "make examples  synthesize each examples/sample_inputs/*.png"
	@echo "make calibrate run scripts/calibrate.py and print similarity scores"
	@echo "make clean     remove caches and example outputs"
	@echo "make distclean clean + remove .venv and the editable install"

$(VENV):
	python3 -m venv $(VENV)

install: $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -e ".[dev]"

test: install
	$(PYTEST) -m "not slow"

test-all: install
	$(PYTEST)

lint: install
	$(PYTHON) -m compileall -q src tests

examples: install
	$(PYTHON) scripts/build_examples.py
	@mkdir -p $(OUTPUT_DIR)
	@for src in $(INPUTS_DIR)/*.png; do \
		name=$$(basename $$src .png); \
		echo "  $$src"; \
		$(SXA) $$src \
			--out  $(OUTPUT_DIR)/$$name.wav \
			--spec $(OUTPUT_DIR)/$$name.spec.png; \
	done

calibrate: install
	$(PYTHON) scripts/calibrate.py

clean:
	rm -rf .pytest_cache .coverage htmlcov
	rm -rf $(OUTPUT_DIR)
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

distclean: clean
	rm -rf $(VENV) src/spectrogram_of_anything.egg-info build dist
