SHELL := /bin/bash
VENV := .venv
PY := python3

.PHONY: dev run clean

$(VENV)/bin/activate:
	$(PY) -m venv $(VENV)
	. $(VENV)/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

dev: $(VENV)/bin/activate

run: $(VENV)/bin/activate
	. $(VENV)/bin/activate && streamlit run app.py

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache $(VENV) tmp_* *.egg-info
