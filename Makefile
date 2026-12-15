PYTHON := .venv/bin/python
JAVA_HOME ?= /opt/homebrew/opt/openjdk@17
export JAVA_HOME

.PHONY: install download etl analysis sql report dashboard test lint all

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps --no-build-isolation

download:
	$(PYTHON) scripts/download_data.py

etl:
	$(PYTHON) spark/pyspark_pipeline.py

analysis:
	$(PYTHON) scripts/run_analysis.py

sql:
	$(PYTHON) scripts/run_sql_checks.py

report:
	$(PYTHON) scripts/build_full_report.py

dashboard:
	.venv/bin/streamlit run dashboard/app.py

lint:
	.venv/bin/ruff check src scripts spark dashboard tests

test:
	$(PYTHON) -m pytest -q

all: etl analysis sql test

.PHONY: v2 verify-v2
v2:
	PYTHONPATH=src $(PYTHON) scripts/run_v2.py

verify-v2:
	$(PYTHON) scripts/verify_v2.py
