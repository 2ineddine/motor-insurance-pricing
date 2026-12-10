# One command per pipeline step. `make help` lists them.

PYTHON      := .venv/bin/python
PYTHON_BASE ?= python3.11
STEP        := $(PYTHON) -m motor_pricing.pipeline

.PHONY: help setup data prepare train evaluate explain tariff report all test lint format

help:  ## List the available commands
	@grep -E '^[a-z-]+:.*## ' Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-10s %s\n", $$1, $$2}'

setup:  ## Create .venv and install the project
	$(PYTHON_BASE) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

# --- Pipeline steps ------------------------------------------------------------
data:  ## 1. Download freMTPL2freq and freMTPL2sev from OpenML (data/raw)
	$(STEP).step1_download

prepare:  ## 2. Clean, cap large claims, group policyholders, split (data/processed)
	$(STEP).step2_prepare

train:  ## 3. GLMs and gradient boosting: frequency, severity, Tweedie (about 15 min)
	$(STEP).step3_train

evaluate:  ## 4. Deviance, Gini with bootstrap intervals, Lorenz, lift, double lift
	$(STEP).step4_evaluate

explain:  ## 5. GLM relativities against the GBM's partial dependence and SHAP values
	$(STEP).step5_explain

tariff:  ## 6. Impact of the new tariff on premiums, by customer segment
	$(STEP).step6_tariff

report:  ## 7. Numbers and tables of the results report, then report/report.pdf
	$(STEP).step7_report
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet report.tex

all: data prepare train evaluate explain tariff report  ## Every step, from the download to the PDF

# --- Quality ----------------------------------------------------------------------
test:  ## Run the unit tests
	$(PYTHON) -m pytest

lint:  ## Check code style and common mistakes
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:  ## Reformat the code
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests
