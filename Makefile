# Methodology pipeline for "Remembering to Act".
# Run from this folder, or via the workspace root:  make phase2
#
# Keys in ../.env or ./.env (OPENAI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY).
# Outputs go to ../results/ (or $RESULTS_DIR).
#
#   make setup         create .venv and install requirements.txt (once)
#   make mock          full pipeline with a fake LLM (no API spend)
#   make phase1        screening with 2 LLMs + kappa + human sample + PRISMA
#                      -> then fill conflicts_for_human.csv and human_validation_sample.csv
#   make phase2        human validation + 9-axis coding + network/topics + PRISMA
#   make research      rerun the bibliographic search (changes corpus counts)
#   make tiebreak      3rd LLM resolves conflicts + blind sample
#   make tiebreak-kappa  agreement of the human rater vs the 3rd LLM (after validating the sample)
#   make test-cost     code already-coded papers with the cheap models, project cost, compare
#   make code-compare  comparison only (code_model_comparison.json/.csv)
#   make sensitivity   taxonomy sensitivity to the inclusion route
#   make results-data  sensitivity + descriptive tables and figures
#
# Coding models: defaults in config.yaml (gpt-6-luna + claude-haiku-5-5).
# Override:  make test-cost CODING_OPENAI=gpt-6.2-sol CODING_ANTHROPIC=claude-sonnet-5-5

ifdef CODING_OPENAI
export CODING_OPENAI_MODEL := $(CODING_OPENAI)
endif
ifdef CODING_ANTHROPIC
export CODING_ANTHROPIC_MODEL := $(CODING_ANTHROPIC)
endif

export PYTHONUTF8 = 1

ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
.SHELLFLAGS := /c
POWERSHELL := C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe
PS := "$(POWERSHELL)" -NoProfile -ExecutionPolicy Bypass -File run_all.ps1
VENV_PY := .venv\Scripts\python.exe
MKVENV = if not exist "$(VENV_PY)" python -m venv .venv
else
PS := pwsh -NoProfile -File run_all.ps1
VENV_PY := .venv/bin/python
MKVENV = test -x "$(VENV_PY)" || python3 -m venv .venv
endif

# On the box / Linux, fall back to system python if the venv is not set up yet
ifeq ($(OS),Windows_NT)
else
VENV_PY := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)
endif

.PHONY: setup mock phase1 phase2 research tiebreak tiebreak-kappa test-cost code-compare sensitivity results-data

setup:
	$(MKVENV)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt

mock:
	$(PS) -Mock

phase1:
	$(PS) -Phase 1

phase2:
	$(PS) -Phase 2

research:
	$(PS) -Phase 1 -RerunSearch

tiebreak:
	$(PS) -Tiebreak

tiebreak-kappa:
	$(PS) -TiebreakKappa

test-cost:
	$(PS) -TestCost

code-compare:
	$(PS) -CodeCompare

sensitivity:
	$(VENV_PY) screening/sensitivity.py

results-data: sensitivity
	$(VENV_PY) analysis/analyze_results.py
