# Methodology pipeline: Remembering to Act

Reproducible systematic mapping of memory architectures for LLM-based embodied agents: bibliographic search, LLM-assisted screening and coding, agreement checks, bibliometrics and PRISMA, plus descriptive analysis of the coding.

## Layout

```
config.yaml          queries, models, prices, paths, seeds
common.py            shared paths, .env loading, identifiers
search/              bibliographic search and snowballing
screening/           LLM screening and coding, kappa, tie-break, sensitivity, prompts, codebook
analysis/            descriptive analysis of the coding (tables, figures, CSV)
bibliometrics/       keyword and co-citation networks, topics
prisma/              PRISMA counts and flow diagram
papers/              helper to download openly available PDFs listed under RESULTS_DIR
run_all.ps1          Windows orchestrator
Makefile             setup, mock, phase1, phase2, tiebreak, test-cost, results-data, …
```

Outputs are written under `RESULTS_DIR` (default: `../results`). The bibliography used for the search-recall check is taken from `PAPER_DIR/refs.bib` when that file exists (default: `../paper/refs.bib`). A clone of this folder alone will use `./data` for outputs unless you set those variables. The recall check is skipped if no bibliography file is present.

## Setup

Create a virtual environment and install dependencies.

Windows:

    py -3 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

Linux or macOS: `make setup`.

## API keys

Copy `.env.example` to `.env` in the parent of this folder, or in this folder. `common.py` loads it with python-dotenv. Variables already set in the environment take precedence. `.env` is gitignored; do not commit it or upload it.

Required for screening and coding: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`. Required for the tie-break: `XAI_API_KEY`. Optional for a fresh bibliographic search: `OPENALEX_API_KEY`, `OPENALEX_EMAIL`, `S2_API_KEY`.

## Run (no spend first)

Fake LLM; writes under `results/mocks/` and does not touch real outputs:

    make mock

Or on Windows: `.\run_all.ps1 -Mock`.

Estimate tokens and cost without calling an API:

    python screening/screen.py screen --dry-run

Then, with keys and a cost confirmation prompt:

    make phase1          # screen corpus, kappa, human-validation sample, PRISMA
    # fill human_decision in results/screening/conflicts_for_human.csv
    # and results/screening/human_validation_sample.csv
    make tiebreak        # optional third-LLM tie-break + blind sample
    make tiebreak-kappa  # after you fill the blind sample
    make phase2          # coding, kappa, networks, topics, PRISMA
    make results-data    # sensitivity + descriptive analysis (no API calls)

Coding models default to those in `config.yaml`. Override:

    make test-cost CODING_OPENAI=... CODING_ANTHROPIC=...
