# LLM Preference Classification

## Status

- Completed: repository skeleton and synthetic data-contract tests.
- Blocked: official schema inspection, EDA, split design, baseline training, and submission require competition data access.
- Planned: TF-IDF + Logistic Regression, Transformer baseline, and at least two trustworthiness analyses.

No Kaggle submission, score, or ranking is claimed at this stage.

## Environment

Requires Python 3.11 or newer. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v
```

The Codex sandbox used during bootstrap could not create a virtual environment. It ran the seven test cases with Codex's bundled Python 3.12 and project-local dependencies instead. Use the standard commands above in a normal local terminal.

## Data

Place official files in `data/` without committing them. Before modeling, record:

- original filenames and columns;
- row counts and target representation;
- missing values;
- duplicate prompts, model combinations, and possible group relationships.

## Provisional contract

The current column contract exists only to test plumbing with synthetic data. It is not evidence of the current official competition schema. Replace or adapt it only after inspecting the official files.

## Next acceptance gate

The data-access milestone is complete only when the official files pass a documented schema inspection and no private data appears in Git status.
