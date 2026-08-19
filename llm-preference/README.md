# LLM Preference Classification

## Status

- Completed: official schema inspection, data-quality checks, deterministic prompt-grouped split, and TF-IDF + Logistic Regression baseline.
- Local result: validation Log Loss 1.1391; the traditional baseline overfits and is worse than uniform three-class probabilities.
- Planned: controlled baseline ablation, Transformer baseline, and at least two trustworthiness analyses.

No Kaggle submission, score, or ranking is claimed at this stage.

## Environment

Requires Python 3.11 or newer. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v
```

The Codex sandbox used during bootstrap could not create a virtual environment. It used Codex's bundled Python 3.12 and project-local ignored dependencies instead. Use the standard commands above in a normal local terminal.

## Data

Official files are present locally in `data/` and ignored by Git. The aggregate inspection is recorded in [`reports/data-quality.md`](reports/data-quality.md).

- original filenames and columns;
- row counts and target representation;
- missing values;
- duplicate prompts, model combinations, and possible group relationships.

## Run the traditional baseline

From the project directory after installing dependencies:

```powershell
python scripts/run_baseline.py --sample-size 2000 --max-features 20000
python scripts/run_baseline.py
```

The first command is the required smoke run. The second runs the fixed full-data configuration. Generated split assignments, model artifacts, and submissions remain ignored by Git.

## Next acceptance gate

The next gate is a controlled traditional-model ablation followed by a small Transformer training smoke test. No local submission file should be described as a Kaggle submission until it is actually uploaded and scored.
