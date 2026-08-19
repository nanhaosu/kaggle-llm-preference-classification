# LLM Preference Classification

## Status

- Completed: official schema inspection, data-quality checks, deterministic prompt-grouped split, and TF-IDF + Logistic Regression baseline.
- Current local result: validation Log Loss 1.0820 with `C=0.2`, better than uniform three-class probabilities at approximately 1.0986.
- Best standalone local result: structure-only validation Log Loss 1.0697 using 16 interpretable numeric features.
- First Kaggle result: Public Log Loss 1.07673, rank snapshot 138/213 on 2026-08-19.
- Best Kaggle result: structure-only Public Log Loss 1.07315, rank snapshot 135/213 on 2026-08-19.
- Planned: one additional controlled traditional-model ablation, Transformer baseline, and at least two trustworthiness analyses.

The recorded Kaggle score and rank are tied to `SUBMISSION-001` in the experiment log and may change as the rolling leaderboard updates.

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
python scripts/run_baseline.py --regularization-c 0.2 --run-name regularization-c0p2
```

The first command is the required smoke run. The second runs the fixed full-data configuration. Generated split assignments, model artifacts, and submissions remain ignored by Git.

## Next acceptance gate

The next gate is a controlled traditional-model ablation followed by a small Transformer training smoke test. No local submission file should be described as a Kaggle submission until it is actually uploaded and scored.
