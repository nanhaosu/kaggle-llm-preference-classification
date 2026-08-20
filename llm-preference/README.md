# LLM Preference Classification

## Status

- Completed: official schema inspection, data-quality checks, deterministic prompt-grouped split, and TF-IDF + Logistic Regression baseline.
- Current local result: validation Log Loss 1.0820 with `C=0.2`, better than uniform three-class probabilities at approximately 1.0986.
- Best standalone local result: structure-only validation Log Loss 1.0697 using 16 interpretable numeric features.
- Best local result: fixed probability blend validation Log Loss 1.062786 (30% TF-IDF, 70% structure); the `<1.02` gate is not yet reached.
- First Kaggle result: Public Log Loss 1.07673, rank snapshot 138/213 on 2026-08-19.
- Best Kaggle result: structure-only Public Log Loss 1.07315, rank snapshot 135/213 on 2026-08-19.
- In progress: separate-field sparse text modeling, followed by a small Transformer only if the local gate remains unmet.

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

The next gate is a separate-field sparse text model on the unchanged grouped split. No new Kaggle submission is considered until validation Log Loss is below 1.02.
