# LLM Preference Bootstrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a documented, testable `llm-preference` project skeleton that validates a provisional data contract with synthetic CSV files while no Kaggle competition data is available.

**Architecture:** Keep repository setup and learning documentation at the project boundary, with a small installable Python package under `llm-preference/src/llm_preference`. Isolate all provisional competition-column assumptions in `data_contract.py`; generate tiny synthetic fixtures in tests so no private competition data enters Git. Real-data EDA, validation splitting, modeling, and submissions remain gated until the official files are available and their schema is inspected.

**Tech Stack:** Git, Python 3.11+, pytest 8+, pandas 2.2+, scikit-learn 1.5+, JupyterLab 4+

**Spec:** `superpowers/specs/2026-08-19-kaggle-dual-track-design.md`

## Global Constraints

- Local target hardware is an NVIDIA GeForce RTX 5060 Laptop GPU with 8 GB VRAM.
- Validate every training flow on a small sample before scaling to full data.
- Do not commit Kaggle credentials, API tokens, private competition data, model weights, or generated submissions.
- Do not claim a Kaggle submission, score, ranking, EDA result, or model result until it exists and has been recorded.
- Keep the early workflow linear and readable; extract only the stable reusable data-contract logic into `src/`.
- The provisional schema is a test fixture, not a claim about the current official competition schema.

---

### Task 1: Repository and project boundary

**Files:**
- Create: `.gitignore`
- Create: `README.md`
- Create: `llm-preference/pyproject.toml`
- Create: `llm-preference/src/llm_preference/__init__.py`
- Create: `llm-preference/data/README.md`
- Create: `llm-preference/notebooks/.gitkeep`
- Create: `llm-preference/reports/.gitkeep`
- Create: `llm-preference/tests/__init__.py`

**Interfaces:**
- Consumes: the approved dual-track design document.
- Produces: an initialized Git repository and an editable Python package named `llm_preference` with test dependencies.

- [ ] **Step 1: Initialize Git and create ignore rules**

Run:

```powershell
git init
```

Create `.gitignore` with these exact categories:

```gitignore
# Python
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.venv/
venv/

# Notebooks and editors
.ipynb_checkpoints/
.vscode/
.idea/

# Secrets
.env
kaggle.json

# Competition data and generated artifacts
llm-preference/data/*
!llm-preference/data/README.md
llm-preference/models/
llm-preference/submissions/
*.safetensors
*.bin
```

- [ ] **Step 2: Create package metadata**

Create `llm-preference/pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=75"]
build-backend = "setuptools.build_meta"

[project]
name = "llm-preference"
version = "0.1.0"
description = "Reproducible learning project for Kaggle LLM preference classification"
requires-python = ">=3.11"
dependencies = [
  "pandas>=2.2,<3",
  "scikit-learn>=1.5,<2",
  "jupyterlab>=4,<5",
]

[project.optional-dependencies]
dev = ["pytest>=8,<9"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Create `llm-preference/src/llm_preference/__init__.py`:

```python
"""Utilities for the LLM preference learning project."""
```

- [ ] **Step 3: Document repository and private-data boundary**

Create the root `README.md` describing the two tracks, linking the design spec, and marking only the bootstrap phase as active. Create `llm-preference/data/README.md` stating that official files must be placed locally in this directory, are ignored by Git, and must not be renamed until the schema inspection step records their original names.

- [ ] **Step 4: Verify the initial tree and ignore behavior**

Run:

```powershell
git status --short
git check-ignore llm-preference/data/train.csv
```

Expected: project files appear as untracked; `llm-preference/data/train.csv` is reported as ignored.

- [ ] **Step 5: Commit**

```powershell
git add .gitignore README.md llm-preference
git commit -m "chore: initialize llm preference project"
```

### Task 2: Provisional data-contract validation

**Files:**
- Create: `llm-preference/src/llm_preference/data_contract.py`
- Create: `llm-preference/tests/test_data_contract.py`

**Interfaces:**
- Consumes: `pandas.DataFrame` objects loaded by callers.
- Produces: `PROVISIONAL_TRAIN_COLUMNS: tuple[str, ...]`, `PROVISIONAL_LABEL_COLUMNS: tuple[str, ...]`, `validate_training_frame(frame: pd.DataFrame) -> None`, and `load_and_validate_training_csv(path: str | Path) -> pd.DataFrame`.

- [ ] **Step 1: Write failing tests for valid data and missing columns**

Create `llm-preference/tests/test_data_contract.py`:

```python
from pathlib import Path

import pandas as pd
import pytest

from llm_preference.data_contract import (
    load_and_validate_training_csv,
    validate_training_frame,
)


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "prompt": ["p1", "p2", "p3"],
            "response_a": ["a1", "a2", "a3"],
            "response_b": ["b1", "b2", "b3"],
            "winner_model_a": [1, 0, 0],
            "winner_model_b": [0, 1, 0],
            "winner_tie": [0, 0, 1],
        }
    )


def test_validate_training_frame_accepts_one_hot_labels() -> None:
    validate_training_frame(valid_frame())


def test_validate_training_frame_reports_missing_columns() -> None:
    frame = valid_frame().drop(columns=["response_b"])
    with pytest.raises(ValueError, match="response_b"):
        validate_training_frame(frame)


def test_load_and_validate_training_csv_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "synthetic_train.csv"
    valid_frame().to_csv(path, index=False)
    loaded = load_and_validate_training_csv(path)
    pd.testing.assert_frame_equal(loaded, valid_frame())
```

- [ ] **Step 2: Run the tests to verify import failure**

Run from `llm-preference/` after installing the environment:

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests/test_data_contract.py -v
```

Expected: collection fails because `llm_preference.data_contract` does not exist.

- [ ] **Step 3: Implement required-column validation**

Create `llm-preference/src/llm_preference/data_contract.py`:

```python
from pathlib import Path

import pandas as pd

PROVISIONAL_TRAIN_COLUMNS = (
    "id",
    "prompt",
    "response_a",
    "response_b",
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
PROVISIONAL_LABEL_COLUMNS = (
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)


def validate_training_frame(frame: pd.DataFrame) -> None:
    """Validate only the provisional synthetic training-data contract."""
    missing = sorted(set(PROVISIONAL_TRAIN_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def load_and_validate_training_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate_training_frame(frame)
    return frame
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
python -m pytest tests/test_data_contract.py -v
```

Expected: 3 tests pass.

- [ ] **Step 5: Commit**

```powershell
git add llm-preference/src/llm_preference/data_contract.py llm-preference/tests/test_data_contract.py
git commit -m "feat: add provisional data contract"
```

### Task 3: Label-integrity checks

**Files:**
- Modify: `llm-preference/tests/test_data_contract.py`
- Modify: `llm-preference/src/llm_preference/data_contract.py`

**Interfaces:**
- Consumes: the provisional one-hot label columns from Task 2.
- Produces: `validate_training_frame(frame: pd.DataFrame) -> None` that rejects null text, non-binary labels, and rows whose three labels do not sum to one.

- [ ] **Step 1: Add failing tests for invalid labels and null text**

Append to `llm-preference/tests/test_data_contract.py`:

```python
@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("winner_model_a", 2, "binary"),
        ("winner_model_b", -1, "binary"),
    ],
)
def test_validate_training_frame_rejects_non_binary_labels(
    column: str, value: int, message: str
) -> None:
    frame = valid_frame()
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_training_frame(frame)


def test_validate_training_frame_rejects_non_one_hot_rows() -> None:
    frame = valid_frame()
    frame.loc[0, ["winner_model_a", "winner_model_b", "winner_tie"]] = 0
    with pytest.raises(ValueError, match="sum to exactly 1"):
        validate_training_frame(frame)


def test_validate_training_frame_rejects_null_text() -> None:
    frame = valid_frame()
    frame.loc[0, "prompt"] = None
    with pytest.raises(ValueError, match="prompt"):
        validate_training_frame(frame)
```

- [ ] **Step 2: Run the new tests to verify failure**

Run:

```powershell
python -m pytest tests/test_data_contract.py -v
```

Expected: the four newly added test cases fail because Task 2 checks only column presence.

- [ ] **Step 3: Add minimal integrity validation**

Extend `validate_training_frame` after the missing-column check:

```python
    text_columns = ("prompt", "response_a", "response_b")
    null_text = [column for column in text_columns if frame[column].isna().any()]
    if null_text:
        raise ValueError(f"Null text found in: {', '.join(null_text)}")

    labels = frame.loc[:, PROVISIONAL_LABEL_COLUMNS]
    if not labels.isin([0, 1]).all().all():
        raise ValueError("Label columns must contain binary values only")
    if not labels.sum(axis=1).eq(1).all():
        raise ValueError("Each row's label columns must sum to exactly 1")
```

- [ ] **Step 4: Run the complete test suite**

Run:

```powershell
python -m pytest -v
```

Expected: 7 test cases pass.

- [ ] **Step 5: Commit**

```powershell
git add llm-preference/src/llm_preference/data_contract.py llm-preference/tests/test_data_contract.py
git commit -m "feat: validate provisional training labels"
```

### Task 4: Learning and experiment records

**Files:**
- Create: `llm-preference/README.md`
- Create: `llm-preference/reports/learning-notes.md`
- Create: `llm-preference/reports/experiment-log.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: verified setup commands and data-contract behavior from Tasks 1–3.
- Produces: a student-facing workflow that clearly distinguishes completed, blocked, and future milestones.

- [ ] **Step 1: Write the project README**

Create `llm-preference/README.md` with these sections and exact status meanings:

```markdown
# LLM Preference Classification

## Status

- Completed: repository skeleton and synthetic data-contract tests.
- Blocked: official schema inspection, EDA, split design, baseline training, and submission require competition data access.
- Planned: TF-IDF + Logistic Regression, Transformer baseline, and at least two trustworthiness analyses.

## Environment

Requires Python 3.11 or newer. From this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v
```

## Data

Place official files in `data/` without committing them. Before modeling, record the original filenames, columns, row counts, target representation, missing values, and duplicate/group relationships.

## Provisional contract

The current column contract exists only to test plumbing with synthetic data. Replace or adapt it only after inspecting the official files.

## Next acceptance gate

The data-access milestone is complete only when the official files pass a documented schema inspection and no private data appears in Git status.
```

- [ ] **Step 2: Create the learning-notes template**

Create `llm-preference/reports/learning-notes.md` with sections for date, concept, explanation in the student's own words, minimal example, common mistake, and acceptance question. Add the first topic: why synthetic contract tests cannot establish facts about official competition data.

- [ ] **Step 3: Create the experiment-log template**

Create `llm-preference/reports/experiment-log.md` with a table containing: experiment ID, date, hypothesis, data version, split, model/config, seed, train score, validation score, Kaggle score, runtime, artifact, and conclusion. Add one bootstrap row explicitly marked `not a model experiment` with all scores set to `N/A`.

- [ ] **Step 4: Verify documentation claims against repository state**

Run:

```powershell
python -m pytest -v
git status --short
git grep -n -E "Kaggle score|ranking|排名|submitted|已提交"
```

Expected: all tests pass; documentation makes no completed submission or ranking claim; only intended documentation changes are uncommitted.

- [ ] **Step 5: Commit**

```powershell
git add README.md llm-preference/README.md llm-preference/reports
git commit -m "docs: add learning and experiment workflow"
```

### Task 5: Final bootstrap verification

**Files:**
- Modify only if verification exposes a defect in files created by Tasks 1–4.

**Interfaces:**
- Consumes: the complete bootstrap repository.
- Produces: evidence that the project installs, tests, ignores private data paths, and truthfully reports its current status.

- [ ] **Step 1: Recreate a clean local environment**

From `llm-preference/`, remove only its local `.venv` if one exists, then run:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
```

Expected: installation succeeds on Python 3.11+.

- [ ] **Step 2: Run all automated tests**

```powershell
.venv\Scripts\python -m pytest -v
```

Expected: 7 test cases pass.

- [ ] **Step 3: Verify sensitive paths remain ignored**

From the repository root:

```powershell
git check-ignore llm-preference/data/train.csv llm-preference/submissions/submission.csv llm-preference/models/model.bin
git status --short
```

Expected: all three example artifact paths are ignored and no private data is tracked.

- [ ] **Step 4: Record environment limitation if Python remains unavailable**

If neither `python` nor a project-local interpreter exists, do not claim tests passed. Record the exact blocker in `llm-preference/README.md` under `Status`, leave verification unchecked, and provide the user with the required Python 3.11+ installation step.

- [ ] **Step 5: Commit verification-only fixes if needed**

```powershell
git add llm-preference README.md .gitignore
git commit -m "fix: complete bootstrap verification"
```

Skip this commit when verification required no file changes.
