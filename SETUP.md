# Setup

## 1. Environment

Python 3.10+.

```bash
git clone <this repo>
cd neural-stuff
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install libomp     # macOS only: LightGBM needs the OpenMP runtime
```

A GPU is optional. Training uses CUDA or Apple MPS automatically if available, otherwise CPU. An MLP run on ~1.4M training pitches took about 3.5 minutes on an Apple M-series GPU. To force CPU (e.g. if MPS misbehaves), prefix commands with `STUFF_DEVICE=cpu`.

Tested with Python 3.14 on macOS. Each training run loads either PyTorch or LightGBM, never both, because loading both in one process segfaults on macOS (conflicting OpenMP runtimes).

## 2. Data

Statcast data is public and needs no API key. It is downloaded from Baseball Savant via `pybaseball` in weekly chunks and cached to `data/raw/` as parquet:

```bash
python -m src.data                       # all seasons 2022–2025
python -m src.data --seasons 2024 2025   # subset
```

The full download took about 20 minutes. Baseball Savant occasionally times out on a request; the script retries automatically, falls back to day-by-day requests, and checkpoints each week to `data/raw/chunks/`, so rerunning after a crash resumes where it left off. Raw files are git-ignored because of GitHub's size limits; the script reproduces them exactly.

**Graders without time to download:** `python -m src.data --synthetic` generates Statcast-shaped synthetic data so every script can be exercised end to end in a few minutes.

Optional: `src/evaluate.py` also accepts a FanGraphs Stuff+ leaderboard export (`--fangraphs path.csv`, with columns `MLBAMID`, `Season`, `Stuff+`) to add FanGraphs Stuff+ as a comparison predictor.

## 3. Run

```bash
python -m src.run_experiments          # all models, tuning, optimizers, ablations (~45 min)
python -m src.ensemble --a mlp --b lgbm
python -m src.evaluate --tag mlp       # repeat with other tags to evaluate ablations on the objective
python -m src.analysis --tag mlp
jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
```

Outputs: `docs/results/` (metrics JSON, summary tables, leaderboards), `docs/figures/` (training curves, calibration, SHAP), `models/` (trained weights).
