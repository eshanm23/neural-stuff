# Setup

## 1. Environment

Python 3.10+.

```bash
git clone <this repo>
cd neural-stuff
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is optional. Training uses CUDA or Apple MPS automatically if available, otherwise CPU (an MLP run on ~1.4M training pitches takes roughly 5–15 minutes on a laptop CPU).

## 2. Data

Statcast data is public and needs no API key. It is downloaded from Baseball Savant via `pybaseball` in weekly chunks and cached to `data/raw/` as parquet:

```bash
python -m src.data                       # all seasons 2022–2025
python -m src.data --seasons 2024 2025   # subset
```

The first download takes a while (Baseball Savant rate-limits). Raw files are git-ignored because of GitHub's size limits; the script reproduces them exactly.

**Graders without time to download:** `python -m src.data --synthetic` generates Statcast-shaped synthetic data so every script can be exercised end to end in a few minutes.

Optional: to compare against FanGraphs Stuff+, export the FanGraphs pitching leaderboard (Stuff+ columns, include MLBAM ID) for 2024 as `data/fangraphs_stuff_2024.csv` and run:

```bash
python -m src.evaluate --tag mlp --fangraphs data/fangraphs_stuff_2024.csv
```

## 3. Run

```bash
python -m src.run_experiments          # all models, tuning, optimizers, ablations
python -m src.evaluate --tag mlp
python -m src.analysis --tag mlp
```

Outputs: `docs/results/` (metrics JSON, summary tables, leaderboards), `docs/figures/` (training curves, calibration, SHAP), `models/` (trained weights).
