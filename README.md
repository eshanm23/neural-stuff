# Neural Stuff+: Learning Pitch Quality from Ball-Flight Physics

A neural network that grades every MLB pitch from its physical characteristics alone (velocity, spin, movement, release) and aggregates those grades into a pitcher-level "Stuff+" rating. The central question: **does a physics-only grade from one season predict a pitcher's run prevention the next season better than his actual results do?**

## What it Does

<!-- One paragraph. Draft: -->
Using roughly 2.8 million Statcast pitches from 2022–2025, the project trains a residual MLP with a learned pitch-type embedding to predict each pitch's change in run expectancy from its physical characteristics only, deliberately excluding location and count so the model measures "stuff" rather than command or game situation. Pitch-level predictions are averaged into a 100-centered Stuff+ score per pitcher-season. The model is compared against a pitch-type mean baseline and a LightGBM model, ablated across four design choices, and validated on whether 2024 Stuff+ predicts 2025 run value per 100 pitches better than 2024 results themselves.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.data                 # download + clean Statcast (cached; ~1–2 hrs first time)
python -m src.run_experiments      # baselines, LightGBM, MLP, tuning, optimizers, ablations
python -m src.ensemble             # MLP + LightGBM blend, weight tuned on validation
python -m src.evaluate --tag mlp   # pitcher Stuff+ leaderboard + predictive validity
python -m src.analysis --tag mlp   # error analysis, calibration, SHAP
```

No network? `python -m src.data --synthetic` creates Statcast-shaped fake data so the entire pipeline can be run in minutes. See [SETUP.md](SETUP.md).

## Video Links

- **Project demo (3–5 min):** [videos/demo.mp4](videos/demo.mp4)
- **Technical walkthrough (5–10 min):** [videos/technical_walkthrough.mp4](videos/technical_walkthrough.mp4)

## Evaluation

<!-- Fill from docs/results/summary.md and predictive_validity_mlp.csv after the real run. -->

**Pitch-level (test season 2025):**

| Model | Test RMSE | Test R² | Spearman |
|---|---|---|---|
| Pitch-type mean baseline | | | |
| LightGBM | | | |
| StuffNet (MLP) | | | |
| Ensemble (MLP + LGBM) | | | |

**Predictive validity (2024 predictor → 2025 RV/100, pitchers ≥ 500 pitches both years):**

| Predictor | Pearson r | Spearman r |
|---|---|---|
| Model Stuff+ (2024) | | |
| Actual RV/100 (2024) | | |
| FanGraphs Stuff+ (2024) | | |

**Ablations:** see `docs/results/summary.md`. Figures: `docs/figures/`.

Note: per-pitch R² is small by nature: a single pitch's outcome is dominated by noise. The meaningful test is the pitcher-level, year-ahead comparison.

## Individual Contributions

Solo project: all work by Eshan Mehere.
